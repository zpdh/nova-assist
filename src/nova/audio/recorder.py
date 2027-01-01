"""Microphone capture through a command-line recorder.

Spawns the capture tool selected by config for each recording, reads raw
16-bit little-endian PCM from its stdout, and writes 16 kHz mono WAV files that
the speech-to-text backends accept. One process per recording keeps the
backend simple and keeps stale audio from leaking between recordings.

Supported backends:

- ``parecord``  (PulseAudio / pipewire-pulse, Linux)
- ``arecord``   (ALSA, Linux)
- ``pw-record`` (PipeWire native, Linux)
- ``ffmpeg``    (DirectShow on Windows, PulseAudio on Linux)
- ``auto``      (``ffmpeg`` on Windows, ``parecord`` elsewhere)
"""

from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, Protocol, runtime_checkable

from nova.audio.config import (
    BACKEND_ARECORD,
    BACKEND_AUTO,
    BACKEND_FFMPEG,
    BACKEND_PARECORD,
    BACKEND_PWRECORD,
    AudioConfig,
    default_backend,
)
from nova.audio.errors import AudioError, AudioUnavailable
from nova.audio.vad import Endpointer
from nova.audio.wav import write_wav
from nova.platform import is_windows

log = logging.getLogger(__name__)

_PROCESS_STOP_TIMEOUT_S = 5.0
# Extra time on top of the clip length before a silent capture counts as stalled.
_STALL_TIMEOUT_S = 5.0
_DEVICE_LIST_TIMEOUT_S = 5.0
_BYTES_PER_SAMPLE = 2  # s16le
_QUOTED = re.compile(r'"([^"]+)"')
# ffmpeg 8+ tags each device with its kind on the same line instead of
# printing "DirectShow audio devices" section headers.
_TAGGED = re.compile(r'"([^"]+)"\s*\((audio|video|none)\)\s*$')


@runtime_checkable
class Recorder(Protocol):
    """Records microphone audio to WAV files."""

    def record(self, seconds: float) -> Path:
        """Record ``seconds`` of audio and return a new WAV path."""
        ...

    def record_utterance(self, max_seconds: float) -> Path | None:
        """Record until the speaker stops talking; ``None`` if nobody spoke."""
        ...

    def discard(self, path: Path) -> None:
        """Delete a recorded file once the caller no longer needs it."""
        ...

    def close(self) -> None:
        """Release resources (temporary files)."""
        ...


def build_recorder(config: AudioConfig) -> Recorder:
    """Construct the recorder selected by ``config.backend``.

    Raises:
        ValueError: for an unknown backend.
    """
    return CommandRecorder(config)


class CommandRecorder:
    """A :class:`Recorder` backed by a command-line capture tool."""

    def __init__(self, config: AudioConfig, argv: Sequence[str] | None = None) -> None:
        self._config = config.validated()
        # ``argv`` overrides the command built from ``config.backend`` (used by
        # tests and custom capture tools).
        self._argv_override = list(argv) if argv is not None else None
        self._argv_cache: list[str] | None = None
        self._work_dir: Path | None = None
        self._counter = 0

    def record(self, seconds: float) -> Path:
        """Record ``seconds`` of audio and return a new WAV path."""
        if seconds <= 0:
            raise ValueError("seconds must be positive")
        frames = round(seconds * self._config.sample_rate)
        nbytes = frames * _BYTES_PER_SAMPLE * self._config.channels
        capture = _Capture(self._argv(), nbytes)
        try:
            pcm = capture.read_chunk(seconds + _STALL_TIMEOUT_S)
        finally:
            capture.close()
        return self._write("clip", pcm)

    def record_utterance(self, max_seconds: float) -> Path | None:
        """Record until trailing silence; return ``None`` if no speech was heard."""
        endpointer = Endpointer(
            self._config.sample_rate,
            threshold=self._config.silence_threshold,
            silence_seconds=self._config.silence_seconds,
            max_seconds=max_seconds,
        )
        capture = _Capture(self._argv(), endpointer.frame_bytes)
        chunks: list[bytes] = []
        try:
            while True:
                frame = capture.read_chunk(_STALL_TIMEOUT_S)
                chunks.append(frame)
                if endpointer.feed(frame):
                    break
        finally:
            capture.close()
        if not endpointer.speech_started:
            return None
        return self._write("utterance", b"".join(chunks))

    def discard(self, path: Path) -> None:
        """Delete one recorded file (missing files are ignored)."""
        Path(path).unlink(missing_ok=True)

    def close(self) -> None:
        """Remove the temporary directory holding recorded clips (idempotent)."""
        if self._work_dir is not None:
            shutil.rmtree(self._work_dir, ignore_errors=True)
            self._work_dir = None

    def _argv(self) -> list[str]:
        if self._argv_override is not None:
            return self._argv_override
        # Resolving the command can query ffmpeg for its audio device; do that
        # once per recorder, not on every one-second wake hop.
        if self._argv_cache is None:
            self._argv_cache = _build_command(self._config)
        return list(self._argv_cache)

    def _write(self, prefix: str, pcm: bytes) -> Path:
        if self._work_dir is None:
            self._work_dir = Path(tempfile.mkdtemp(prefix="nova-audio-"))
        self._counter += 1
        path = self._work_dir / f"{prefix}-{self._counter:04d}.wav"
        return write_wav(path, pcm, self._config.sample_rate, self._config.channels)


class _Capture:
    """One running capture process with a stdout reader and a stderr sink.

    stderr goes to an anonymous temp file rather than a pipe: nothing reads it
    while capturing, and a pipe would block the tool once its buffer filled.
    """

    def __init__(self, argv: list[str], chunk_bytes: int) -> None:
        self._chunk_bytes = chunk_bytes
        self._stderr: IO[bytes] = tempfile.TemporaryFile()
        popen_kwargs: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": self._stderr}
        if not is_windows():
            # Own process group so close() can stop wrapper scripts and their
            # children together.
            popen_kwargs["start_new_session"] = True
        try:
            self._process = subprocess.Popen(argv, **popen_kwargs)
        except OSError as exc:
            self._stderr.close()
            raise AudioUnavailable(f"failed to start audio capture ({argv[0]}): {exc}") from exc
        self._reader = _ChunkReader(self._process.stdout, chunk_bytes)

    def read_chunk(self, timeout: float) -> bytes:
        """Return the next full chunk, or raise if the tool ends or stalls."""
        chunk = self._reader.get(timeout)
        if chunk is None or len(chunk) != self._chunk_bytes:
            detail = self._stderr_text()
            message = "audio capture ended early"
            raise AudioError(f"{message}: {detail}" if detail else message)
        return chunk

    def close(self) -> None:
        process = self._process
        _stop_process_tree(process)
        self._reader.join(_PROCESS_STOP_TIMEOUT_S)
        # Close stdout only once the reader is done: closing a buffered stream
        # that another thread is blocked reading waits for that read to return.
        if not self._reader.is_alive() and process.stdout is not None:
            if not process.stdout.closed:
                process.stdout.close()
        if not self._stderr.closed:
            self._stderr.close()

    def _stderr_text(self) -> str:
        try:
            self._stderr.seek(0)
            return self._stderr.read().decode("utf-8", "replace").strip()
        except OSError, ValueError:
            return ""


class _ChunkReader:
    """Reads fixed-size chunks from a pipe in a daemon thread.

    Reading in a thread lets the caller time out when a capture tool stalls
    instead of blocking the assistant forever.
    """

    def __init__(self, stream: IO[bytes], chunk_bytes: int) -> None:
        self._stream = stream
        self._chunk_bytes = chunk_bytes
        self._queue: queue.Queue[bytes | None | Exception] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="nova-capture-reader", daemon=True)
        self._thread.start()

    def get(self, timeout: float) -> bytes | None:
        """Return the next chunk, ``None`` on EOF; raise AudioError on stall."""
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise AudioError(f"audio capture stalled for more than {timeout:.0f}s") from exc
        if isinstance(item, Exception):
            raise AudioError(f"audio capture failed: {item}") from item
        return item

    def join(self, timeout: float) -> None:
        self._thread.join(timeout=timeout)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        try:
            while True:
                chunk = self._stream.read(self._chunk_bytes)
                if not chunk:
                    self._queue.put(None)
                    return
                self._queue.put(chunk)
        except (OSError, ValueError) as exc:
            self._queue.put(exc)


def _build_command(config: AudioConfig) -> list[str]:
    """Return the capture argv for the configured backend (raw PCM on stdout)."""
    backend = default_backend() if config.backend == BACKEND_AUTO else config.backend
    rate = str(config.sample_rate)
    channels = str(config.channels)
    if backend == BACKEND_PARECORD:
        return [
            "parecord",
            f"--rate={rate}",
            f"--channels={channels}",
            "--format=s16le",
            "--raw",
        ]
    if backend == BACKEND_ARECORD:
        return ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", rate, "-c", channels]
    if backend == BACKEND_PWRECORD:
        return ["pw-record", "--rate", rate, "--channels", channels, "--format", "s16", "-"]
    if backend == BACKEND_FFMPEG:
        return _ffmpeg_command(config)
    raise ValueError(f"unknown audio backend {config.backend!r}")


def _ffmpeg_command(config: AudioConfig) -> list[str]:
    """Return the ffmpeg argv that streams 16-bit PCM to stdout.

    On Windows the input is a DirectShow audio device (named explicitly, or
    the first one ffmpeg reports); elsewhere it is a PulseAudio source.
    """
    device = config.device.strip()
    if is_windows():
        source = ["-f", "dshow", "-i", f"audio={device or _detect_dshow_device()}"]
    else:
        source = ["-f", "pulse", "-i", device or "default"]
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        *source,
        "-ac",
        str(config.channels),
        "-ar",
        str(config.sample_rate),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-",
    ]


def _detect_dshow_device() -> str:
    """Return the first DirectShow audio device reported by ffmpeg."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True,
            text=True,
            timeout=_DEVICE_LIST_TIMEOUT_S,
            check=False,
        )
    except OSError as exc:
        raise AudioUnavailable(f"failed to run ffmpeg to list audio devices: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioUnavailable("ffmpeg timed out listing audio devices") from exc
    device = parse_dshow_audio_device(result.stderr)
    if device is None:
        raise AudioUnavailable(
            'no ffmpeg DirectShow audio device found; set [audio] device = "<name>"'
        )
    return device


def _stop_process_tree(process: subprocess.Popen[bytes]) -> None:
    """Stop ``process`` and any children it spawned.

    Capture tools can be wrapper scripts (or ``.cmd`` shims) whose child holds
    stdout open; stopping only the direct child would leave the reader thread
    blocked on the pipe until its join timeout.
    """
    if process.poll() is not None:
        return
    if is_windows():
        _stop_windows_tree(process)
    else:
        _stop_posix_group(process)


def _stop_windows_tree(process: subprocess.Popen[bytes]) -> None:
    """Kill the process and its descendants with ``taskkill /T``."""
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            timeout=_PROCESS_STOP_TIMEOUT_S,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        log.debug("taskkill failed for pid %s", process.pid, exc_info=True)
    try:
        process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)


def _stop_posix_group(process: subprocess.Popen[bytes]) -> None:
    """Stop the capture's process group (it was started in its own session)."""
    _signal_group(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        pass
    # Whatever is left (a child that ignored SIGTERM, or a child outliving the
    # wrapper) is killed outright; the group is gone once the last one exits.
    _signal_group(process.pid, signal.SIGKILL)
    process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def parse_dshow_audio_device(output: str) -> str | None:
    """Return the first audio device name in ``ffmpeg -list_devices`` output.

    ffmpeg prints the list on stderr in one of two shapes:

    - ffmpeg 8+: every device line ends with its kind, e.g.
      ``"Microphone (Realtek(R) Audio)" (audio)``;
    - older releases: a ``DirectShow audio devices`` header followed by
      quoted device names.

    Each device has an indented ``Alternative name`` line that is not a device
    of its own.
    """
    in_audio = False
    for line in output.splitlines():
        if "Alternative name" in line:
            continue
        tagged = _TAGGED.search(line)
        if tagged:
            if tagged.group(2) == "audio":
                return tagged.group(1)
            continue
        if "DirectShow video devices" in line:
            in_audio = False
            continue
        if "DirectShow audio devices" in line:
            in_audio = True
            continue
        if not in_audio:
            continue
        match = _QUOTED.search(line)
        if match:
            return match.group(1)
    return None


__all__ = ["Recorder", "CommandRecorder", "build_recorder", "parse_dshow_audio_device"]
