"""Microphone capture through a command-line recorder.

Runs the capture tool selected by config as one long-lived process, reads raw
16-bit little-endian PCM from its stdout, and writes 16 kHz mono WAV files that
the speech-to-text backends accept. Keeping the process running makes clips
follow each other without gaps (a fresh ffmpeg process on Windows takes about
half a second to open a DirectShow device), and ``flush()`` drops buffered
audio before wake listening resumes so stale audio from thinking or speaking is
discarded.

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
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, Protocol, runtime_checkable

from nova.audio.config import (
    BACKEND_ARECORD,
    BACKEND_FFMPEG,
    BACKEND_PARECORD,
    BACKEND_PWRECORD,
    AudioConfig,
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
# How long an early-exit error waits for the stderr reader to drain the pipe.
_STDERR_DRAIN_TIMEOUT_S = 1.0
# Trailing stderr kept for error messages: a long-lived tool may log plenty
# over a session, so only the newest bytes are retained.
_STDERR_TAIL_BYTES = 4096
_STDERR_READ_BYTES = 1024
_BYTES_PER_SAMPLE = 2  # s16le
# Granularity of pipe reads; also the most stale audio a flush can leave behind.
_READ_BLOCK_BYTES = 2048
# Newest audio kept when nobody is reading. Older backlog is dropped so memory
# stays bounded while the assistant thinks or speaks and the next clip starts
# from recent audio.
_MAX_BACKLOG_SECONDS = 2.0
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

    def flush(self) -> None:
        """Drop audio buffered since the last read so the next recording is live.

        Idempotent, and a no-op before the first recording or after
        :meth:`close`. Callers must not run it concurrently with
        :meth:`record` or :meth:`record_utterance`.
        """
        ...

    def close(self) -> None:
        """Release resources (capture process, temporary files)."""
        ...


class NullRecorder:
    """A recorder for text-only runs: capture is never requested.

    Lets the assistant be built without resolving or starting a capture tool,
    so ``python -m nova --text`` works without ffmpeg or a microphone.
    """

    def record(self, seconds: float) -> Path:
        raise AudioUnavailable("microphone capture is disabled")

    def record_utterance(self, max_seconds: float) -> Path | None:
        raise AudioUnavailable("microphone capture is disabled")

    def discard(self, path: Path) -> None:
        """Delete one recorded file (missing files are ignored)."""
        Path(path).unlink(missing_ok=True)

    def flush(self) -> None:
        """No-op: nothing is buffered."""

    def close(self) -> None:
        """No-op: nothing to release."""


def build_recorder(config: AudioConfig) -> Recorder:
    """Construct the recorder selected by ``config.backend``.

    Raises:
        ValueError: for an unknown backend or an invalid setting.
        AudioUnavailable: if the capture command cannot be resolved, e.g. no
            ffmpeg DirectShow audio device when the Windows device is blank.
    """
    return CommandRecorder(config)


class CommandRecorder:
    """A :class:`Recorder` backed by a command-line capture tool.

    The capture command is resolved at construction; on Windows with a blank
    device that runs ``ffmpeg -list_devices`` (up to a few seconds) and raises
    :class:`AudioUnavailable` immediately if no device is found.
    """

    def __init__(self, config: AudioConfig, argv: Sequence[str] | None = None) -> None:
        self._config = config.validated()
        # ``argv`` overrides the command built from ``config.backend`` (used by
        # tests and custom capture tools).
        self._argv_override = list(argv) if argv is not None else None
        # Build the command up front so a missing tool or an empty ffmpeg
        # DirectShow device list fails at startup, not on the first wake clip.
        # The listing subprocess then runs once, not on every wake hop.
        self._argv_cache: list[str] | None = (
            None if self._argv_override is not None else _build_command(self._config)
        )
        self._capture: _Capture | None = None
        self._work_dir: Path | None = None
        self._counter = 0
        self._max_backlog_bytes = max(
            int(
                self._config.sample_rate
                * _BYTES_PER_SAMPLE
                * self._config.channels
                * _MAX_BACKLOG_SECONDS
            ),
            _READ_BLOCK_BYTES * 4,
        )

    def record(self, seconds: float) -> Path:
        """Record ``seconds`` of audio and return a new WAV path."""
        if seconds <= 0:
            raise ValueError("seconds must be positive")
        frames = round(seconds * self._config.sample_rate)
        nbytes = frames * _BYTES_PER_SAMPLE * self._config.channels
        pcm = self._read(nbytes, seconds + _STALL_TIMEOUT_S)
        return self._write("clip", pcm)

    def record_utterance(self, max_seconds: float) -> Path | None:
        """Record until trailing silence; return ``None`` if no speech was heard."""
        endpointer = Endpointer(
            self._config.sample_rate,
            threshold=self._config.silence_threshold,
            silence_seconds=self._config.silence_seconds,
            max_seconds=max_seconds,
        )
        chunks: list[bytes] = []
        while True:
            frame = self._read(endpointer.frame_bytes, _STALL_TIMEOUT_S)
            chunks.append(frame)
            if endpointer.feed(frame):
                break
        if not endpointer.speech_started:
            return None
        return self._write("utterance", b"".join(chunks))

    def discard(self, path: Path) -> None:
        """Delete one recorded file (missing files are ignored)."""
        Path(path).unlink(missing_ok=True)

    def flush(self) -> None:
        """Drop audio buffered since the last read so the next recording is live.

        Idempotent; does nothing before the first recording or after close().
        """
        if self._capture is not None:
            self._capture.flush()

    def close(self) -> None:
        """Stop the capture process and remove recorded clips (idempotent)."""
        self._drop_capture()
        if self._work_dir is not None:
            shutil.rmtree(self._work_dir, ignore_errors=True)
            self._work_dir = None

    def _read(self, nbytes: int, timeout: float) -> bytes:
        capture = self._active_capture()
        try:
            return capture.read_exact(nbytes, timeout)
        except AudioError:
            # A dead or stalled tool is discarded so the next attempt starts a
            # fresh capture process instead of reading the same broken pipe.
            self._drop_capture()
            if self._detects_device():
                # The auto-detected device may be why capture failed; look it
                # up again on the next attempt instead of retrying it forever.
                self._argv_cache = None
            raise

    def _active_capture(self) -> _Capture:
        capture = self._capture
        if capture is not None and capture.alive():
            return capture
        # Clear and close the dead capture before building the replacement, so
        # a failed restart cannot leave the closed capture referenced.
        self._drop_capture()
        self._capture = _Capture(self._argv(), self._max_backlog_bytes)
        return self._capture

    def _drop_capture(self) -> None:
        capture = self._capture
        self._capture = None
        if capture is not None:
            capture.close()

    def _argv(self) -> list[str]:
        if self._argv_override is not None:
            return self._argv_override
        if self._argv_cache is None:
            self._argv_cache = _build_command(self._config)
        return list(self._argv_cache)

    def _detects_device(self) -> bool:
        """True when the command picks the Windows device by listing them."""
        return (
            is_windows()
            and self._config.resolved_backend() == BACKEND_FFMPEG
            and not self._config.device.strip()
        )

    def _write(self, prefix: str, pcm: bytes) -> Path:
        if self._work_dir is None:
            self._work_dir = Path(tempfile.mkdtemp(prefix="nova-audio-"))
        self._counter += 1
        path = self._work_dir / f"{prefix}-{self._counter:04d}.wav"
        return write_wav(path, pcm, self._config.sample_rate, self._config.channels)


class _Capture:
    """One running capture process with drained stdout and stderr pipes.

    Both pipes are drained by daemon threads: stdout feeds the recorder's
    bounded buffer, and stderr keeps only its trailing bytes for error
    messages. A pipe nobody reads would block the tool once its buffer filled,
    and a temp file or full buffer would grow for the whole session.
    """

    def __init__(self, argv: list[str], max_buffer_bytes: int) -> None:
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if not is_windows():
            # Own process group so close() can stop wrapper scripts and their
            # children together.
            popen_kwargs["start_new_session"] = True
        try:
            self._process = subprocess.Popen(argv, **popen_kwargs)
        except OSError as exc:
            raise AudioUnavailable(f"failed to start audio capture ({argv[0]}): {exc}") from exc
        self._reader = _StreamReader(self._process.stdout, max_buffer_bytes)
        self._stderr = _TailReader(self._process.stderr)

    def alive(self) -> bool:
        """True while the capture process is still running."""
        return self._process.poll() is None

    def read_exact(self, nbytes: int, timeout: float) -> bytes:
        """Return the next ``nbytes`` of PCM, or raise if the tool ends or stalls."""
        data = self._reader.read_exact(nbytes, timeout)
        if data is None:
            # The tool is gone; let the stderr reader finish draining before
            # building the error message from its tail.
            self._stderr.join(_STDERR_DRAIN_TIMEOUT_S)
            detail = self._stderr.text()
            message = "audio capture ended early"
            raise AudioError(f"{message}: {detail}" if detail else message)
        return data

    def flush(self) -> None:
        """Drop audio the tool already produced, so the next read is live."""
        self._reader.clear()

    def close(self) -> None:
        process = self._process
        _stop_process_tree(process)
        # One deadline for both readers: normally they see EOF as soon as the
        # tool is gone. A reader still alive after it belongs to a Windows
        # orphan holding the pipe and stays a daemon thread until that process
        # exits; closing its pipe from here could block on the pending read.
        deadline = time.monotonic() + _PROCESS_STOP_TIMEOUT_S
        self._reader.join(max(0.0, deadline - time.monotonic()))
        self._stderr.join(max(0.0, deadline - time.monotonic()))
        # Close the pipes only once their readers are done: closing a buffered
        # stream that another thread is blocked reading waits for that read.
        _close_if_unread(self._reader, process.stdout)
        _close_if_unread(self._stderr, process.stderr)


def _close_if_unread(reader: _StreamReader | _TailReader, stream: IO[bytes] | None) -> None:
    if stream is not None and not reader.is_alive() and not stream.closed:
        stream.close()


class _StreamReader:
    """Reads a pipe in a daemon thread into a bounded byte buffer.

    Reading in a thread lets callers time out when a capture tool stalls
    instead of blocking the assistant forever. The buffer keeps only the newest
    ``max_buffer_bytes``: audio produced while nobody reads is mostly dropped
    oldest-first instead of growing without bound.
    """

    def __init__(self, stream: IO[bytes], max_buffer_bytes: int) -> None:
        self._stream = stream
        self._max_buffer_bytes = max_buffer_bytes
        self._cond = threading.Condition()
        self._buffer = bytearray()
        self._epoch = 0
        self._eof = False
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="nova-capture-reader", daemon=True)
        self._thread.start()

    def read_exact(self, nbytes: int, timeout: float) -> bytes | None:
        """Return ``nbytes`` of audio, or ``None`` on EOF; raise AudioError on stall."""
        deadline = time.monotonic() + timeout
        collected = bytearray()
        with self._cond:
            while len(collected) < nbytes:
                if self._buffer:
                    take = min(nbytes - len(collected), len(self._buffer))
                    collected += self._buffer[:take]
                    del self._buffer[:take]
                    continue
                if self._error is not None:
                    raise AudioError(f"audio capture failed: {self._error}") from self._error
                if self._eof:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AudioError(f"audio capture stalled for more than {timeout:.1f}s")
                self._cond.wait(remaining)
        return bytes(collected)

    def clear(self) -> None:
        """Drop everything buffered so far.

        Bumping the epoch makes the reader discard the block it was reading
        when the clear happened, so stale audio cannot land after it (at most
        one read block of live audio, about 64 ms, is dropped as well). EOF
        and error state are kept: flushing cannot revive a dead capture.
        """
        with self._cond:
            self._epoch += 1
            self._buffer.clear()

    def join(self, timeout: float) -> None:
        self._thread.join(timeout=timeout)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    epoch = self._epoch
                # read1 returns as soon as some bytes are available; read()
                # would wait for the full block and stall on short clips.
                block = self._stream.read1(_READ_BLOCK_BYTES)
                with self._cond:
                    if not block:
                        self._eof = True
                        self._cond.notify_all()
                        return
                    if epoch == self._epoch:
                        self._append(block)
                        self._cond.notify_all()
        except (OSError, ValueError) as exc:
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    def _append(self, block: bytes) -> None:
        """Append ``block``, dropping the oldest bytes past the backlog cap."""
        self._buffer.extend(block)
        _trim_backlog(self._buffer, self._max_buffer_bytes)


def _trim_backlog(buffer: bytearray, max_bytes: int) -> None:
    """Drop the oldest bytes past ``max_bytes`` in whole 16-bit samples."""
    excess = len(buffer) - max_bytes
    if excess > 0:
        excess += excess % _BYTES_PER_SAMPLE
        del buffer[:excess]


class _TailReader:
    """Drains a stream on a daemon thread, keeping only its trailing bytes."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self._lock = threading.Lock()
        self._tail = bytearray()
        self._thread = threading.Thread(target=self._run, name="nova-capture-stderr", daemon=True)
        self._thread.start()

    def text(self) -> str:
        """Return the retained tail decoded as UTF-8."""
        with self._lock:
            return self._tail.decode("utf-8", "replace").strip()

    def join(self, timeout: float) -> None:
        self._thread.join(timeout=timeout)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        try:
            while True:
                block = self._stream.read1(_STDERR_READ_BYTES)
                if not block:
                    return
                with self._lock:
                    self._tail.extend(block)
                    excess = len(self._tail) - _STDERR_TAIL_BYTES
                    if excess > 0:
                        del self._tail[:excess]
        except OSError, ValueError:
            return


def _build_command(config: AudioConfig) -> list[str]:
    """Return the capture argv for the configured backend (raw PCM on stdout)."""
    backend = config.resolved_backend()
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
    the first one ffmpeg reports, logged when chosen) with a small device
    buffer so audio arrives with little lag; elsewhere it is a PulseAudio
    source.
    """
    device = config.device.strip()
    if is_windows():
        if not device:
            device = _detect_dshow_device()
            log.info("using ffmpeg DirectShow audio device %r", device)
        source = [
            "-f",
            "dshow",
            "-audio_buffer_size",
            "50",
            "-i",
            f"audio={device}",
        ]
    else:
        if not device:
            log.debug("using the default PulseAudio source")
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
            # ffmpeg prints UTF-8; the Windows ANSI code page would mangle or
            # reject non-ASCII device names.
            encoding="utf-8",
            errors="replace",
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
    blocked on the pipe until its join timeout. On POSIX the whole process
    group is signalled even when the direct child has already exited. On
    Windows ``taskkill /T`` needs a live parent, so an already-exited parent
    is left alone (and its children may hold the pipe until the join timeout).
    """
    if is_windows():
        if process.poll() is None:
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


__all__ = [
    "Recorder",
    "CommandRecorder",
    "NullRecorder",
    "build_recorder",
    "parse_dshow_audio_device",
]
