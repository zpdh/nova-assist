"""Microphone capture through a command-line recorder.

Spawns the capture tool selected by config for each recording, reads raw
16-bit little-endian PCM from its stdout, and writes 16 kHz mono WAV files that
the speech-to-text backends accept. One process per recording keeps the
backend simple and keeps stale audio from leaking between recordings.

Supported backends:

- ``parecord``  (PulseAudio / pipewire-pulse)
- ``arecord``   (ALSA)
- ``pw-record`` (PipeWire native)
"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Protocol, runtime_checkable

from nova.audio.config import (
    BACKEND_ARECORD,
    BACKEND_PARECORD,
    BACKEND_PWRECORD,
    AudioConfig,
)
from nova.audio.errors import AudioError, AudioUnavailable
from nova.audio.vad import Endpointer
from nova.audio.wav import write_wav

log = logging.getLogger(__name__)

_PROCESS_STOP_TIMEOUT_S = 5.0
# Extra time on top of the clip length before a silent capture counts as stalled.
_STALL_TIMEOUT_S = 5.0
_BYTES_PER_SAMPLE = 2  # s16le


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
        return self._argv_override or _build_command(self._config)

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
        try:
            self._process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=self._stderr)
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
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)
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
    rate = str(config.sample_rate)
    channels = str(config.channels)
    if config.backend == BACKEND_PARECORD:
        return [
            "parecord",
            f"--rate={rate}",
            f"--channels={channels}",
            "--format=s16le",
            "--raw",
        ]
    if config.backend == BACKEND_ARECORD:
        return ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", rate, "-c", channels]
    if config.backend == BACKEND_PWRECORD:
        return ["pw-record", "--rate", rate, "--channels", channels, "--format", "s16", "-"]
    raise ValueError(f"unknown audio backend {config.backend!r}")


__all__ = ["Recorder", "CommandRecorder", "build_recorder"]
