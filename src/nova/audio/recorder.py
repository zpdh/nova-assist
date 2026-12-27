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
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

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
_BYTES_PER_SAMPLE = 2  # s16le


@runtime_checkable
class Recorder(Protocol):
    """Records microphone audio to WAV files."""

    def record(self, seconds: float) -> Path:
        """Record ``seconds`` of audio and return the WAV path."""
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
        """Record ``seconds`` of audio and return the WAV path."""
        if seconds <= 0:
            raise ValueError("seconds must be positive")
        frames = round(seconds * self._config.sample_rate)
        nbytes = frames * _BYTES_PER_SAMPLE * self._config.channels
        process = self._start()
        try:
            pcm = _read_exact(process.stdout, nbytes, process)
        finally:
            self._stop(process)
        return self._write("clip", pcm)

    def record_utterance(self, max_seconds: float) -> Path | None:
        """Record until trailing silence; return ``None`` if no speech was heard."""
        endpointer = Endpointer(
            self._config.sample_rate,
            threshold=self._config.silence_threshold,
            silence_seconds=self._config.silence_seconds,
            max_seconds=max_seconds,
        )
        process = self._start()
        chunks: list[bytes] = []
        try:
            while True:
                chunks.append(_read_exact(process.stdout, endpointer.frame_bytes, process))
                if endpointer.feed(chunks[-1]):
                    break
        finally:
            self._stop(process)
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

    def _start(self) -> subprocess.Popen[bytes]:
        argv = self._argv_override or _build_command(self._config)
        try:
            return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            raise AudioUnavailable(f"failed to start audio capture ({argv[0]}): {exc}") from exc

    def _stop(self, process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()

    def _write(self, prefix: str, pcm: bytes) -> Path:
        if self._work_dir is None:
            self._work_dir = Path(tempfile.mkdtemp(prefix="nova-audio-"))
        self._counter += 1
        path = self._work_dir / f"{prefix}-{self._counter:04d}.wav"
        return write_wav(path, pcm, self._config.sample_rate, self._config.channels)


def _read_exact(
    stream,
    nbytes: int,
    process: subprocess.Popen[bytes],
) -> bytes:
    """Read exactly ``nbytes`` from ``stream`` or raise if the process ends first."""
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            detail = _failure_detail(process)
            message = "audio capture ended early"
            raise AudioError(f"{message}: {detail}" if detail else message)
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _failure_detail(process: subprocess.Popen[bytes]) -> str:
    """Stop a failed capture process and return whatever it wrote to stderr."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=_PROCESS_STOP_TIMEOUT_S)
    if process.stderr is None or process.stderr.closed:
        return ""
    try:
        return process.stderr.read().decode("utf-8", "replace").strip()
    except OSError, ValueError:
        return ""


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
