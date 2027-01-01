"""Configuration for the audio capture layer.

Values come from the ``[audio]`` section of ``config.toml`` and can be
overridden by ``NOVA_AUDIO_*`` environment variables.
"""

from __future__ import annotations

from dataclasses import dataclass

from nova.platform import is_windows

BACKEND_AUTO = "auto"
BACKEND_FFMPEG = "ffmpeg"
BACKEND_PARECORD = "parecord"
BACKEND_ARECORD = "arecord"
BACKEND_PWRECORD = "pw-record"
_BACKENDS = frozenset(
    {BACKEND_AUTO, BACKEND_FFMPEG, BACKEND_PARECORD, BACKEND_ARECORD, BACKEND_PWRECORD}
)

# whisper.cpp only accepts 16 kHz mono 16-bit PCM, so the capture format is
# fixed rather than tunable.
REQUIRED_SAMPLE_RATE = 16000
REQUIRED_CHANNELS = 1


def default_backend() -> str:
    """Return the backend used for ``auto``: ffmpeg on Windows, parecord elsewhere."""
    return BACKEND_FFMPEG if is_windows() else BACKEND_PARECORD


@dataclass(frozen=True)
class AudioConfig:
    """Settings for microphone capture."""

    backend: str = BACKEND_AUTO
    sample_rate: int = REQUIRED_SAMPLE_RATE
    channels: int = REQUIRED_CHANNELS
    # Capture device for the ffmpeg backend: a DirectShow device name on
    # Windows (blank picks the first one), a PulseAudio source on Linux
    # (blank picks the default source).
    device: str = ""
    # RMS level below which a frame counts as silence (0..1 of full scale).
    silence_threshold: float = 0.02
    # Trailing silence (seconds) that ends a command utterance.
    silence_seconds: float = 0.8
    # Longest command utterance (seconds) recorded before giving up.
    max_utterance_seconds: float = 15.0
    # Rolling window (seconds) used to spot the wake phrase. The assistant
    # records clips half this long and transcribes the last two together.
    wake_window_seconds: float = 2.0

    def resolved_backend(self) -> str:
        """Return the backend for this platform (``auto`` resolves here)."""
        return default_backend() if self.backend == BACKEND_AUTO else self.backend

    def validated(self) -> AudioConfig:
        """Return self after checking enumerations and positive ranges.

        Raises:
            ValueError: if a setting is unknown or out of range, or a device
                is set for a backend that does not take one.
        """
        if self.backend not in _BACKENDS:
            raise ValueError(
                f"unknown audio backend {self.backend!r}; expected one of {sorted(_BACKENDS)}"
            )
        resolved = self.resolved_backend()
        if self.device.strip() and resolved != BACKEND_FFMPEG:
            raise ValueError(
                f"audio device is only supported by the ffmpeg backend, "
                f'not {resolved!r}; set backend = "ffmpeg" or clear device'
            )
        if self.sample_rate != REQUIRED_SAMPLE_RATE:
            raise ValueError(
                f"sample_rate must be {REQUIRED_SAMPLE_RATE} "
                f"(whisper.cpp expects 16 kHz audio), got {self.sample_rate}"
            )
        if self.channels != REQUIRED_CHANNELS:
            raise ValueError(
                f"channels must be {REQUIRED_CHANNELS} "
                f"(whisper.cpp expects mono audio), got {self.channels}"
            )
        if not 0.0 <= self.silence_threshold < 1.0:
            raise ValueError(f"silence_threshold must be in [0, 1), got {self.silence_threshold}")
        for name in ("silence_seconds", "max_utterance_seconds", "wake_window_seconds"):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        return self


__all__ = [
    "AudioConfig",
    "default_backend",
    "BACKEND_AUTO",
    "BACKEND_FFMPEG",
    "BACKEND_PARECORD",
    "BACKEND_ARECORD",
    "BACKEND_PWRECORD",
    "REQUIRED_SAMPLE_RATE",
    "REQUIRED_CHANNELS",
]
