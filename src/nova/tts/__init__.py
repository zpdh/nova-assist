"""Text-to-speech: speak the assistant's replies.

The public surface is the :class:`Speaker` protocol and :func:`build_speaker`,
which selects an implementation from config. Backends keep synthesis-tool
details private.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from nova.tts.config import (
    BACKEND_ESPEAK,
    BACKEND_NONE,
    BACKEND_PIPER,
    TtsConfig,
)
from nova.tts.errors import TtsError, TtsUnavailable


@runtime_checkable
class Speaker(Protocol):
    """Speaks a reply aloud."""

    def speak(self, text: str) -> None:
        """Say ``text`` aloud."""
        ...

    def close(self) -> None:
        """Release any resources."""
        ...


def build_speaker(config: TtsConfig) -> Speaker:
    """Construct the speaker selected by ``config.backend``.

    Raises:
        ValueError: for an unknown backend.
    """
    # Imported lazily so importing nova.tts does not pull in subprocess.
    if config.backend == BACKEND_PIPER:
        from nova.tts.piper import PiperSpeaker

        return PiperSpeaker(config)
    if config.backend == BACKEND_ESPEAK:
        from nova.tts.espeak import EspeakSpeaker

        return EspeakSpeaker(config)
    if config.backend == BACKEND_NONE:
        from nova.tts.null import NullSpeaker

        return NullSpeaker()
    raise ValueError(f"unknown tts backend {config.backend!r}")


__all__ = [
    "Speaker",
    "build_speaker",
    "TtsConfig",
    "TtsError",
    "TtsUnavailable",
    "BACKEND_PIPER",
    "BACKEND_ESPEAK",
    "BACKEND_NONE",
]
