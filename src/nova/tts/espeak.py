"""espeak-ng text-to-speech: speak directly with ``espeak-ng``.

Lightweight with no model to download; the voice is robotic compared with
piper, so it is the fallback when a piper voice is not set up.
"""

from __future__ import annotations

from pathlib import Path

from nova.tts.command import command_available, run_command
from nova.tts.config import TtsConfig
from nova.tts.errors import TtsUnavailable

_SPEAK_TIMEOUT_S = 120.0


class EspeakSpeaker:
    """Speaks by invoking the ``espeak-ng`` binary."""

    def __init__(self, config: TtsConfig) -> None:
        self._config = config.validated()
        self._binary = Path(config.espeak_path)
        self._voice = config.espeak_voice

    def speak(self, text: str) -> None:
        """Say ``text`` aloud."""
        text = text.strip()
        if not text:
            return
        if not command_available(self._binary):
            raise TtsUnavailable(f"espeak-ng binary not found: {self._binary}")
        run_command(
            [str(self._binary), "-v", self._voice, "--", text],
            label="espeak-ng",
            timeout=_SPEAK_TIMEOUT_S,
        )

    def close(self) -> None:
        """No-op: each utterance is a short-lived process."""


__all__ = ["EspeakSpeaker"]
