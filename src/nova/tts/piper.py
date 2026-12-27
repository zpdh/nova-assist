"""Piper text-to-speech: synthesize a WAV with ``piper`` and play it.

Piper is a local neural text-to-speech engine. The ``piper`` binary reads text
from stdin and writes a WAV file; a separate player (``pw-play`` by default)
sends the WAV to the speakers.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from nova.tts.command import command_available, run_command
from nova.tts.config import TtsConfig
from nova.tts.errors import TtsError, TtsUnavailable

_SYNTH_TIMEOUT_S = 60.0
_PLAY_TIMEOUT_S = 120.0


class PiperSpeaker:
    """Speaks by synthesizing with ``piper`` and playing the WAV."""

    def __init__(self, config: TtsConfig) -> None:
        self._config = config.validated()
        self._piper = Path(config.piper_path)
        self._voice = Path(config.voice_path)
        self._player = Path(config.player_path)

    def speak(self, text: str) -> None:
        """Say ``text`` aloud."""
        # Piper reads one utterance per line; flatten newlines so a reply with
        # paragraphs stays a single synthesis run.
        text = " ".join(text.split())
        if not text:
            return
        self._check_available()
        with tempfile.TemporaryDirectory(prefix="nova-tts-") as tmp:
            wav_path = Path(tmp) / "speech.wav"
            self._synthesize(text, wav_path)
            self._play(wav_path)

    def close(self) -> None:
        """No-op: each utterance uses a short-lived process and temp file."""

    def _synthesize(self, text: str, wav_path: Path) -> None:
        run_command(
            [str(self._piper), "--model", str(self._voice), "--output_file", str(wav_path)],
            label="piper",
            timeout=_SYNTH_TIMEOUT_S,
            stdin=text + "\n",
        )
        if not wav_path.is_file():
            raise TtsError("piper did not produce a WAV file")

    def _play(self, wav_path: Path) -> None:
        run_command(
            [str(self._player), str(wav_path)], label="audio player", timeout=_PLAY_TIMEOUT_S
        )

    def _check_available(self) -> None:
        if not self._voice.is_file():
            raise TtsUnavailable(f"piper voice model not found: {self._voice}")
        if not command_available(self._piper):
            raise TtsUnavailable(f"piper binary not found: {self._piper}")
        if not command_available(self._player):
            raise TtsUnavailable(f"audio player not found: {self._player}")


__all__ = ["PiperSpeaker"]
