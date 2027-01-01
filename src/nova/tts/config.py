"""Configuration for the text-to-speech layer.

Values come from the ``[tts]`` section of ``config.toml`` and can be
overridden by ``NOVA_TTS_*`` environment variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from nova.platform import is_windows

BACKEND_PIPER = "piper"
BACKEND_ESPEAK = "espeak-ng"
BACKEND_NONE = "none"
_BACKENDS = frozenset({BACKEND_PIPER, BACKEND_ESPEAK, BACKEND_NONE})

# How piper's WAV is played: "builtin" uses the Windows standard-library
# player (winsound), "command" runs player_path, "auto" picks per platform.
PLAYER_AUTO = "auto"
PLAYER_BUILTIN = "builtin"
PLAYER_COMMAND = "command"
_PLAYERS = frozenset({PLAYER_AUTO, PLAYER_BUILTIN, PLAYER_COMMAND})

# Repo root: src/nova/tts/config.py -> repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class TtsConfig:
    """Settings for spoken replies."""

    backend: str = BACKEND_PIPER
    # Piper voice model (downloaded separately; see README).
    voice_path: Path = _REPO_ROOT / "models" / "piper" / "en_US-lessac-medium.onnx"
    # Command names are looked up on PATH; override with a path if needed.
    piper_path: Path = Path("piper")
    # Playback kind: "auto" (winsound on Windows, player_path elsewhere),
    # "builtin" (winsound, Windows only), or "command" (run player_path).
    player: str = PLAYER_AUTO
    # Audio player for piper's WAV output when player is "command"
    # (pw-play, paplay, aplay, ...).
    player_path: Path = Path("pw-play")
    espeak_path: Path = Path("espeak-ng")
    espeak_voice: str = "en-us"

    def resolved_player(self) -> str:
        """Return the playback kind for this platform (``builtin`` or ``command``)."""
        if self.player == PLAYER_AUTO:
            return PLAYER_BUILTIN if is_windows() else PLAYER_COMMAND
        return self.player

    def validated(self) -> TtsConfig:
        """Return self after checking enumerations and player settings.

        Raises:
            ValueError: if ``backend`` or ``player`` is unknown, the built-in
                player is selected off Windows, or a command player has no
                path.
        """
        if self.backend not in _BACKENDS:
            raise ValueError(
                f"unknown tts backend {self.backend!r}; expected one of {sorted(_BACKENDS)}"
            )
        if self.player not in _PLAYERS:
            raise ValueError(
                f"unknown tts player {self.player!r}; expected one of {sorted(_PLAYERS)}"
            )
        resolved = self.resolved_player()
        if resolved == PLAYER_BUILTIN and not is_windows():
            raise ValueError("tts player 'builtin' (winsound) is only available on Windows")
        if resolved == PLAYER_COMMAND and not self.player_path.name:
            raise ValueError("tts player_path must name a player command when player is 'command'")
        return self


__all__ = [
    "TtsConfig",
    "BACKEND_PIPER",
    "BACKEND_ESPEAK",
    "BACKEND_NONE",
    "PLAYER_AUTO",
    "PLAYER_BUILTIN",
    "PLAYER_COMMAND",
]
