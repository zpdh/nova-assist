"""Configuration for the text-to-speech layer.

Values come from the ``[tts]`` section of ``config.toml`` and can be
overridden by ``NOVA_TTS_*`` environment variables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nova.platform import is_windows

BACKEND_PIPER = "piper"
BACKEND_ESPEAK = "espeak-ng"
BACKEND_NONE = "none"
_BACKENDS = frozenset({BACKEND_PIPER, BACKEND_ESPEAK, BACKEND_NONE})

# Special player value: play piper's WAV with the Windows built-in player
# (``winsound``) instead of spawning an external player binary.
PLAYER_WINSOUND = "winsound"

# Repo root: src/nova/tts/config.py -> repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]


def default_player_path() -> Path:
    """Return the player used when none is configured.

    Windows ships a WAV player in the standard library (``winsound``), so no
    external binary is needed; elsewhere the default is ``pw-play``.
    """
    return Path(PLAYER_WINSOUND) if is_windows() else Path("pw-play")


@dataclass(frozen=True)
class TtsConfig:
    """Settings for spoken replies."""

    backend: str = BACKEND_PIPER
    # Piper voice model (downloaded separately; see README).
    voice_path: Path = _REPO_ROOT / "models" / "piper" / "en_US-lessac-medium.onnx"
    # Command names are looked up on PATH; override with a path if needed.
    piper_path: Path = Path("piper")
    # Audio player for piper's WAV output (pw-play, paplay, aplay, ...), or
    # "winsound" for the built-in Windows player.
    player_path: Path = field(default_factory=default_player_path)
    espeak_path: Path = Path("espeak-ng")
    espeak_voice: str = "en-us"

    def validated(self) -> TtsConfig:
        """Return self after checking enumerations.

        Raises:
            ValueError: if ``backend`` is not a known value.
        """
        if self.backend not in _BACKENDS:
            raise ValueError(
                f"unknown tts backend {self.backend!r}; expected one of {sorted(_BACKENDS)}"
            )
        return self


__all__ = [
    "TtsConfig",
    "default_player_path",
    "BACKEND_PIPER",
    "BACKEND_ESPEAK",
    "BACKEND_NONE",
    "PLAYER_WINSOUND",
]
