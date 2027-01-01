"""Configuration for the speech-to-text layer.

Values come from the ``[stt]`` section of ``config.toml`` and can be overridden
by ``NOVA_STT_*`` environment variables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nova.platform import executable

BACKEND_SERVER = "server"
BACKEND_CLI = "cli"
_BACKENDS = frozenset({BACKEND_SERVER, BACKEND_CLI})

DEVICE_AUTO = "auto"
DEVICE_CPU = "cpu"
_DEVICES = frozenset({DEVICE_AUTO, DEVICE_CPU})

# Repo root: src/nova/stt/config.py -> repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_BIN_DIR = _REPO_ROOT / "third_party" / "whisper.cpp" / "build" / "bin"


def default_cli_path() -> Path:
    """Default ``whisper-cli`` path (``whisper-cli.exe`` on Windows)."""
    return _DEFAULT_BIN_DIR / executable("whisper-cli")


def default_server_path() -> Path:
    """Default ``whisper-server`` path (``whisper-server.exe`` on Windows)."""
    return _DEFAULT_BIN_DIR / executable("whisper-server")


@dataclass(frozen=True)
class SttConfig:
    """Settings for the speech-to-text backend."""

    backend: str = BACKEND_SERVER
    model_path: Path = _REPO_ROOT / "models" / "ggml-tiny.en.bin"
    cli_path: Path = field(default_factory=default_cli_path)
    server_path: Path = field(default_factory=default_server_path)
    threads: int = 4
    device: str = DEVICE_AUTO
    server_port: int = 18090

    def validated(self) -> SttConfig:
        """Return self after checking enumerations.

        Raises:
            ValueError: if ``backend`` or ``device`` is not a known value.
        """
        if self.backend not in _BACKENDS:
            raise ValueError(
                f"unknown stt backend {self.backend!r}; expected one of {sorted(_BACKENDS)}"
            )
        if self.device not in _DEVICES:
            raise ValueError(
                f"unknown stt device {self.device!r}; expected one of {sorted(_DEVICES)}"
            )
        return self


__all__ = [
    "SttConfig",
    "default_cli_path",
    "default_server_path",
    "BACKEND_SERVER",
    "BACKEND_CLI",
    "DEVICE_AUTO",
    "DEVICE_CPU",
]
