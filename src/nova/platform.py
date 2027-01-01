"""Platform detection and per-platform defaults.

Nova runs on Linux and Windows. Modules ask this module which platform it is
on instead of reading ``sys.platform`` directly, so tests can simulate either
platform by monkeypatching :func:`is_windows`.
"""

from __future__ import annotations

import sys
from pathlib import Path


def is_windows() -> bool:
    """True when Nova is running on Windows."""
    return sys.platform == "win32"


def resolve_executable(path: Path) -> Path:
    """Return ``path`` with ``.exe`` on Windows when it has no suffix.

    Lets configs name a tool without a platform suffix (``whisper-cli``) and
    have it resolved when the tool is used, so config loading is identical on
    every platform. Paths that already carry a suffix (``.exe``, ``.cmd``,
    ``.py``) are returned unchanged.
    """
    if is_windows() and not path.suffix:
        return path.with_name(f"{path.name}.exe")
    return path


__all__ = ["is_windows", "resolve_executable"]
