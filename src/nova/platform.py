"""Platform detection and per-platform defaults.

Nova runs on Linux and Windows. Modules ask this module which platform it is
on instead of reading ``sys.platform`` directly, so tests can simulate either
platform by monkeypatching :func:`is_windows`.
"""

from __future__ import annotations

import sys


def is_windows() -> bool:
    """True when Nova is running on Windows."""
    return sys.platform == "win32"


def executable(name: str) -> str:
    """Return ``name`` with the platform's executable suffix (``.exe`` on Windows)."""
    return f"{name}.exe" if is_windows() else name


__all__ = ["is_windows", "executable"]
