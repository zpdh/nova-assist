"""Shared pytest fixtures."""

from __future__ import annotations

import stat
import sys
from collections.abc import Callable
from pathlib import Path

import pytest


@pytest.fixture
def fake_script(tmp_path: Path) -> Callable[[str, str], Path]:
    """Write a fake external binary and return the path to run it.

    The body is Python source run as a script. On POSIX it gets a shebang and
    an exec bit; on Windows the OS cannot execute shebang scripts, so a ``.cmd``
    shim launching the script with the current interpreter is returned instead.
    """

    def write(name: str, body: str) -> Path:
        script = tmp_path / f"{name}.py"
        if sys.platform == "win32":
            script.write_text(body, encoding="utf-8")
            shim = tmp_path / f"{name}.cmd"
            shim.write_text(
                f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n',
                encoding="utf-8",
            )
            return shim
        script.write_text(f"#!/usr/bin/env python3\n{body}", encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        return script

    return write
