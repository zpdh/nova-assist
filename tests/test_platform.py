"""Tests for :mod:`nova.platform`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from nova.platform import is_windows, resolve_executable


def test_is_windows_matches_sys_platform():
    assert is_windows() is (sys.platform == "win32")


def test_is_windows_follows_sys_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert is_windows()

    monkeypatch.setattr(sys, "platform", "linux")
    assert not is_windows()


@pytest.mark.parametrize(
    ("platform", "name", "expected"),
    [
        ("win32", "whisper-cli", "whisper-cli.exe"),
        ("win32", "whisper-cli.exe", "whisper-cli.exe"),
        ("win32", "fake.cmd", "fake.cmd"),
        ("linux", "whisper-cli", "whisper-cli"),
    ],
)
def test_resolve_executable_adds_exe_only_on_windows(monkeypatch, platform, name, expected):
    monkeypatch.setattr(sys, "platform", platform)

    assert resolve_executable(Path("bin") / name) == Path("bin") / expected
