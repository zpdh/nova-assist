"""Tests for :mod:`nova.platform`."""

from __future__ import annotations

import sys

import pytest

from nova.platform import executable, is_windows


def test_is_windows_matches_sys_platform():
    assert is_windows() is (sys.platform == "win32")


def test_is_windows_follows_sys_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert is_windows()

    monkeypatch.setattr(sys, "platform", "linux")
    assert not is_windows()


@pytest.mark.parametrize(
    ("platform", "expected"),
    [("win32", "whisper-cli.exe"), ("linux", "whisper-cli"), ("darwin", "whisper-cli")],
)
def test_executable_appends_exe_only_on_windows(monkeypatch, platform, expected):
    monkeypatch.setattr(sys, "platform", platform)

    assert executable("whisper-cli") == expected
