"""Tests for :func:`nova.stt.build_transcriber` and SttConfig."""

from __future__ import annotations

import pytest

from nova.stt import Transcriber, build_transcriber
from nova.stt.cli import WhisperCliTranscriber
from nova.stt.config import BACKEND_CLI, BACKEND_SERVER, SttConfig
from nova.stt.server import WhisperServerTranscriber


def test_factory_returns_server_transcriber():
    result = build_transcriber(SttConfig(backend=BACKEND_SERVER))

    assert isinstance(result, WhisperServerTranscriber)
    assert isinstance(result, Transcriber)


def test_factory_returns_cli_transcriber():
    result = build_transcriber(SttConfig(backend=BACKEND_CLI))

    assert isinstance(result, WhisperCliTranscriber)


def test_factory_rejects_unknown_backend():
    with pytest.raises(ValueError, match="unknown stt backend"):
        build_transcriber(SttConfig(backend="nope"))


def test_config_validated_rejects_unknown_backend():
    with pytest.raises(ValueError, match="unknown stt backend"):
        SttConfig(backend="nope").validated()


def test_config_validated_rejects_unknown_device():
    with pytest.raises(ValueError, match="unknown stt device"):
        SttConfig(device="gpu").validated()


def test_default_binaries_do_not_depend_on_the_platform(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "platform", "win32")
    on_windows = SttConfig()
    monkeypatch.setattr(sys, "platform", "linux")
    on_linux = SttConfig()

    assert on_windows == on_linux
    assert on_windows.cli_path.name == "whisper-cli"
    assert on_windows.server_path.name == "whisper-server"


def test_transcribers_resolve_the_binary_for_the_platform(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "platform", "win32")
    cli = WhisperCliTranscriber(SttConfig(backend=BACKEND_CLI))
    server = WhisperServerTranscriber(SttConfig(backend=BACKEND_SERVER))
    try:
        assert cli._binary.name == "whisper-cli.exe"
        assert server._binary.name == "whisper-server.exe"
    finally:
        server.close()

    monkeypatch.setattr(sys, "platform", "linux")
    assert WhisperCliTranscriber(SttConfig(backend=BACKEND_CLI))._binary.name == "whisper-cli"
