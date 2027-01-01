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


def test_default_binaries_are_platform_specific(monkeypatch):
    import sys

    from nova.stt.config import default_cli_path, default_server_path

    monkeypatch.setattr(sys, "platform", "win32")
    assert default_cli_path().name == "whisper-cli.exe"
    assert default_server_path().name == "whisper-server.exe"

    monkeypatch.setattr(sys, "platform", "linux")
    assert default_cli_path().name == "whisper-cli"
    assert default_server_path().name == "whisper-server"
