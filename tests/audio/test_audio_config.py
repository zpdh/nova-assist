"""Tests for the audio section of :func:`nova.config.Config.load`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from nova.audio.config import default_backend
from nova.config import ENV_PREFIX, Config


def _clear_nova_env(monkeypatch) -> None:
    for key in [k for k in os.environ if k.startswith(ENV_PREFIX)]:
        monkeypatch.delenv(key, raising=False)


def _llm_env(monkeypatch) -> None:
    monkeypatch.setenv(f"{ENV_PREFIX}LLM_API_KEY", "k")
    monkeypatch.setenv(f"{ENV_PREFIX}LLM_MODEL", "m")


def test_audio_defaults(monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)

    cfg = Config.load(path=Path("/nonexistent/config.toml"))

    assert cfg.audio.backend == "auto"
    assert cfg.audio.device == ""
    assert cfg.audio.sample_rate == 16000
    assert cfg.audio.channels == 1
    assert cfg.audio.silence_threshold == 0.02
    assert cfg.audio.silence_seconds == 0.8
    assert cfg.audio.max_utterance_seconds == 15.0
    assert cfg.audio.wake_window_seconds == 2.0


def test_audio_toml_section(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "[audio]\n"
        'backend = "arecord"\n'
        "silence_threshold = 0.05\n"
        "silence_seconds = 0.5\n"
        "max_utterance_seconds = 10.0\n"
        "wake_window_seconds = 3.0\n"
    )

    cfg = Config.load(path=cfg_file)

    assert cfg.audio.backend == "arecord"
    assert cfg.audio.sample_rate == 16000
    assert cfg.audio.channels == 1
    assert cfg.audio.silence_threshold == 0.05
    assert cfg.audio.silence_seconds == 0.5
    assert cfg.audio.max_utterance_seconds == 10.0
    assert cfg.audio.wake_window_seconds == 3.0


def test_audio_env_overrides_toml(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[audio]\nbackend = "arecord"\nsilence_seconds = 0.5\n')
    monkeypatch.setenv(f"{ENV_PREFIX}AUDIO_BACKEND", "pw-record")
    monkeypatch.setenv(f"{ENV_PREFIX}AUDIO_SILENCE_SECONDS", "1.5")

    cfg = Config.load(path=cfg_file)

    assert cfg.audio.backend == "pw-record"
    assert cfg.audio.silence_seconds == 1.5


def test_audio_unknown_backend_raises(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[audio]\nbackend = "microphone-9000"\n')

    with pytest.raises(ValueError, match="unknown audio backend"):
        Config.load(path=cfg_file)


def test_audio_invalid_threshold_raises(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[audio]\nsilence_threshold = 1.5\n")

    with pytest.raises(ValueError, match="silence_threshold"):
        Config.load(path=cfg_file)


def test_audio_rejects_stereo(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[audio]\nchannels = 2\n")

    with pytest.raises(ValueError, match="channels must be 1"):
        Config.load(path=cfg_file)


def test_audio_rejects_other_sample_rate(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[audio]\nsample_rate = 8000\n")

    with pytest.raises(ValueError, match="sample_rate must be 16000"):
        Config.load(path=cfg_file)


def test_audio_ffmpeg_device_from_toml(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[audio]\nbackend = "ffmpeg"\ndevice = "Stinger USB"\n')

    cfg = Config.load(path=cfg_file)

    assert cfg.audio.backend == "ffmpeg"
    assert cfg.audio.device == "Stinger USB"


def test_audio_device_env_override(monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    monkeypatch.setenv(f"{ENV_PREFIX}AUDIO_BACKEND", "ffmpeg")
    monkeypatch.setenv(f"{ENV_PREFIX}AUDIO_DEVICE", "USB Mic")

    cfg = Config.load(path=Path("/nonexistent/config.toml"))

    assert cfg.audio.device == "USB Mic"


def test_audio_device_requires_ffmpeg_backend(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[audio]\nbackend = "parecord"\ndevice = "USB Mic"\n')

    with pytest.raises(ValueError, match="only supported by the ffmpeg backend"):
        Config.load(path=cfg_file)

    # auto resolves to parecord on Linux, which would silently ignore the device.
    monkeypatch.setattr(sys, "platform", "linux")
    cfg_file.write_text('[audio]\ndevice = "USB Mic"\n')
    with pytest.raises(ValueError, match="only supported by the ffmpeg backend"):
        Config.load(path=cfg_file)

    monkeypatch.setattr(sys, "platform", "win32")
    cfg = Config.load(path=cfg_file)
    assert cfg.audio.device == "USB Mic"


def test_default_backend_is_platform_specific(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert default_backend() == "ffmpeg"

    monkeypatch.setattr(sys, "platform", "linux")
    assert default_backend() == "parecord"
