"""Tests for the tts section of :func:`nova.config.Config.load`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from nova.config import ENV_PREFIX, Config
from nova.tts.config import default_player_path


def _clear_nova_env(monkeypatch) -> None:
    for key in [k for k in os.environ if k.startswith(ENV_PREFIX)]:
        monkeypatch.delenv(key, raising=False)


def _llm_env(monkeypatch) -> None:
    monkeypatch.setenv(f"{ENV_PREFIX}LLM_API_KEY", "k")
    monkeypatch.setenv(f"{ENV_PREFIX}LLM_MODEL", "m")


def test_tts_defaults(monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)

    cfg = Config.load(path=Path("/nonexistent/config.toml"))

    assert cfg.tts.backend == "piper"
    assert cfg.tts.voice_path.name == "en_US-lessac-medium.onnx"
    assert cfg.tts.player_path == default_player_path()
    assert cfg.tts.espeak_voice == "en-us"


def test_tts_toml_section(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "[tts]\n"
        'backend = "espeak-ng"\n'
        'voice_path = "voices/custom.onnx"\n'
        'player_path = "paplay"\n'
        'espeak_voice = "en-gb"\n'
    )

    cfg = Config.load(path=cfg_file)

    assert cfg.tts.backend == "espeak-ng"
    # Model files resolve against the config directory ...
    assert cfg.tts.voice_path == tmp_path / "voices" / "custom.onnx"
    # ... but command names stay as written so they resolve on PATH.
    assert cfg.tts.player_path == Path("paplay")
    assert cfg.tts.espeak_voice == "en-gb"


def test_tts_env_overrides_toml(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[tts]\nbackend = "espeak-ng"\n')
    monkeypatch.setenv(f"{ENV_PREFIX}TTS_BACKEND", "none")
    monkeypatch.setenv(f"{ENV_PREFIX}TTS_ESPEAK_VOICE", "pt-br")
    monkeypatch.setenv(f"{ENV_PREFIX}TTS_VOICE_PATH", str(tmp_path / "env.onnx"))

    cfg = Config.load(path=cfg_file)

    assert cfg.tts.backend == "none"
    assert cfg.tts.espeak_voice == "pt-br"
    assert cfg.tts.voice_path == tmp_path / "env.onnx"


def test_tts_unknown_backend_raises(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[tts]\nbackend = "hal9000"\n')

    with pytest.raises(ValueError, match="unknown tts backend"):
        Config.load(path=cfg_file)


def test_default_player_is_platform_specific(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert default_player_path() == Path("winsound")

    monkeypatch.setattr(sys, "platform", "linux")
    assert default_player_path() == Path("pw-play")


def test_blank_player_path_falls_back_to_platform_default(tmp_path, monkeypatch):
    _clear_nova_env(monkeypatch)
    _llm_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[tts]\nplayer_path = ""\n')
    monkeypatch.setattr(sys, "platform", "win32")

    cfg = Config.load(path=cfg_file)

    assert cfg.tts.player_path == Path("winsound")
