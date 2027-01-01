"""Tests for :func:`nova.app.build_assistant`."""

from __future__ import annotations

from nova.app import Assistant, ConsoleListener, build_assistant
from nova.audio.config import AudioConfig
from nova.config import Config, LlmConfig
from nova.store.config import StoreConfig
from nova.tts.config import BACKEND_NONE, TtsConfig


def test_build_assistant_wires_components(tmp_path):
    config = Config(
        llm=LlmConfig(api_key="key", model="model"),
        store=StoreConfig(db_path=tmp_path / "nova.db"),
        audio=AudioConfig(backend="ffmpeg", device="Test Mic"),
        tts=TtsConfig(backend=BACKEND_NONE),
    )
    listener = ConsoleListener("hey nova")

    assistant = build_assistant(config, listener, "s1")
    try:
        assert isinstance(assistant, Assistant)
        assert assistant.session_id == "s1"
    finally:
        assistant.close()
