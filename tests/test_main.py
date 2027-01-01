"""Tests for the :mod:`nova.__main__` command line."""

from __future__ import annotations

import io

import pytest

from nova import __main__ as cli
from nova.audio import AudioUnavailable
from nova.config import Config, LlmConfig


class FakeAssistant:
    def __init__(self):
        self.session_id = "s1"
        self.asked: list[str] = []
        self.ran = False
        self.closed = False
        self.run_error: BaseException | None = None

    def ask(self, text: str) -> str:
        self.asked.append(text)
        return "ok"

    def run(self) -> None:
        if self.run_error is not None:
            raise self.run_error
        self.ran = True

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def wired(monkeypatch):
    """Patch out config loading, logging and assistant construction."""
    config = Config(llm=LlmConfig(api_key="key", model="model"))
    assistant = FakeAssistant()
    captured = {"config": None, "listener": None, "session": "unset", "microphone": "unset"}

    def fake_build(config_arg, listener, session_id=None, *, microphone=True):
        captured["config"] = config_arg
        captured["listener"] = listener
        captured["session"] = session_id
        captured["microphone"] = microphone
        return assistant

    monkeypatch.setattr(cli, "setup_logging", lambda: None)
    monkeypatch.setattr(cli.Config, "load", classmethod(lambda cls: config))
    monkeypatch.setattr(cli, "build_assistant", fake_build)
    return assistant, captured


def test_parse_args_defaults():
    args = cli._parse_args([])

    assert args.text is False
    assert args.silent is False
    assert args.session is None


def test_parse_args_flags():
    args = cli._parse_args(["--text", "--silent", "--session", "demo"])

    assert args.text is True
    assert args.silent is True
    assert args.session == "demo"


def test_text_mode_answers_each_typed_line(wired, monkeypatch, capsys):
    assistant, captured = wired
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO("hello\n\nworld\n"))

    code = cli.main(["--text", "--session", "demo"])

    assert code == 0
    assert assistant.asked == ["hello", "world"]
    assert assistant.closed
    assert captured["session"] == "demo"
    assert captured["microphone"] is False  # text mode never touches capture
    assert "Session: s1" in capsys.readouterr().out


def test_voice_mode_runs_the_loop(wired):
    assistant, captured = wired

    assert cli.main([]) == 0
    assert assistant.ran
    assert assistant.closed
    assert captured["microphone"] is True


def test_silent_flag_disables_speech(wired, monkeypatch):
    _, captured = wired
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(""))

    cli.main(["--text", "--silent"])

    assert captured["config"].tts.backend == "none"


def test_speech_stays_enabled_by_default(wired, monkeypatch):
    _, captured = wired
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(""))

    cli.main(["--text"])

    assert captured["config"].tts.backend == "piper"


def test_keyboard_interrupt_exits_cleanly(wired):
    assistant, _ = wired
    assistant.run_error = KeyboardInterrupt()

    assert cli.main([]) == 0
    assert assistant.closed


def test_unavailable_audio_exits_with_error(wired, capsys):
    assistant, _ = wired
    assistant.run_error = AudioUnavailable("no microphone")

    assert cli.main([]) == 1
    assert assistant.closed
    assert "audio error: no microphone" in capsys.readouterr().err


def test_config_error_returns_2(monkeypatch, capsys):
    def broken_load(cls):
        raise ValueError("missing required environment variable NOVA_LLM_API_KEY")

    monkeypatch.setattr(cli, "setup_logging", lambda: None)
    monkeypatch.setattr(cli.Config, "load", classmethod(broken_load))

    assert cli.main([]) == 2
    assert "config error" in capsys.readouterr().err
