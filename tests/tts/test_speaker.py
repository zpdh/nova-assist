"""Tests for the :mod:`nova.tts` speakers.

Fake ``piper``, player and ``espeak-ng`` scripts record what they were called
with, so no audio hardware or real engine is needed.
"""

from __future__ import annotations

import sys
import threading
import types

import pytest

from nova.tts import Speaker, build_speaker
from nova.tts import config as tts_config_mod
from nova.tts import piper as piper_mod
from nova.tts.command import command_available
from nova.tts.config import (
    BACKEND_ESPEAK,
    BACKEND_NONE,
    BACKEND_PIPER,
    PLAYER_BUILTIN,
    PLAYER_COMMAND,
    TtsConfig,
)
from nova.tts.errors import TtsError, TtsUnavailable
from nova.tts.espeak import EspeakSpeaker
from nova.tts.null import NullSpeaker
from nova.tts.piper import PiperSpeaker

_FAKE_PIPER = """
import os, sys

text = sys.stdin.read().strip()
open(os.environ["PIPER_LOG"], "w").write(text)
args = sys.argv[1:]
out = args[args.index("--output_file") + 1]
open(out, "wb").write(b"RIFF")
sys.exit(int(os.environ.get("PIPER_EXIT", "0")))
"""

_FAKE_PLAYER = """
import os, sys

open(os.environ["PLAYER_LOG"], "w").write(sys.argv[1])
sys.exit(int(os.environ.get("PLAYER_EXIT", "0")))
"""

_FAKE_ESPEAK = """
import os, sys

open(os.environ["ESPEAK_LOG"], "w").write(" ".join(sys.argv[1:]))
sys.exit(int(os.environ.get("ESPEAK_EXIT", "0")))
"""


def _piper(tmp_path, fake_script, monkeypatch, **overrides) -> PiperSpeaker:
    monkeypatch.setenv("PIPER_LOG", str(tmp_path / "piper.log"))
    monkeypatch.setenv("PLAYER_LOG", str(tmp_path / "player.log"))
    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"fake")
    settings = {
        "backend": BACKEND_PIPER,
        "voice_path": voice,
        "piper_path": fake_script("fake-piper", _FAKE_PIPER),
        "player": PLAYER_COMMAND,
        "player_path": fake_script("fake-player", _FAKE_PLAYER),
    }
    settings.update(overrides)
    return PiperSpeaker(TtsConfig(**settings))


def _espeak(fake_script, **overrides) -> EspeakSpeaker:
    settings = {
        "backend": BACKEND_ESPEAK,
        "espeak_path": fake_script("fake-espeak", _FAKE_ESPEAK),
    }
    settings.update(overrides)
    return EspeakSpeaker(TtsConfig(**settings))


def test_piper_synthesizes_then_plays(tmp_path, fake_script, monkeypatch):
    speaker = _piper(tmp_path, fake_script, monkeypatch)

    speaker.speak("hello there")

    assert (tmp_path / "piper.log").read_text() == "hello there"
    assert (tmp_path / "player.log").read_text().endswith("speech.wav")


def test_piper_flattens_newlines_into_one_utterance(tmp_path, fake_script, monkeypatch):
    speaker = _piper(tmp_path, fake_script, monkeypatch)

    speaker.speak("line one\n\nline two")

    assert (tmp_path / "piper.log").read_text() == "line one line two"


def test_piper_blank_text_is_a_noop(tmp_path, fake_script, monkeypatch):
    speaker = _piper(tmp_path, fake_script, monkeypatch)

    speaker.speak("   \n ")

    assert not (tmp_path / "piper.log").exists()
    assert not (tmp_path / "player.log").exists()


def test_piper_plays_through_winsound_on_windows(tmp_path, fake_script, monkeypatch):
    played = []
    monkeypatch.setattr(tts_config_mod, "is_windows", lambda: True)
    monkeypatch.setattr(piper_mod, "_play_winsound", played.append)
    speaker = _piper(tmp_path, fake_script, monkeypatch, player=PLAYER_BUILTIN)

    speaker.speak("hello there")

    assert (tmp_path / "piper.log").read_text() == "hello there"
    assert [path.name for path in played] == ["speech.wav"]
    assert not (tmp_path / "player.log").exists()  # no external player spawned


def test_builtin_player_is_rejected_off_windows(tmp_path, fake_script, monkeypatch):
    monkeypatch.setattr(tts_config_mod, "is_windows", lambda: False)

    with pytest.raises(ValueError, match="only available on Windows"):
        _piper(tmp_path, fake_script, monkeypatch, player=PLAYER_BUILTIN)


def test_auto_player_uses_player_path_off_windows(tmp_path, fake_script, monkeypatch):
    monkeypatch.setattr(tts_config_mod, "is_windows", lambda: False)
    speaker = _piper(tmp_path, fake_script, monkeypatch, player="auto")

    speaker.speak("hello there")

    assert (tmp_path / "player.log").read_text().endswith("speech.wav")


def _fake_winsound(play_sound) -> types.ModuleType:
    module = types.ModuleType("winsound")
    module.SND_FILENAME = 1
    module.PlaySound = play_sound
    return module


def test_winsound_playback_times_out_and_stops(tmp_path, monkeypatch):
    started = threading.Event()
    stopped = threading.Event()

    def play_sound(sound, flags):
        if flags == 0:
            stopped.set()
            return
        started.set()
        stopped.wait(5)

    monkeypatch.setitem(sys.modules, "winsound", _fake_winsound(play_sound))
    monkeypatch.setattr(piper_mod, "_PLAY_TIMEOUT_S", 0.05)
    wav = tmp_path / "speech.wav"
    wav.write_bytes(b"RIFF")

    with pytest.raises(TtsError, match="timed out"):
        piper_mod._play_winsound(wav)
    assert started.is_set()
    assert stopped.is_set()
    assert not [t for t in threading.enumerate() if t.name == "nova-winsound"]


def test_winsound_failure_raises_tts_error(tmp_path, monkeypatch):
    def play_sound(sound, flags):
        raise RuntimeError("no audio device")

    monkeypatch.setitem(sys.modules, "winsound", _fake_winsound(play_sound))
    wav = tmp_path / "speech.wav"
    wav.write_bytes(b"RIFF")

    with pytest.raises(TtsError, match="winsound could not play speech.wav: no audio device"):
        piper_mod._play_winsound(wav)


def test_piper_missing_binary_raises_unavailable(tmp_path, fake_script, monkeypatch):
    speaker = _piper(tmp_path, fake_script, monkeypatch, piper_path=tmp_path / "nope")

    with pytest.raises(TtsUnavailable, match="piper binary not found"):
        speaker.speak("hi")


def test_piper_missing_voice_raises_unavailable(tmp_path, fake_script, monkeypatch):
    speaker = _piper(tmp_path, fake_script, monkeypatch, voice_path=tmp_path / "nope.onnx")

    with pytest.raises(TtsUnavailable, match="voice model not found"):
        speaker.speak("hi")


def test_piper_missing_player_raises_unavailable(tmp_path, fake_script, monkeypatch):
    speaker = _piper(tmp_path, fake_script, monkeypatch, player_path=tmp_path / "nope")

    with pytest.raises(TtsUnavailable, match="audio player not found"):
        speaker.speak("hi")


def test_piper_failure_raises_tts_error_without_playing(tmp_path, fake_script, monkeypatch):
    monkeypatch.setenv("PIPER_EXIT", "3")
    speaker = _piper(tmp_path, fake_script, monkeypatch)

    with pytest.raises(TtsError, match="piper exited with 3"):
        speaker.speak("hi")
    assert not (tmp_path / "player.log").exists()


def test_player_failure_raises_tts_error(tmp_path, fake_script, monkeypatch):
    monkeypatch.setenv("PLAYER_EXIT", "1")
    speaker = _piper(tmp_path, fake_script, monkeypatch)

    with pytest.raises(TtsError, match="audio player exited with 1"):
        speaker.speak("hi")


def test_espeak_speaks_with_configured_voice(tmp_path, fake_script, monkeypatch):
    monkeypatch.setenv("ESPEAK_LOG", str(tmp_path / "espeak.log"))
    speaker = _espeak(fake_script, espeak_voice="en-gb")

    speaker.speak("hi there")

    assert (tmp_path / "espeak.log").read_text() == "-v en-gb -- hi there"


def test_espeak_passes_text_after_option_separator(tmp_path, fake_script, monkeypatch):
    monkeypatch.setenv("ESPEAK_LOG", str(tmp_path / "espeak.log"))
    speaker = _espeak(fake_script)

    speaker.speak("-5 degrees")

    assert (tmp_path / "espeak.log").read_text() == "-v en-us -- -5 degrees"


def test_espeak_missing_binary_raises_unavailable(tmp_path, fake_script):
    speaker = _espeak(fake_script, espeak_path=tmp_path / "nope")

    with pytest.raises(TtsUnavailable, match="espeak-ng binary not found"):
        speaker.speak("hi")


def test_espeak_failure_raises_tts_error(tmp_path, fake_script, monkeypatch):
    monkeypatch.setenv("ESPEAK_LOG", str(tmp_path / "espeak.log"))
    monkeypatch.setenv("ESPEAK_EXIT", "2")
    speaker = _espeak(fake_script)

    with pytest.raises(TtsError, match="espeak-ng exited with 2"):
        speaker.speak("hi")


def test_null_speaker_is_silent():
    speaker = NullSpeaker()

    speaker.speak("hi")
    speaker.close()


def test_factory_returns_speaker_for_each_backend():
    assert isinstance(build_speaker(TtsConfig(backend=BACKEND_PIPER)), PiperSpeaker)
    assert isinstance(build_speaker(TtsConfig(backend=BACKEND_ESPEAK)), EspeakSpeaker)
    assert isinstance(build_speaker(TtsConfig(backend=BACKEND_NONE)), NullSpeaker)
    assert isinstance(build_speaker(TtsConfig(backend=BACKEND_NONE)), Speaker)


def test_factory_rejects_unknown_backend():
    with pytest.raises(ValueError, match="unknown tts backend"):
        build_speaker(TtsConfig(backend="nope"))


def test_command_available_checks_paths_and_bare_names(tmp_path):
    script = tmp_path / "tool"
    script.write_bytes(b"")

    assert command_available(script)
    assert not command_available(tmp_path / "missing")
    assert not command_available(type(script)("nova-no-such-command-xyz"))
