"""Tests for :mod:`nova.audio.vad`."""

from __future__ import annotations

import pytest

from nova.audio.vad import Endpointer, frame_rms

_SAMPLE_RATE = 16000
_FRAME_MS = 20
_FRAME_SAMPLES = _SAMPLE_RATE * _FRAME_MS // 1000  # 320
_LOUD = b"\xff\x7f" * _FRAME_SAMPLES
_SILENT = b"\x00\x00" * _FRAME_SAMPLES


def _endpointer(**overrides) -> Endpointer:
    kwargs = {"threshold": 0.02, "silence_seconds": 0.2, "max_seconds": 5.0}
    kwargs.update(overrides)
    return Endpointer(_SAMPLE_RATE, frame_ms=_FRAME_MS, **kwargs)


def test_frame_rms_measures_level():
    assert frame_rms(_SILENT) == 0.0
    assert frame_rms(_LOUD) == pytest.approx(1.0, abs=1e-4)
    assert frame_rms(b"") == 0.0


def test_frame_bytes_matches_sample_rate():
    assert _endpointer().frame_bytes == _FRAME_SAMPLES * 2


def test_silence_only_never_starts_speech():
    endpointer = _endpointer(max_seconds=0.2)

    results = [endpointer.feed(_SILENT) for _ in range(10)]

    assert not endpointer.speech_started
    assert endpointer.timed_out
    assert results == [False] * 9 + [True]


def test_speech_then_silence_completes_utterance():
    endpointer = _endpointer(silence_seconds=0.2)  # 10 silent frames

    assert not endpointer.feed(_LOUD)
    assert not endpointer.feed(_LOUD)
    assert endpointer.speech_started
    for _ in range(9):
        assert not endpointer.feed(_SILENT)
    assert endpointer.feed(_SILENT)
    assert not endpointer.timed_out


def test_single_loud_frame_does_not_start_speech():
    endpointer = _endpointer()

    endpointer.feed(_LOUD)
    endpointer.feed(_SILENT)

    assert not endpointer.speech_started


def test_voice_resets_trailing_silence():
    endpointer = _endpointer(silence_seconds=0.2)  # 10 silent frames

    endpointer.feed(_LOUD)
    endpointer.feed(_LOUD)
    for _ in range(5):
        assert not endpointer.feed(_SILENT)
    endpointer.feed(_LOUD)
    for _ in range(9):
        assert not endpointer.feed(_SILENT)
    assert endpointer.feed(_SILENT)


def test_max_duration_caps_utterance():
    endpointer = _endpointer(max_seconds=0.2)  # 10 frames

    results = [endpointer.feed(_LOUD) for _ in range(10)]

    assert endpointer.speech_started
    assert endpointer.timed_out
    assert results == [False] * 9 + [True]
