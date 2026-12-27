"""Tests for :mod:`nova.audio.wav`."""

from __future__ import annotations

import wave

import pytest

from nova.audio.wav import concat_wavs, write_wav


def _params(path):
    with wave.open(str(path), "rb") as wav_file:
        return wav_file.getnchannels(), wav_file.getsampwidth(), wav_file.getframerate()


def _frames(path):
    with wave.open(str(path), "rb") as wav_file:
        return wav_file.readframes(wav_file.getnframes())


def test_write_wav_round_trips_pcm(tmp_path):
    pcm = b"\x01\x02\x03\x04" * 10
    path = write_wav(tmp_path / "a.wav", pcm, sample_rate=16000)

    assert _params(path) == (1, 2, 16000)
    assert _frames(path) == pcm


def test_concat_wavs_joins_frames(tmp_path):
    first = write_wav(tmp_path / "a.wav", b"\x01\x00" * 5, sample_rate=16000)
    second = write_wav(tmp_path / "b.wav", b"\x02\x00" * 3, sample_rate=16000)

    joined = concat_wavs([first, second], tmp_path / "joined.wav")

    assert _params(joined) == (1, 2, 16000)
    assert _frames(joined) == b"\x01\x00" * 5 + b"\x02\x00" * 3


def test_concat_wavs_single_file(tmp_path):
    only = write_wav(tmp_path / "a.wav", b"\x01\x00" * 4, sample_rate=16000)

    joined = concat_wavs([only], tmp_path / "joined.wav")

    assert _frames(joined) == b"\x01\x00" * 4


def test_concat_wavs_rejects_mismatched_format(tmp_path):
    first = write_wav(tmp_path / "a.wav", b"\x01\x00" * 5, sample_rate=16000)
    second = write_wav(tmp_path / "b.wav", b"\x02\x00" * 5, sample_rate=8000)

    with pytest.raises(ValueError, match="does not match"):
        concat_wavs([first, second], tmp_path / "joined.wav")


def test_concat_wavs_rejects_empty_list(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        concat_wavs([], tmp_path / "joined.wav")
