"""Tests for :mod:`nova.wake`."""

from __future__ import annotations

from nova.wake import match_wake_phrase


def test_exact_phrase_alone_returns_empty_remainder():
    assert match_wake_phrase("hey nova", "hey nova") == ""


def test_case_and_punctuation_are_ignored():
    assert match_wake_phrase("Hey, Nova!", "hey nova") == ""


def test_remainder_is_returned_as_written():
    assert match_wake_phrase("Hey Nova, what's the time?", "hey nova") == "what's the time"


def test_misspelled_phrase_still_matches():
    assert match_wake_phrase("hey noba what time is it", "hey nova") == "what time is it"


def test_phrase_in_the_middle_keeps_words_after_it():
    assert match_wake_phrase("okay so hey nova play music", "hey nova") == "play music"


def test_unrelated_speech_does_not_match():
    assert match_wake_phrase("what time is it", "hey nova") is None


def test_short_text_does_not_match():
    assert match_wake_phrase("hey", "hey nova") is None
    assert match_wake_phrase("", "hey nova") is None


def test_threshold_can_reject_near_matches():
    assert match_wake_phrase("hey noba", "hey nova", threshold=0.8) == ""
    assert match_wake_phrase("hey noba", "hey nova", threshold=0.99) is None


def test_empty_phrase_never_matches():
    assert match_wake_phrase("hey nova", "   ") is None
