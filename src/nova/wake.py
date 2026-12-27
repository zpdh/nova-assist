"""Wake phrase matching.

The wake phrase is matched against transcribed text rather than raw audio, so
it works with any speech-to-text backend. Matching is fuzzy because speech
recognition may misspell the phrase ("hey noba"), add punctuation
("Hey, Nova!"), or return a whole sentence with the phrase embedded in it
("hey nova, what time is it?").
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

# Similarity a word window must reach to count as the wake phrase. 0.8 accepts
# small misspellings while still rejecting unrelated speech.
DEFAULT_THRESHOLD = 0.8

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def match_wake_phrase(
    text: str,
    phrase: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> str | None:
    """Return the words spoken after ``phrase``, or ``None`` if it was not heard.

    An empty string means the phrase was heard with nothing after it. Case and
    punctuation are ignored. A sliding window of ``len(phrase)`` words is scored
    against the phrase with :class:`difflib.SequenceMatcher`; the best window
    scoring at least ``threshold`` wins, and the words after it are returned as
    written (so "what's" keeps its apostrophe).
    """
    phrase_words = [word.casefold() for word in _words(phrase)]
    words = _words(text)
    if not phrase_words or len(words) < len(phrase_words):
        return None

    size = len(phrase_words)
    target = " ".join(phrase_words)
    best_index = -1
    best_score = 0.0
    for start in range(len(words) - size + 1):
        window = " ".join(word.casefold() for word in words[start : start + size])
        score = SequenceMatcher(None, window, target).ratio()
        if score > best_score:
            best_score = score
            best_index = start
    if best_score < threshold:
        return None
    return " ".join(words[best_index + size :])


def _words(text: str) -> list[str]:
    """Split ``text`` into words, keeping internal apostrophes."""
    return _WORD_RE.findall(text)


__all__ = ["match_wake_phrase", "DEFAULT_THRESHOLD"]
