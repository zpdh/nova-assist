"""Errors raised by the text-to-speech layer."""

from __future__ import annotations


class TtsError(Exception):
    """Base class for text-to-speech failures."""


class TtsUnavailable(TtsError):
    """The configured speech backend cannot be used.

    Raised when the binary or voice model is missing, or a process cannot start.
    """
