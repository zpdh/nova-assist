"""Errors raised by the audio capture layer."""

from __future__ import annotations


class AudioError(Exception):
    """Base class for audio capture failures."""


class AudioUnavailable(AudioError):
    """The configured capture backend cannot be used.

    Raised when the capture binary is missing or cannot be started.
    """
