"""A speaker that stays silent (``--silent``, tests, headless machines)."""

from __future__ import annotations


class NullSpeaker:
    """Drops every utterance."""

    def speak(self, text: str) -> None:
        """Do nothing."""

    def close(self) -> None:
        """Do nothing."""


__all__ = ["NullSpeaker"]
