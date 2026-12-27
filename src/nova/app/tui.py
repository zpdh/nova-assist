"""Terminal UI: render assistant events as plain lines."""

from __future__ import annotations

import sys
from typing import TextIO

from nova.app.assistant import State


class ConsoleListener:
    """Prints assistant events to a text stream (stdout by default)."""

    def __init__(self, wake_phrase: str, stream: TextIO | None = None) -> None:
        self._wake_phrase = wake_phrase
        self._stream = stream if stream is not None else sys.stdout

    def on_state(self, state: State) -> None:
        if state is State.LISTENING:
            self._print(f'Listening for "{self._wake_phrase}"...')
        elif state is State.CAPTURING:
            self._print("Listening...")
        elif state is State.THINKING:
            self._print("Thinking...")

    def on_heard(self, text: str) -> None:
        self._print(f"You: {text}")

    def on_answer(self, text: str) -> None:
        self._print(f"Nova: {text}")

    def on_error(self, message: str) -> None:
        self._print(f"Error: {message}")

    def _print(self, line: str) -> None:
        print(line, file=self._stream, flush=True)


__all__ = ["ConsoleListener"]
