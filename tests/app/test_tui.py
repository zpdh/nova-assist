"""Tests for :class:`nova.app.tui.ConsoleListener`."""

from __future__ import annotations

import io

from nova.app import ConsoleListener, EventListener, State


def test_console_listener_renders_events():
    stream = io.StringIO()
    listener = ConsoleListener("hey nova", stream=stream)

    assert isinstance(listener, EventListener)
    listener.on_state(State.LISTENING)
    listener.on_state(State.CAPTURING)
    listener.on_heard("what time is it")
    listener.on_state(State.THINKING)
    listener.on_answer("noon")
    listener.on_state(State.SPEAKING)
    listener.on_error("boom")

    assert stream.getvalue().splitlines() == [
        'Listening for "hey nova"...',
        "Listening...",
        "You: what time is it",
        "Thinking...",
        "Nova: noon",
        "Error: boom",
    ]
