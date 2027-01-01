"""Wire an :class:`Assistant` from configuration."""

from __future__ import annotations

from nova.app.assistant import Assistant, EventListener
from nova.audio import NullRecorder, build_recorder
from nova.brain import build_brain
from nova.config import Config
from nova.store import build_store, open_session
from nova.stt import build_transcriber
from nova.tts import build_speaker


def build_assistant(
    config: Config,
    listener: EventListener,
    session_id: str | None = None,
    *,
    microphone: bool = True,
) -> Assistant:
    """Construct the full assistant stack from ``config``.

    The returned assistant owns the recorder, transcriber, speaker, brain and
    store; :meth:`Assistant.close` releases them all. ``session_id`` resumes a
    stored session, or starts a new one when ``None``. ``microphone=False``
    skips the capture backend entirely (text-only runs), so no audio tool is
    resolved or started.
    """
    transcriber = build_transcriber(config.stt)
    recorder = build_recorder(config.audio) if microphone else NullRecorder()
    speaker = build_speaker(config.tts)
    brain = build_brain(config.llm)
    store = build_store(config.store)
    session = open_session(store, brain, config.brain.system_prompt, session_id)
    return Assistant(
        recorder=recorder,
        transcriber=transcriber,
        speaker=speaker,
        session=session,
        wake_phrase=config.wake.phrase,
        wake_threshold=config.wake.threshold,
        wake_window_seconds=config.audio.wake_window_seconds,
        max_utterance_seconds=config.audio.max_utterance_seconds,
        listener=listener,
        closers=[brain.close, store.close],
    )


__all__ = ["build_assistant"]
