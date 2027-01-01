"""The assistant loop: wake phrase, command capture, answer, spoken reply.

:class:`Assistant` composes the layers built by the earlier increments:

- :mod:`nova.audio` records clips from the microphone,
- :mod:`nova.stt` transcribes them,
- :mod:`nova.wake` spots the wake phrase in the transcription,
- :mod:`nova.store` runs the conversation with the brain,
- :mod:`nova.tts` speaks the answer.

The loop is a plain request/response cycle with no framework, and reports
progress through an :class:`EventListener` so a UI can render it.
"""

from __future__ import annotations

import logging
import math
import shutil
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

from nova.audio import AudioError, AudioUnavailable, Recorder
from nova.audio.wav import concat_wavs
from nova.brain import BrainError
from nova.store import Session
from nova.stt import SttError, SttUnavailable, Transcriber
from nova.tts import Speaker, TtsError
from nova.wake import match_wake_phrase

log = logging.getLogger(__name__)

# Pause after a transient failure so a persistently broken backend does not
# spin the loop (interruptible by request_stop).
_ERROR_BACKOFF_S = 1.0


class State(StrEnum):
    """What the assistant is doing, reported to the listener."""

    LISTENING = "listening"  # waiting for the wake phrase
    CAPTURING = "capturing"  # recording the command after the wake phrase
    THINKING = "thinking"  # waiting for the model's answer
    SPEAKING = "speaking"  # speaking the answer aloud


@runtime_checkable
class EventListener(Protocol):
    """Receives the assistant's progress so a UI can render it."""

    def on_state(self, state: State) -> None:
        """The assistant entered a new state."""
        ...

    def on_heard(self, text: str) -> None:
        """A command was recognized from speech or typing."""
        ...

    def on_answer(self, text: str) -> None:
        """The model produced an answer."""
        ...

    def on_error(self, message: str) -> None:
        """A non-fatal failure happened; the assistant keeps listening."""
        ...


class Assistant:
    """The assistant loop: wake phrase -> command -> answer -> spoken reply."""

    def __init__(
        self,
        *,
        recorder: Recorder,
        transcriber: Transcriber,
        speaker: Speaker,
        session: Session,
        wake_phrase: str,
        wake_threshold: float,
        wake_window_seconds: float,
        max_utterance_seconds: float,
        listener: EventListener,
        closers: Sequence[Callable[[], None]] = (),
    ) -> None:
        self._recorder = recorder
        self._transcriber = transcriber
        self._speaker = speaker
        self._session = session
        self._wake_phrase = wake_phrase
        self._wake_threshold = wake_threshold
        self._max_utterance_seconds = max_utterance_seconds
        self._listener = listener
        self._closers = tuple(closers)
        self._stop = threading.Event()
        # Rolling wake window: clips half as long as the window are transcribed
        # together with the previous one, so the phrase is never cut in half by
        # a clip boundary.
        self._hop_seconds = wake_window_seconds / 2
        self._window_clips = max(2, math.ceil(wake_window_seconds / self._hop_seconds))
        self._work_dir: Path | None = None

    @property
    def session_id(self) -> str:
        """The stored session this assistant is talking in."""
        return self._session.id

    def run(self) -> None:
        """Listen and answer until :meth:`request_stop` or Ctrl-C.

        Transient failures (speech-to-text, brain, audio, speech) are reported
        to the listener and the loop keeps listening. Unavailable hardware or
        binaries (``AudioUnavailable``, ``SttUnavailable``) are fatal and
        propagate to the caller.
        """
        while not self._stop.is_set():
            try:
                self.step()
            except AudioUnavailable, SttUnavailable:
                raise
            except (AudioError, SttError, BrainError) as exc:
                log.warning("assistant step failed: %s", exc)
                self._listener.on_error(str(exc))
                self._stop.wait(_ERROR_BACKOFF_S)

    def request_stop(self) -> None:
        """Ask :meth:`run` to return after the current step."""
        self._stop.set()

    def step(self) -> None:
        """Listen for the wake phrase, then answer one command."""
        text = self._listen_for_wake()
        if not text:
            self._listener.on_state(State.CAPTURING)
            text = self._capture_command()
            if text is None:
                return
        self.ask(text)

    def ask(self, text: str) -> str:
        """Answer one command (spoken or typed) and speak the answer."""
        self._listener.on_heard(text)
        self._listener.on_state(State.THINKING)
        answer = self._session.ask(text)
        self._listener.on_answer(answer)
        self._listener.on_state(State.SPEAKING)
        try:
            self._speaker.speak(answer)
        except TtsError as exc:
            log.warning("speech failed: %s", exc)
            self._listener.on_error(f"speech failed: {exc}")
        return answer

    def close(self) -> None:
        """Release the recorder, transcriber, speaker and owned resources.

        Best effort: a failing closer is logged and the remaining resources are
        still released.
        """
        closers = (
            self._recorder.close,
            self._transcriber.close,
            self._speaker.close,
            *self._closers,
        )
        for closer in closers:
            try:
                closer()
            except Exception as exc:  # noqa: BLE001 (keep releasing the rest)
                log.warning("cleanup failed: %s", exc)
        if self._work_dir is not None:
            shutil.rmtree(self._work_dir, ignore_errors=True)
            self._work_dir = None

    # -- internals --------------------------------------------------------

    def _listen_for_wake(self) -> str:
        """Record rolling windows until the wake phrase is heard.

        Returns the words spoken after the phrase (empty if nothing followed).
        """
        # Audio captured while thinking or speaking is stale; start from live.
        self._recorder.flush()
        self._listener.on_state(State.LISTENING)
        clips: deque[Path] = deque(maxlen=self._window_clips)
        try:
            while True:
                clip = self._recorder.record(self._hop_seconds)
                if len(clips) == self._window_clips:
                    self._recorder.discard(clips[0])
                clips.append(clip)
                window = self._combined_window(list(clips))
                transcript = self._transcriber.transcribe(window)
                if transcript.is_empty:
                    continue
                remainder = match_wake_phrase(
                    transcript.text, self._wake_phrase, self._wake_threshold
                )
                if remainder is not None:
                    return remainder.strip()
        finally:
            for clip in clips:
                self._recorder.discard(clip)

    def _capture_command(self) -> str | None:
        """Record and transcribe the command after the wake phrase."""
        wav_path = self._recorder.record_utterance(self._max_utterance_seconds)
        if wav_path is None:
            log.info("no speech detected after the wake phrase")
            return None
        try:
            text = self._transcriber.transcribe(wav_path).text.strip()
        finally:
            self._recorder.discard(wav_path)
        return text or None

    def _combined_window(self, clips: list[Path]) -> Path:
        """Return one WAV covering the rolling window ending at the newest clip."""
        if len(clips) == 1:
            return clips[0]
        if self._work_dir is None:
            self._work_dir = Path(tempfile.mkdtemp(prefix="nova-app-"))
        return concat_wavs(clips, self._work_dir / "window.wav")


__all__ = ["Assistant", "EventListener", "State"]
