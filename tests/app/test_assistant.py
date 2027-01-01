"""Tests for :class:`nova.app.assistant.Assistant`."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from nova.app import Assistant, EventListener, State
from nova.app import assistant as assistant_mod
from nova.audio import AudioConfig, AudioUnavailable, CommandRecorder
from nova.audio.errors import AudioError
from nova.audio.wav import write_wav
from nova.brain import BrainError
from nova.brain.types import ChatResult, Message
from nova.store.repository import SqliteRepository
from nova.store.session import open_session
from nova.stt import SttUnavailable
from nova.stt.types import Transcript
from nova.tts import TtsError

_SAMPLE_RATE = 16000


class FakeRecorder:
    def __init__(self, clips=(), utterances=(), errors=()):
        self._clips = list(clips)
        self._utterances = list(utterances)
        self._errors = list(errors)
        self.record_calls: list[float] = []
        self.utterance_calls: list[float] = []
        self.discarded: list[Path] = []
        self.flush_calls = 0
        self.closed = False

    def record(self, seconds: float) -> Path:
        self.record_calls.append(seconds)
        if self._errors:
            raise self._errors.pop(0)
        return self._clips.pop(0)

    def record_utterance(self, max_seconds: float) -> Path | None:
        self.utterance_calls.append(max_seconds)
        return self._utterances.pop(0)

    def discard(self, path: Path) -> None:
        self.discarded.append(path)

    def flush(self) -> None:
        self.flush_calls += 1

    def close(self) -> None:
        self.closed = True


class FakeTranscriber:
    def __init__(self, transcripts=(), errors=()):
        self._transcripts = list(transcripts)
        self._errors = list(errors)
        self.paths: list[Path] = []
        self.closed = False

    def transcribe(self, wav_path: Path) -> Transcript:
        self.paths.append(wav_path)
        if self._errors:
            raise self._errors.pop(0)
        item = self._transcripts.pop(0)
        return item if isinstance(item, Transcript) else Transcript(text=item)

    def close(self) -> None:
        self.closed = True


class FakeSpeaker:
    def __init__(self, error: Exception | None = None):
        self.spoken: list[str] = []
        self.error = error
        self.closed = False

    def speak(self, text: str) -> None:
        if self.error is not None:
            raise self.error
        self.spoken.append(text)

    def close(self) -> None:
        self.closed = True


class FakeBrain:
    def __init__(self, reply: str = "42", errors=()):
        self.reply = reply
        self._errors = list(errors)
        self.seen: list[list[Message]] = []

    def chat(self, messages: list[Message]) -> ChatResult:
        self.seen.append(messages)
        if self._errors:
            raise self._errors.pop(0)
        return ChatResult(text=self.reply, turns=(Message(role="assistant", content=self.reply),))


class RecordingListener:
    def __init__(self):
        self.events: list[tuple[str, object]] = []

    def on_state(self, state: State) -> None:
        self.events.append(("state", state))

    def on_heard(self, text: str) -> None:
        self.events.append(("heard", text))

    def on_answer(self, text: str) -> None:
        self.events.append(("answer", text))

    def on_error(self, message: str) -> None:
        self.events.append(("error", message))


class StoppingListener(RecordingListener):
    """Stops the assistant after the first answer."""

    def __init__(self):
        super().__init__()
        self.assistant: Assistant | None = None

    def on_answer(self, text: str) -> None:
        super().on_answer(text)
        if self.assistant is not None:
            self.assistant.request_stop()


@pytest.fixture
def clip_factory(tmp_path):
    def make(name: str, sample: int = 1, seconds: float = 1.0) -> Path:
        pcm = sample.to_bytes(2, "little", signed=True) * int(_SAMPLE_RATE * seconds)
        return write_wav(tmp_path / name, pcm, sample_rate=_SAMPLE_RATE)

    return make


def _frames(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav_file:
        return wav_file.readframes(wav_file.getnframes())


def _assistant(recorder, transcriber, *, speaker=None, brain=None, listener=None, closers=(), **kw):
    repo = SqliteRepository(":memory:")
    session = open_session(repo, brain or FakeBrain(), "SYS", "s1")
    settings = {
        "recorder": recorder,
        "transcriber": transcriber,
        "speaker": speaker or FakeSpeaker(),
        "session": session,
        "wake_phrase": "hey nova",
        "wake_threshold": 0.8,
        "wake_window_seconds": 2.0,
        "max_utterance_seconds": 15.0,
        "listener": listener or RecordingListener(),
        "closers": [repo.close, *closers],
    }
    settings.update(kw)
    return Assistant(**settings)


def test_listener_protocol_is_structural():
    assert isinstance(RecordingListener(), EventListener)


def test_listening_starts_from_live_audio(clip_factory):
    recorder = FakeRecorder(clips=[clip_factory("c1.wav")])
    transcriber = FakeTranscriber(["hey nova stop"])
    assistant = _assistant(recorder, transcriber)

    assistant.step()

    assert recorder.flush_calls == 1  # stale audio from before is dropped


def test_wake_phrase_with_command_in_same_window_answers_directly(clip_factory):
    listener = RecordingListener()
    brain = FakeBrain("noon")
    speaker = FakeSpeaker()
    recorder = FakeRecorder(clips=[clip_factory("c1.wav")])
    transcriber = FakeTranscriber(["hey nova what time is it"])
    assistant = _assistant(recorder, transcriber, speaker=speaker, brain=brain, listener=listener)

    assistant.step()

    assert brain.seen[0][-1].content == "what time is it"
    assert speaker.spoken == ["noon"]
    assert recorder.record_calls == [1.0]  # half the 2 s window
    assert recorder.utterance_calls == []
    assert listener.events == [
        ("state", State.LISTENING),
        ("heard", "what time is it"),
        ("state", State.THINKING),
        ("answer", "noon"),
        ("state", State.SPEAKING),
    ]
    assistant.close()


def test_wake_phrase_alone_captures_command(clip_factory):
    listener = RecordingListener()
    brain = FakeBrain("knock knock")
    speaker = FakeSpeaker()
    utterance = clip_factory("utterance.wav")
    recorder = FakeRecorder(clips=[clip_factory("c1.wav")], utterances=[utterance])
    transcriber = FakeTranscriber(["hey nova", "tell me a joke"])
    assistant = _assistant(recorder, transcriber, speaker=speaker, brain=brain, listener=listener)

    assistant.step()

    assert recorder.utterance_calls == [15.0]
    assert transcriber.paths[-1] == utterance
    assert utterance in recorder.discarded
    assert brain.seen[0][-1].content == "tell me a joke"
    assert speaker.spoken == ["knock knock"]
    assert listener.events == [
        ("state", State.LISTENING),
        ("state", State.CAPTURING),
        ("heard", "tell me a joke"),
        ("state", State.THINKING),
        ("answer", "knock knock"),
        ("state", State.SPEAKING),
    ]
    assistant.close()


def test_silence_after_wake_phrase_returns_to_listening(clip_factory):
    listener = RecordingListener()
    brain = FakeBrain()
    speaker = FakeSpeaker()
    recorder = FakeRecorder(clips=[clip_factory("c1.wav")], utterances=[None])
    assistant = _assistant(
        recorder,
        FakeTranscriber(["hey nova"]),
        speaker=speaker,
        brain=brain,
        listener=listener,
    )

    assistant.step()

    assert brain.seen == []
    assert speaker.spoken == []
    assert listener.events == [("state", State.LISTENING), ("state", State.CAPTURING)]
    assistant.close()


def test_empty_command_transcript_returns_to_listening(clip_factory):
    brain = FakeBrain()
    speaker = FakeSpeaker()
    recorder = FakeRecorder(
        clips=[clip_factory("c1.wav")],
        utterances=[clip_factory("u.wav")],
    )
    assistant = _assistant(
        recorder,
        FakeTranscriber(["hey nova", "   "]),
        speaker=speaker,
        brain=brain,
    )

    assistant.step()

    assert brain.seen == []
    assert speaker.spoken == []
    assistant.close()


def test_ignores_windows_without_wake_phrase(clip_factory):
    listener = RecordingListener()
    clips = [clip_factory(f"c{i}.wav", sample=i) for i in (1, 2, 3)]
    recorder = FakeRecorder(clips=clips)
    transcriber = FakeTranscriber(
        ["random chatter", "still nothing", "hey nova turn on the lights"]
    )
    assistant = _assistant(recorder, transcriber, listener=listener)

    assistant.step()

    assert recorder.record_calls == [1.0, 1.0, 1.0]
    assert len(transcriber.paths) == 3
    assert listener.events[1] == ("heard", "turn on the lights")
    assistant.close()


def test_rolling_window_concatenates_last_two_clips(clip_factory):
    clips = [clip_factory(f"c{i}.wav", sample=i, seconds=1.0) for i in (1, 2, 3)]
    recorder = FakeRecorder(clips=clips)
    transcriber = FakeTranscriber(["unrelated", "unrelated", "hey nova stop"])
    assistant = _assistant(recorder, transcriber)

    assistant.step()

    assert transcriber.paths[0] == clips[0]  # first window is the first clip alone
    window = transcriber.paths[2]
    assert window.exists()
    assert _frames(window) == _frames(clips[1]) + _frames(clips[2])
    # Every clip is handed back once it leaves the window.
    assert recorder.discarded == clips
    assistant.close()
    assert not window.exists()  # work dir removed on close


_SEQUENCE_CAPTURE_SCRIPT = """
import sys, time

out = sys.stdout.buffer
samples = int(sys.argv[1])
for value in (1, 2):
    out.write(value.to_bytes(2, "little") * samples)
    out.flush()
while True:
    out.write((3).to_bytes(2, "little") * 1600)
    out.flush()
    time.sleep(0.1)
"""


def test_rolling_window_uses_distinct_recorded_clips(tmp_path, fake_script):
    # Regression: the real recorder must hand out a new file per clip, or the
    # window would concatenate the newest clip with itself.
    capture = fake_script("sequence-capture", _SEQUENCE_CAPTURE_SCRIPT)
    recorder = CommandRecorder(
        AudioConfig(),
        argv=[str(capture), str(_SAMPLE_RATE)],
    )
    transcriber = FakeTranscriber(["unrelated", "hey nova stop"])
    assistant = _assistant(recorder, transcriber, wake_window_seconds=2.0)

    assistant.step()

    window = transcriber.paths[1]
    assert transcriber.paths[0] != window
    with wave.open(str(window), "rb") as wav_file:
        assert wav_file.getnframes() == 2 * _SAMPLE_RATE
        frames = wav_file.readframes(wav_file.getnframes())
    assert frames == b"\x01\x00" * _SAMPLE_RATE + b"\x02\x00" * _SAMPLE_RATE
    assistant.close()


def test_misspelled_wake_phrase_still_answers(clip_factory):
    listener = RecordingListener()
    recorder = FakeRecorder(clips=[clip_factory("c1.wav")])
    assistant = _assistant(recorder, FakeTranscriber(["hey noba, what's up"]), listener=listener)

    assistant.step()

    assert ("heard", "what's up") in listener.events
    assistant.close()


def test_speech_failure_reports_error_and_keeps_answer(clip_factory):
    listener = RecordingListener()
    speaker = FakeSpeaker(error=TtsError("audio player exited with 1"))
    recorder = FakeRecorder(clips=[clip_factory("c1.wav")])
    assistant = _assistant(
        recorder,
        FakeTranscriber(["hey nova what time is it"]),
        speaker=speaker,
        brain=FakeBrain("noon"),
        listener=listener,
    )

    assistant.step()

    assert ("answer", "noon") in listener.events
    assert ("error", "speech failed: audio player exited with 1") in listener.events
    assistant.close()


def test_typed_ask_uses_session_and_speaks():
    speaker = FakeSpeaker()
    brain = FakeBrain("hello")
    recorder = FakeRecorder()
    assistant = _assistant(recorder, FakeTranscriber(), speaker=speaker, brain=brain)

    assert assistant.ask("hi") == "hello"
    assert speaker.spoken == ["hello"]
    assert recorder.record_calls == []
    assistant.close()


def test_session_keeps_history_across_steps(clip_factory):
    brain = FakeBrain("ok")
    transcriber = FakeTranscriber(["hey nova my name is Antunes", "hey nova what is my name"])
    recorder = FakeRecorder(clips=[clip_factory("c1.wav"), clip_factory("c2.wav")])
    assistant = _assistant(recorder, transcriber, brain=brain)

    assistant.step()
    assistant.step()

    assert [m.role for m in brain.seen[1]] == ["system", "user", "assistant", "user"]
    assert brain.seen[1][1].content == "my name is Antunes"
    assistant.close()


def test_half_window_hop_follows_config(clip_factory):
    recorder = FakeRecorder(clips=[clip_factory("c1.wav")])
    assistant = _assistant(
        recorder,
        FakeTranscriber(["hey nova hi"]),
        wake_window_seconds=1.0,
    )

    assistant.step()

    assert recorder.record_calls == [0.5]
    assistant.close()


def test_run_reports_transient_errors_and_continues(clip_factory, monkeypatch):
    monkeypatch.setattr(assistant_mod, "_ERROR_BACKOFF_S", 0.0)
    listener = StoppingListener()
    brain = FakeBrain("ok", errors=[BrainError("gateway down")])
    transcriber = FakeTranscriber(["hey nova hi", "hey nova again"])
    recorder = FakeRecorder(clips=[clip_factory("c1.wav"), clip_factory("c2.wav")])
    assistant = _assistant(recorder, transcriber, brain=brain, listener=listener)
    listener.assistant = assistant

    assistant.run()

    assert ("error", "gateway down") in listener.events
    assert ("answer", "ok") in listener.events
    assert ("heard", "again") in listener.events
    assistant.close()


def test_run_reports_transient_audio_error_and_continues(clip_factory, monkeypatch):
    monkeypatch.setattr(assistant_mod, "_ERROR_BACKOFF_S", 0.0)
    listener = StoppingListener()
    recorder = FakeRecorder(
        clips=[clip_factory("c1.wav")],
        errors=[AudioError("audio capture ended early")],
    )
    assistant = _assistant(
        recorder,
        FakeTranscriber(["hey nova hi"]),
        brain=FakeBrain("ok"),
        listener=listener,
    )
    listener.assistant = assistant

    assistant.run()

    assert ("error", "audio capture ended early") in listener.events
    assert ("answer", "ok") in listener.events
    assistant.close()


def test_run_propagates_audio_unavailable():
    recorder = FakeRecorder(errors=[AudioUnavailable("no microphone")])
    assistant = _assistant(recorder, FakeTranscriber())

    with pytest.raises(AudioUnavailable, match="no microphone"):
        assistant.run()


def test_run_propagates_stt_unavailable(clip_factory):
    transcriber = FakeTranscriber(errors=[SttUnavailable("whisper-server binary not found")])
    recorder = FakeRecorder(clips=[clip_factory("c1.wav")])
    assistant = _assistant(recorder, transcriber)

    with pytest.raises(SttUnavailable, match="whisper-server"):
        assistant.run()


def test_close_releases_everything():
    recorder = FakeRecorder()
    transcriber = FakeTranscriber()
    speaker = FakeSpeaker()
    closed = []
    assistant = _assistant(
        recorder,
        transcriber,
        speaker=speaker,
        closers=[lambda: closed.append("brain")],
    )

    assistant.close()

    assert recorder.closed
    assert transcriber.closed
    assert speaker.closed
    assert closed == ["brain"]


def test_close_keeps_releasing_when_a_closer_fails():
    recorder = FakeRecorder()
    transcriber = FakeTranscriber()
    speaker = FakeSpeaker()
    closed = []

    def broken_closer():
        raise RuntimeError("boom")

    assistant = _assistant(
        recorder,
        transcriber,
        speaker=speaker,
        closers=[broken_closer, lambda: closed.append("store")],
    )

    assistant.close()

    assert recorder.closed
    assert transcriber.closed
    assert speaker.closed
    assert closed == ["store"]
