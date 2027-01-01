"""Tests for :class:`nova.audio.recorder.CommandRecorder`.

A fake capture script writes raw 16-bit PCM to stdout, standing in for
``parecord``/``arecord``/``pw-record`` so no microphone is needed.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
import wave

import pytest

from nova.audio import recorder as recorder_mod
from nova.audio.config import AudioConfig
from nova.audio.errors import AudioError, AudioUnavailable
from nova.audio.recorder import (
    CommandRecorder,
    NullRecorder,
    Recorder,
    _build_command,
    build_recorder,
    parse_dshow_audio_device,
)

_SAMPLE_RATE = 16000
_FRAME_BYTES = _SAMPLE_RATE * 20 // 1000 * 2  # 20 ms frame = 640 bytes
_LOUD_FRAME = b"\xff\x7f" * (_FRAME_BYTES // 2)

# Writes argv[1] bytes of loud (full-scale) PCM followed by argv[2] bytes of
# silence, then exits. The recorder terminates it once it has read enough.
_CAPTURE_SCRIPT = """
import sys

loud = int(sys.argv[1])
quiet = int(sys.argv[2])
out = sys.stdout.buffer
if loud:
    out.write(b"\\xff\\x7f" * (loud // 2))
if quiet:
    out.write(b"\\x00\\x00" * (quiet // 2))
out.flush()
"""


# Fills stderr past a pipe buffer before writing 0.05 s of loud PCM: capture
# must not deadlock on an unread stderr pipe.
_NOISY_STDERR_CAPTURE = """
import sys

sys.stderr.write("x" * 200000)
sys.stderr.flush()
sys.stdout.buffer.write(b"\\xff\\x7f" * 800)
sys.stdout.buffer.flush()
"""


def _recorder(fake_script, loud: int, quiet: int, **config_overrides) -> CommandRecorder:
    config = AudioConfig(silence_seconds=0.2, **config_overrides)
    capture = fake_script("fake-capture", _CAPTURE_SCRIPT)
    return CommandRecorder(config, argv=[str(capture), str(loud), str(quiet)])


def _read_wav(path) -> tuple[tuple[int, int, int], bytes]:
    with wave.open(str(path), "rb") as wav_file:
        params = (wav_file.getnchannels(), wav_file.getsampwidth(), wav_file.getframerate())
        return params, wav_file.readframes(wav_file.getnframes())


def test_record_returns_wav_of_requested_length(fake_script):
    recorder = _recorder(fake_script, loud=_SAMPLE_RATE * 2 * 2, quiet=0)

    path = recorder.record(0.1)

    params, frames = _read_wav(path)
    assert params == (1, 2, _SAMPLE_RATE)
    assert frames == _LOUD_FRAME * 5  # 0.1 s at 16 kHz = 5 frames of 20 ms
    recorder.close()


def test_record_utterance_stops_after_trailing_silence(fake_script):
    # 5 loud frames (0.1 s) then 3 s of silence; 0.2 s of silence (10 frames)
    # should end the utterance.
    recorder = _recorder(fake_script, loud=_FRAME_BYTES * 5, quiet=_SAMPLE_RATE * 2 * 3)

    path = recorder.record_utterance(max_seconds=5.0)

    assert path is not None
    _, frames = _read_wav(path)
    assert len(frames) == _FRAME_BYTES * 15
    recorder.close()


def test_record_utterance_returns_none_when_nobody_speaks(fake_script):
    recorder = _recorder(fake_script, loud=0, quiet=_SAMPLE_RATE * 2 * 2)

    assert recorder.record_utterance(max_seconds=0.5) is None
    recorder.close()


def test_record_utterance_caps_at_max_seconds(fake_script):
    recorder = _recorder(fake_script, loud=_SAMPLE_RATE * 2 * 10, quiet=0)

    path = recorder.record_utterance(max_seconds=0.3)

    assert path is not None
    _, frames = _read_wav(path)
    assert len(frames) == _FRAME_BYTES * 15  # 0.3 s at 20 ms per frame
    recorder.close()


def test_capture_ending_early_raises_audio_error(fake_script):
    recorder = _recorder(fake_script, loud=100, quiet=0)

    with pytest.raises(AudioError, match="ended early"):
        recorder.record(0.5)


def test_missing_binary_raises_audio_unavailable(tmp_path):
    recorder = CommandRecorder(AudioConfig(), argv=[str(tmp_path / "no-such-capture-tool")])

    with pytest.raises(AudioUnavailable, match="failed to start audio capture"):
        recorder.record(0.1)


def test_close_removes_work_dir(fake_script):
    recorder = _recorder(fake_script, loud=_SAMPLE_RATE * 2, quiet=0)
    path = recorder.record(0.1)
    assert path.is_file()

    recorder.close()

    assert not path.parent.exists()
    recorder.close()  # idempotent


def test_each_record_returns_a_new_file(fake_script):
    recorder = _recorder(fake_script, loud=_SAMPLE_RATE * 2, quiet=0)

    first = recorder.record(0.1)
    second = recorder.record(0.1)

    assert first != second
    assert first.is_file()
    assert second.is_file()
    recorder.close()


def test_discard_removes_one_file(fake_script):
    recorder = _recorder(fake_script, loud=_SAMPLE_RATE * 2, quiet=0)
    path = recorder.record(0.1)

    recorder.discard(path)

    assert not path.exists()
    recorder.discard(path)  # missing files are ignored
    recorder.close()


def test_stalled_capture_raises_audio_error(monkeypatch):
    monkeypatch.setattr(recorder_mod, "_STALL_TIMEOUT_S", 0.2)
    argv = [sys.executable, "-c", "import time; time.sleep(30)"]
    recorder = CommandRecorder(AudioConfig(), argv=argv)

    with pytest.raises(AudioError, match="stalled"):
        recorder.record(0.1)


def test_capture_ending_early_reports_stderr(fake_script):
    body = "import sys" + chr(10) + 'sys.stderr.write("device is busy")' + chr(10)
    script = fake_script("failing-capture", body)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script)])

    with pytest.raises(AudioError, match="ended early: device is busy"):
        recorder.record(0.5)


def test_stderr_detail_keeps_only_the_tail(fake_script):
    body = (
        "import sys"
        + chr(10)
        + 'sys.stderr.write("x" * 20000)'
        + chr(10)
        + 'sys.stderr.write("device is busy")'
        + chr(10)
        + "sys.stderr.flush()"
        + chr(10)
    )
    script = fake_script("chatty-capture", body)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script)])

    with pytest.raises(AudioError) as excinfo:
        recorder.record(0.5)

    message = str(excinfo.value)
    assert message.endswith("device is busy")
    assert len(message) < 5000  # only the trailing bytes are kept


def test_noisy_stderr_does_not_block_capture(fake_script):
    script = fake_script("noisy-capture", _NOISY_STDERR_CAPTURE)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script)])

    path = recorder.record(0.05)

    _, frames = _read_wav(path)
    assert frames == _LOUD_FRAME * 2 + _LOUD_FRAME[:320]
    recorder.close()


# Spawns a child that inherits stdout and sleeps, then writes 0.05 s of loud
# PCM and sleeps too: stopping only the direct child leaves the child holding
# the pipe open, so the reader thread would block until its join timeout.
_TREE_CAPTURE = """
import subprocess, sys, time

subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
sys.stdout.buffer.write(b"\\xff\\x7f" * 800)
sys.stdout.buffer.flush()
time.sleep(60)
"""


def test_close_stops_capture_children(fake_script):
    script = fake_script("tree-capture", _TREE_CAPTURE)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script)])
    recorder.record(0.05)  # keeps the capture process alive

    started = time.monotonic()
    recorder.close()
    elapsed = time.monotonic() - started

    assert elapsed < 3.0  # the 5 s reader join timeout would show up here


# Spawns a child that inherits stdout and sleeps, writes 0.05 s of loud PCM,
# then exits at once: the child alone keeps the pipe open, so only signalling
# the process group (not the direct child) unblocks the reader.
_WRAPPER_EXITS_CAPTURE = """
import subprocess, sys

subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
sys.stdout.buffer.write(b"\\xff\\x7f" * 800)
sys.stdout.buffer.flush()
"""


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="taskkill /T needs a live parent; killpg stops orphans on POSIX",
)
def test_close_stops_children_after_wrapper_exits(fake_script):
    script = fake_script("exiting-wrapper", _WRAPPER_EXITS_CAPTURE)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script)])
    recorder.record(0.05)

    started = time.monotonic()
    recorder.close()
    elapsed = time.monotonic() - started

    assert elapsed < 3.0  # the 5 s reader join timeout would show up here


# One second of 0x0001, one second of 0x0002, then 0x0003 forever: lets a test
# tell buffered audio (1/2) from live audio (3) after flush().
_TONE_THEN_LIVE = """
import sys, time

out = sys.stdout.buffer
out.write(b"\\x01\\x00" * 16000)
out.flush()
out.write(b"\\x02\\x00" * 16000)
out.flush()
while True:
    out.write(b"\\x03\\x00" * 1600)
    out.flush()
    time.sleep(0.1)
"""


def test_flush_drops_buffered_audio(fake_script):
    script = fake_script("tone-capture", _TONE_THEN_LIVE)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script)])

    first = recorder.record(0.1)
    time.sleep(0.6)  # let the rest of the burst pile up in the buffer
    recorder.flush()
    second = recorder.record(0.1)

    _, first_frames = _read_wav(first)
    _, second_frames = _read_wav(second)
    assert first_frames == b"\x01\x00" * 1600
    assert second_frames == b"\x03\x00" * 1600
    recorder.close()


def test_flush_before_first_record_is_a_noop(fake_script):
    recorder = _recorder(fake_script, loud=_SAMPLE_RATE * 2 * 2, quiet=0)

    recorder.flush()
    recorder.flush()
    path = recorder.record(0.1)

    _, frames = _read_wav(path)
    assert frames == _LOUD_FRAME * 5
    recorder.close()


def test_flush_after_close_is_a_noop(fake_script):
    recorder = _recorder(fake_script, loud=_SAMPLE_RATE * 2, quiet=0)
    recorder.record(0.1)

    recorder.close()
    recorder.flush()  # does not touch the stopped capture


# Stalls on the first run (creates a marker file), then writes one clip:
# lets a test see that a stalled capture is replaced on the next record.
_STALL_ONCE = """
import os, sys, time

marker = sys.argv[1]
if not os.path.exists(marker):
    open(marker, "w").close()
    time.sleep(30)
sys.stdout.buffer.write(b"\\xff\\x7f" * 800)
sys.stdout.buffer.flush()
time.sleep(0.5)
"""


def test_record_restarts_after_a_stall(fake_script, monkeypatch, tmp_path):
    # Generous stall timeout so the fake shim's startup cannot race the marker.
    monkeypatch.setattr(recorder_mod, "_STALL_TIMEOUT_S", 1.0)
    script = fake_script("stall-once", _STALL_ONCE)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script), str(tmp_path / "first-run-done")])

    with pytest.raises(AudioError, match="stalled"):
        recorder.record(0.1)
    path = recorder.record(0.05)

    _, frames = _read_wav(path)
    assert frames == _LOUD_FRAME * 2 + _LOUD_FRAME[:320]
    recorder.close()


def test_record_follows_a_continuous_stream(fake_script):
    script = fake_script("tone-capture", _TONE_THEN_LIVE)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script)])

    first = recorder.record(1.0)
    second = recorder.record(1.0)

    _, first_frames = _read_wav(first)
    _, second_frames = _read_wav(second)
    assert first_frames == b"\x01\x00" * 16000
    assert second_frames == b"\x02\x00" * 16000  # no gap, no restart
    recorder.close()


def test_failed_restart_clears_the_dead_capture(fake_script, monkeypatch):
    script = fake_script("one-shot-capture", _CAPTURE_SCRIPT)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script), str(_SAMPLE_RATE * 4), "0"])
    recorder.record(0.1)
    time.sleep(0.2)  # let the capture process exit

    def fail_new_capture(argv, max_buffer_bytes):
        raise AudioUnavailable("no device")

    monkeypatch.setattr(recorder_mod, "_Capture", fail_new_capture)

    with pytest.raises(AudioUnavailable, match="no device"):
        recorder.record(0.1)
    assert recorder._capture is None
    recorder.close()


def test_dead_capture_is_restarted_on_next_record(fake_script):
    # The script exits after writing one clip; the next record must start a
    # fresh capture process instead of failing on the closed pipe.
    script = fake_script("one-shot-capture", _CAPTURE_SCRIPT)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script), str(_SAMPLE_RATE * 4), "0"])

    first = recorder.record(0.1)
    time.sleep(0.2)  # let the process exit
    second = recorder.record(0.1)

    assert first.is_file()
    assert second.is_file()
    assert first != second
    recorder.close()


# Two seconds of 0x0001, then 0x0002 in 0.1 s bursts forever: when nobody
# reads, the backlog cap must keep the newest audio (2) and drop the old (1).
_OLD_THEN_NEW = """
import sys, time

out = sys.stdout.buffer
out.write(b"\\x01\\x00" * 32000)
out.flush()
while True:
    out.write(b"\\x02\\x00" * 1600)
    out.flush()
    time.sleep(0.1)
"""


def test_backlog_trimming_keeps_samples_aligned():
    buffer = bytearray(b"\x01\x02\x03\x04\x05\x06")

    recorder_mod._trim_backlog(buffer, 5)

    assert bytes(buffer) == b"\x03\x04\x05\x06"


def test_backlog_keeps_only_the_newest_audio(fake_script):
    script = fake_script("backlog-capture", _OLD_THEN_NEW)
    recorder = CommandRecorder(AudioConfig(), argv=[str(script)])
    first = recorder.record(0.1)  # starts the capture and reads the opening tone
    time.sleep(2.5)  # nobody reads: the buffer must drop old audio, not grow

    path = recorder.record(0.1)

    _, first_frames = _read_wav(first)
    _, frames = _read_wav(path)
    assert first_frames == b"\x01\x00" * 1600
    assert frames == b"\x02\x00" * 1600
    recorder.close()


def test_record_rejects_non_positive_seconds(fake_script):
    recorder = _recorder(fake_script, loud=0, quiet=0)

    with pytest.raises(ValueError, match="positive"):
        recorder.record(0)


def test_build_command_for_each_backend():
    assert _build_command(AudioConfig(backend="parecord")) == [
        "parecord",
        "--rate=16000",
        "--channels=1",
        "--format=s16le",
        "--raw",
    ]
    assert _build_command(AudioConfig(backend="arecord")) == [
        "arecord",
        "-q",
        "-t",
        "raw",
        "-f",
        "S16_LE",
        "-r",
        "16000",
        "-c",
        "1",
    ]
    assert _build_command(AudioConfig(backend="pw-record")) == [
        "pw-record",
        "--rate",
        "16000",
        "--channels",
        "1",
        "--format",
        "s16",
        "-",
    ]


def test_build_command_for_ffmpeg_on_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")

    assert _build_command(AudioConfig(backend="ffmpeg", device="Stinger USB")) == [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "dshow",
        "-audio_buffer_size",
        "50",
        "-i",
        "audio=Stinger USB",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-",
    ]


def test_build_command_for_ffmpeg_on_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")

    cmd = _build_command(AudioConfig(backend="ffmpeg"))

    assert cmd[:9] == [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "pulse",
        "-i",
        "default",
    ]
    assert cmd[-9:] == ["-ac", "1", "-ar", "16000", "-f", "s16le", "-acodec", "pcm_s16le", "-"]


def test_auto_backend_resolves_per_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(recorder_mod, "_detect_dshow_device", lambda: "Stinger USB")
    assert _build_command(AudioConfig(backend="auto"))[0] == "ffmpeg"

    monkeypatch.setattr(sys, "platform", "linux")
    assert _build_command(AudioConfig(backend="auto"))[0] == "parecord"


_DSHOW_LISTING = """
[dshow @ 0000] "DirectShow video devices (some may be both video and audio devices)"
[dshow @ 0000]   "Integrated Webcam"
[dshow @ 0000]     Alternative name "@device_pnp_\\\\?\\\\usb#vid_0c45"
[dshow @ 0000] "DirectShow audio devices"
[dshow @ 0000]   "Microphone (Realtek(R) Audio)"
[dshow @ 0000]     Alternative name "@device_cm_{33D9A762}"
[dshow @ 0000]   "Stinger USB"
[dshow @ 0000]     Alternative name "@device_cm_{33D9A761}"
"""


def test_parse_dshow_audio_device_skips_video_and_alternative_names():
    assert parse_dshow_audio_device(_DSHOW_LISTING) == "Microphone (Realtek(R) Audio)"


_DSHOW_LISTING_TAGGED = """
[in#0 @ 0000] "DroidCam Video" (video)
[in#0 @ 0000]   Alternative name "@device_pnp_\\\\?\\\\root#media#0002"
[in#0 @ 0000] "OBS Virtual Camera" (none)
[in#0 @ 0000]   Alternative name "@device_sw_{860BB310}"
[in#0 @ 0000] "Microphone (HyperX Cloud Stinger S)" (audio)
[in#0 @ 0000]   Alternative name "@device_cm_{33D9A762}"
[in#0 @ 0000] "Voicemeeter Out A4 (VB-Audio Voicemeeter VAIO)" (audio)
"""


def test_parse_dshow_audio_device_understands_tagged_output():
    assert parse_dshow_audio_device(_DSHOW_LISTING_TAGGED) == (
        "Microphone (HyperX Cloud Stinger S)"
    )


def test_parse_dshow_audio_device_returns_none_without_audio_section():
    output = '[dshow @ 0000] "DirectShow video devices"\n[dshow @ 0000]   "Webcam"\n'

    assert parse_dshow_audio_device(output) is None


def test_detect_dshow_device_runs_ffmpeg_listing(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 1, "", _DSHOW_LISTING)

    monkeypatch.setattr(recorder_mod.subprocess, "run", fake_run)

    assert recorder_mod._detect_dshow_device() == "Microphone (Realtek(R) Audio)"
    assert seen["cmd"][:4] == ["ffmpeg", "-hide_banner", "-list_devices", "true"]
    assert seen["kwargs"]["encoding"] == "utf-8"
    assert seen["kwargs"]["errors"] == "replace"


def test_parse_dshow_audio_device_keeps_non_ascii_names():
    output = '[in#0 @ 0000] "Microfone (Áudio USB)" (audio)\n'

    assert parse_dshow_audio_device(output) == "Microfone (Áudio USB)"


def test_detect_dshow_device_without_devices_raises_unavailable(monkeypatch):
    monkeypatch.setattr(
        recorder_mod.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, "", "no devices"),
    )

    with pytest.raises(AudioUnavailable, match="no ffmpeg DirectShow audio device"):
        recorder_mod._detect_dshow_device()


def test_detect_dshow_device_missing_ffmpeg_raises_unavailable(monkeypatch):
    def fake_run(cmd, **kwargs):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(recorder_mod.subprocess, "run", fake_run)

    with pytest.raises(AudioUnavailable, match="failed to run ffmpeg"):
        recorder_mod._detect_dshow_device()


def test_recorder_detects_the_device_at_construction(monkeypatch, caplog):
    monkeypatch.setattr(sys, "platform", "win32")
    calls = []

    def fake_detect():
        calls.append(1)
        return "Stinger USB"

    monkeypatch.setattr(recorder_mod, "_detect_dshow_device", fake_detect)
    with caplog.at_level(logging.INFO, logger="nova.audio.recorder"):
        recorder = CommandRecorder(AudioConfig(backend="ffmpeg"))

    assert calls == [1]
    assert "Stinger USB" in caplog.text
    first = recorder._argv()
    assert first == recorder._argv()
    assert calls == [1]


def test_explicit_device_skips_detection(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        recorder_mod, "_detect_dshow_device", lambda: pytest.fail("should not detect a device")
    )

    recorder = CommandRecorder(AudioConfig(backend="ffmpeg", device="Stinger USB"))

    assert "audio=Stinger USB" in recorder._argv()


class _FailingCapture:
    """Stands in for a capture process whose audio stream ends early."""

    def __init__(self, argv, max_buffer_bytes):
        self.argv = argv

    def alive(self):
        return True

    def read_exact(self, nbytes, timeout):
        raise AudioError("audio capture ended early")

    def flush(self):
        pass

    def close(self):
        pass


def test_detected_device_is_looked_up_again_after_capture_failure(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    calls = []

    def fake_detect():
        calls.append(1)
        return f"Stinger USB {len(calls)}"

    monkeypatch.setattr(recorder_mod, "_detect_dshow_device", fake_detect)
    monkeypatch.setattr(recorder_mod, "_Capture", _FailingCapture)
    recorder = CommandRecorder(AudioConfig(backend="ffmpeg"))
    assert calls == [1]

    with pytest.raises(AudioError):
        recorder.record(0.1)
    with pytest.raises(AudioError):
        recorder.record(0.1)

    assert len(calls) == 2


def test_factory_returns_recorder():
    result = build_recorder(AudioConfig(backend="ffmpeg", device="Test Mic"))

    assert isinstance(result, CommandRecorder)
    assert isinstance(result, Recorder)


def test_null_recorder_refuses_to_record():
    recorder = NullRecorder()

    with pytest.raises(AudioUnavailable, match="disabled"):
        recorder.record(1.0)
    with pytest.raises(AudioUnavailable, match="disabled"):
        recorder.record_utterance(1.0)
    recorder.flush()
    recorder.close()
    assert isinstance(recorder, Recorder)
