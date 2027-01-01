# Assistant loop (I5)

Increment I5 turns the libraries of I2–I4 into the assistant the project
describes: say **"Hey Nova"**, ask a question, hear the answer. It adds four
pieces around the existing layers and keeps every hardware dependency behind a
protocol so the unit suite stays hardware-free.

## Flow

```
record clip (wake hop)
  -> transcribe rolling window
  -> fuzzy-match the wake phrase
       |-- words after the phrase?  -> use them as the command
       `-- phrase alone             -> record_utterance() until silence
                                          -> transcribe -> command
  -> Session.ask(command)             (history + brain + tools)
  -> print answer, speaker.speak(answer)
```

`Assistant.step()` runs one interaction; `Assistant.run()` repeats it until
`request_stop()` or Ctrl-C. Progress is reported to an `EventListener`
(`on_state`, `on_heard`, `on_answer`, `on_error`); the terminal UI
(`ConsoleListener`) prints those events as plain lines.

## Rolling wake window

Matching the wake phrase on transcribed text works with any STT backend, but
transcribing isolated fixed windows would cut the phrase in half whenever it
straddles a boundary. With a 2 s window and a 1 s phrase that would miss about
a third of attempts.

The assistant therefore records clips of `wake_window_seconds / 2` (1 s by
default) and transcribes the newest two clips concatenated (`concat_wavs`), so
the 2 s window advances by 1 s each time. Any phrase shorter than
`window - hop` (1 s) is fully contained in some window, regardless of when the
speaker starts. The first window is the first clip alone.

Each clip is a distinct temporary file; the assistant calls
`Recorder.discard()` on a clip as soon as it leaves the window (evicted by a
newer clip, or when the phrase matched) so an always-on loop does not pile up
files. The concatenated window lives in the assistant's own work directory,
which is removed on `close()`.

The phrase itself is matched fuzzily in `nova.wake`: a sliding window of
`len(phrase)` words is scored against the phrase with
`difflib.SequenceMatcher`; the best window at or above `[wake] threshold`
(default 0.8) wins, and the words after it are the command. Case and
punctuation are ignored, so "Hey, Nova!" and "hey noba" both match.

## Command capture

If nothing followed the phrase, `CommandRecorder.record_utterance()` records
until the speaker stops: an energy-based `Endpointer` starts the utterance
after two voiced 20 ms frames and ends it after `silence_seconds` of trailing
silence (or the `max_utterance_seconds` cap). If speech never starts it returns
`None` and the assistant goes back to listening.

The recorder keeps one capture process running and reads from its continuous
stream, so wake clips follow each other without gaps (a fresh ffmpeg process on
Windows takes about half a second to open a DirectShow device, which would
otherwise drop roughly a third of every wake window). Audio the tool produces
while the assistant is thinking or speaking is dropped by `Recorder.flush()`
at the start of `_listen_for_wake()`, so stale audio from thinking or speaking
is discarded before listening resumes (only a block being read at the same
instant can slip through). If the tool exits or stops producing audio, the
reader raises `AudioError` (stall timeout) and the recorder stops the process
and starts a fresh one on the next call; a dead pipe is never read twice.

Its stdout is read by a small daemon thread into a buffer capped at the newest
two seconds: older backlog is dropped while nobody reads, so memory stays
bounded and the next clip starts from recent audio. `flush()` bumps an epoch
and empties the buffer so a block the reader was fetching cannot land after
the clear (at most one read block of live audio, about 64 ms, is dropped with
it). stderr is drained by another daemon thread that keeps only
the trailing 4 KB, included in the error message when the tool exits early.
The capture format is fixed at 16 kHz mono 16-bit PCM because whisper.cpp
requires it; other config values are rejected at load time. Stopping the
process kills its children too (the whole process group on POSIX, even after
the direct child exits; `taskkill /T` on Windows while the parent is alive;
an orphaned Windows child can keep the pipe open, leaving a daemon reader
thread until it exits).

## Speech output

`nova.tts` follows the STT pattern: a `Speaker` protocol and a
`build_speaker` factory over three backends.

- **piper** (default) — `piper` synthesizes a WAV from text on stdin, then a
  player plays it: `[tts] player = "auto"` picks the Windows built-in
  `winsound` player on Windows or the `player_path` command (`pw-play` on
  Linux). `player = "builtin"` forces winsound (rejected off Windows at config
  load); `player = "command"` always runs `player_path`. winsound playback
  runs on a worker thread and is stopped if it exceeds the play timeout.
- **espeak-ng** — one `espeak-ng -v <voice> <text>` call per reply.
- **none** — silent (`--silent`, tests).

## Platforms

The same code runs on Linux (Fedora/KDE) and Windows 11; only defaults differ,
resolved at runtime through `nova.platform`:

| Setting | Linux | Windows |
|---|---|---|
| `[audio] backend = "auto"` | `parecord` | `ffmpeg` (DirectShow) |
| `[audio] device` | PulseAudio source (`default` when blank) | DirectShow device name (first one when blank) |
| `[tts] player = "auto"` | `command` (`player_path`, default `pw-play`) | `builtin` (winsound) |
| `[stt]` default binaries | `whisper-cli`, `whisper-server` | `whisper-cli.exe`, `whisper-server.exe` |

`CommandRecorder` resolves the capture command when it is constructed, so a
missing tool or an empty ffmpeg DirectShow device list fails at startup
instead of on the first wake clip (construction can therefore block for up to
the 5 s ffmpeg device-listing timeout and raise `AudioUnavailable`). With a
blank Windows device the first reported DirectShow device is used and logged
once; it is looked up again if that capture fails, and setting
`[audio] device` skips detection entirely. On Windows the whisper-server port
probe skips `SO_REUSEADDR`, which would otherwise let a busy port look free.

## Error policy

| Failure | Behaviour |
|---|---|
| `AudioUnavailable`, `SttUnavailable` | fatal: `run()` propagates, the CLI prints the error and exits `1` |
| `AudioError`, `SttError` (transient), `BrainError` | reported via `on_error`, then the loop waits 1 s (interruptible by `request_stop`) and listens again |
| `TtsError` / `TtsUnavailable` | reported via `on_error`; the answer stays on screen and the loop continues |

`Assistant.close()` is best effort: a failing closer is logged and the
remaining resources (recorder, transcriber, speaker, brain, store, work
directory) are still released. The CLI builds the assistant inside the guarded
block so nothing leaks if construction fails.

`--text` bypasses the microphone and wake phrase entirely: typed lines go
through `Assistant.ask()`, so history, brain and speech behave the same as in
voice mode. It also skips the capture backend (`build_assistant(...,
microphone=False)`), so text mode works without ffmpeg or a microphone. That is
also the quickest way to try Nova without a microphone.

## CLI

`python -m nova` (`src/nova/__main__.py`) builds everything from config via
`build_assistant(config, listener, session_id)`:

- `--text` — type commands instead of speaking them;
- `--silent` — replace the TTS backend with `none`;
- `--session ID` — resume a stored session (a new one is created otherwise and
  its id is printed at start).

## Verification

- `pytest` — 246 unit tests, no hardware: fake recorder/transcriber/speaker
  drive the loop, fake scripts stand in for the capture tool and TTS binaries,
  and one regression test runs the loop against the real `CommandRecorder`.
- `python -m nova --help` and the config-error path (`exit 2`) are exercised
  from the CLI tests.
- GitHub Actions runs lint, format and the suite on `ubuntu-latest` and
  `windows-latest`.
- Live on Windows 11 (2027-01-01): `ffmpeg` DirectShow capture at 16 kHz mono
  in a continuous stream (first 1 s clip after ~0.5 s startup, following clips
  back to back), `whisper-cli.exe` and `whisper-server.exe` transcribing
  synthesized speech, `piper.exe` + `winsound` playback, and the assistant loop
  end to end (real STT, brain client and TTS, stub LLM, clips cut from a
  synthesized "hey nova what time is it" recording).
- Still unverified: a wake phrase spoken into the physical microphone through
  the live loop (the acoustic speaker-to-mic loopback was too faint for
  whisper here). To try it: `python -m nova` and say "hey nova".
