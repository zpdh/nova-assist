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

Each recording is one capture process. Its stdout is read by a small daemon
thread so a tool that stops producing audio raises `AudioError` (stall
timeout) instead of blocking the loop forever, and its stderr goes to an
anonymous temp file that is read into the error message when the tool exits
early. The capture format is fixed at 16 kHz mono 16-bit PCM because
whisper.cpp requires it; other config values are rejected at load time.

## Speech output

`nova.tts` follows the STT pattern: a `Speaker` protocol and a
`build_speaker` factory over three backends.

- **piper** (default) — `piper` synthesizes a WAV from text on stdin, then a
  player (`pw-play` by default) plays it.
- **espeak-ng** — one `espeak-ng -v <voice> <text>` call per reply.
- **none** — silent (`--silent`, tests).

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
voice mode. That is also the quickest way to try Nova without a microphone.

## CLI

`python -m nova` (`src/nova/__main__.py`) builds everything from config via
`build_assistant(config, listener, session_id)`:

- `--text` — type commands instead of speaking them;
- `--silent` — replace the TTS backend with `none`;
- `--session ID` — resume a stored session (a new one is created otherwise and
  its id is printed at start).

## Verification

- `pytest` — 198 unit tests, no hardware: fake recorder/transcriber/speaker
  drive the loop, fake scripts stand in for the capture tool and TTS binaries,
  and one regression test runs the loop against the real `CommandRecorder`.
- `python -m nova --help` and the config-error path (`exit 2`) are exercised
  from the CLI tests.
- Not yet exercised live (needs the Fedora host with microphone, whisper.cpp
  build and piper voice): the full spoken round-trip. To try it:
  `python -m nova` on that host.
