# Nova

A local, always-listening voice assistant for the desktop (Fedora / KDE).

Say **"Hey Nova"** and it listens, transcribes locally, asks a language model
(optionally with web search), and answers — by voice and in a terminal UI.

## Status

Incremental build. Current progress:

- **I0/I1 — STT GPU proof:** whisper.cpp (Vulkan) builds and runs on the AMD GPU.
  See [`docs/stt-gpu-proof.md`](docs/stt-gpu-proof.md).
- **I2 — Project skeleton:** package layout, typed config, logging, tests.
- **I3 — Brain:** OpenAI-compatible chat client, model router, bounded
  `web_search` tool loop.
- **I4 — Store:** SQLite sessions and a session service composing brain and
  history.
- **I5 — Assistant loop:** wake-phrase matching, microphone capture with
  end-of-speech detection, spoken replies, and the `python -m nova` app. See
  [`docs/assistant-loop.md`](docs/assistant-loop.md).

## Requirements

- Python 3.14
- For the speech engine (see I0/I1):
  - `sudo dnf install cmake gcc-c++ glslc vulkan-loader-devel spirv-headers-devel glslang`
- For audio capture: one of `parecord` (pulseaudio-utils), `pw-record`
  (pipewire-utils), or `arecord` (alsa-utils)
- For spoken replies: `piper` plus a voice model (default), or `espeak-ng`
  (lightweight fallback), and an audio player such as `pw-play` (pipewire-utils)

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

For spoken replies with the default backend, download a piper voice into
`models/piper/` (the `.onnx` model and its `.onnx.json` config):

```bash
mkdir -p models/piper
# e.g. from https://huggingface.co/rhasspy/piper-voices
# en/en_US/lessac/medium/en_US-lessac-medium.onnx (+ .onnx.json)
```

## Running

```bash
.venv/bin/python -m nova                 # listen for "hey nova" and answer by voice
.venv/bin/python -m nova --text          # type questions instead of speaking them
.venv/bin/python -m nova --silent        # answer in the terminal without speaking
.venv/bin/python -m nova --session demo  # continue a stored conversation
```

The terminal shows each step:

```
Session: 019...
Listening for "hey nova"...
You: what time is it
Thinking...
Nova: It's ...
```

Each run starts a new stored session unless `--session ID` resumes one. The
wake phrase can be followed by the command in the same breath
("hey nova, what time is it?") or said alone, after which Nova records the
command until you stop speaking.

If a spoken reply fails (missing voice, player error), the answer still appears
in the terminal and Nova keeps listening. Missing capture or transcription
tools are fatal and exit with code `1`.

## Development

```bash
.venv/bin/pytest                     # unit tests (no hardware needed)
.venv/bin/pytest -m integration      # opt-in: real whisper.cpp + model
.venv/bin/ruff check .               # lint
.venv/bin/ruff format .              # format
```

### Test container (optional)

The hardware-free suite also runs in a clean Podman image:

```bash
podman build -f containers/test.Containerfile -t nova-test .
podman run --rm nova-test
```

GitHub Actions runs the same lint, format check and hardware-free suite on
pushes and pull requests (`.github/workflows/ci.yml`).

## Configuration

- `config.toml` — non-secret defaults (wake phrase, prompt, paths, audio and
  speech settings).
- `.env` — secrets and deployment-specific settings, gitignored. Copy from
  `.env.example`. It is **loaded automatically** (next to `config.toml`) at
  `Config.load`; real environment variables take precedence over it.

The wake phrase is read from `config.toml` and can be overridden by
`NOVA_WAKE_PHRASE`; its fuzzy-match threshold by `NOVA_WAKE_THRESHOLD`. The
`[stt]` section (`config.toml` / `NOVA_STT_*`) selects the speech-to-text
backend: `server` (resident model, lower latency) or `cli`. LLM settings come
from the environment:

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `NOVA_LLM_BASE_URL` | no | `http://localhost:20128/v1` | OpenAI-compatible endpoint |
| `NOVA_LLM_API_KEY` | yes | — | bearer token |
| `NOVA_LLM_MODEL` | yes | — | model id to use |
| `NOVA_LLM_SEARCH_PROVIDER` | no | `tavily` | provider id for the search endpoint |

The `[audio]` section (`NOVA_AUDIO_*`) controls microphone capture and the
`[tts]` section (`NOVA_TTS_*`) controls spoken replies; both are documented in
their sections below.

## Speech-to-text

The `nova.stt` package exposes a `Transcriber` protocol and a
`build_transcriber` factory, so callers never touch whisper.cpp directly.
Both backends come from the same whisper.cpp project; they differ in process
model, not in engine.

| Backend | Process model | Per-call latency | Use when |
|---|---|---|---|
| **server** (default) | one long-lived `whisper-server`, model resident in VRAM | encode + decode only (~120 ms tiny) | the assistant runs interactively / always-on — the normal case |
| **cli** | one `whisper-cli` run per file | includes model load (~80 ms tiny) | tests, batch, fallback, or a quick one-off |

Both return a `Transcript` with the text and optional word-level timings.

### Notes

- The server is started lazily on first use and stopped by `close()` (or via
  `with`). Selecting a port is subject to a probe/bind race, so startup is
  retried up to 3 times with a fresh port before failing.
- One HTTP client is reused for the server's lifetime.

## Wake phrase

The `nova.wake` module matches the wake phrase against transcribed text, so it
works with any speech-to-text backend. Matching is case- and
punctuation-insensitive and fuzzy: a sliding window of words is scored against
the phrase with `difflib.SequenceMatcher`, and the best window at or above
`[wake] threshold` (default `0.8`) wins. That accepts small recognition
misspellings ("hey noba") while rejecting unrelated speech. Anything said
after the phrase is returned as the command, so "hey nova, what time is it?"
answers in one go.

The assistant records clips half as long as `wake_window_seconds` (default
2 s → 1 s clips) and transcribes the newest two clips together, so the window
rolls forward by one second and the phrase is never cut in half by a clip
boundary.

## Audio capture

The `nova.audio` package exposes a `Recorder` protocol and a `build_recorder`
factory. `CommandRecorder` spawns the capture tool per recording, reads raw
16-bit PCM from its stdout, and writes 16 kHz mono WAV files.

| Backend | Tool |
|---|---|
| **parecord** (default) | PulseAudio / pipewire-pulse |
| **pw-record** | PipeWire native |
| **arecord** | ALSA |

- `record(seconds)` captures a fixed clip (used for the wake window) into a new
  file; the caller hands it back with `discard(path)` when it is no longer
  needed.
- `record_utterance(max_seconds)` captures a command and stops after
  `silence_seconds` of trailing silence, using a small energy-based endpointer
  (`nova.audio.vad.Endpointer`). It returns `None` when nobody spoke.

The capture format is fixed at 16 kHz mono 16-bit PCM because whisper.cpp
requires it; other values of `sample_rate` / `channels` are rejected when the
config loads. A capture tool that exits early or produces no audio for a few
seconds raises `AudioError`; whatever it wrote to stderr is included in the
message (stderr is sunk to a temp file, never an unread pipe).

Settings live in `[audio]` (`NOVA_AUDIO_*` overrides): `backend`,
`sample_rate`, `channels`, `silence_threshold` (RMS level, 0..1 of full scale),
`silence_seconds`, `max_utterance_seconds`, `wake_window_seconds`.

## Voice output

The `nova.tts` package exposes a `Speaker` protocol and a `build_speaker`
factory, selected by `[tts] backend`:

| Backend | How it speaks | Notes |
|---|---|---|
| **piper** (default) | `piper` synthesizes a WAV, `player_path` plays it | local neural TTS; needs a voice model at `voice_path` |
| **espeak-ng** | `espeak-ng -v <espeak_voice> <text>` | lightweight, robotic, no model to download |
| **none** | stays silent | `--silent`, tests, headless machines |

Command settings (`piper_path`, `player_path`, `espeak_path`) are command
names looked up on `PATH`; `voice_path` is resolved relative to `config.toml`.
A missing binary or voice raises `TtsUnavailable`; the assistant reports the
error and keeps the answer visible in the terminal.

## Brain

The `nova.brain` package answers a message with an OpenAI-compatible model and
can search the web. `build_brain` wires a chat client, a model router, and the
tool dispatchers from configuration; callers use `Brain` only.

- `Brain.ask(text)` — one question in, the answer text out.
- `Brain.chat(messages)` — a conversation, returning a `ChatResult`.

When the model asks for `web_search`, the brain calls the gateway's
`/search` endpoint, feeds the results back, and repeats up to
`MAX_TOOL_ROUNDS` (2) times. A `ModelRouter` (a Strategy) chooses the model;
the current implementation always returns the configured one.

### Demo

```bash
python -m nova.brain "what is the capital of France"
```

Requires `NOVA_LLM_API_KEY` and `NOVA_LLM_MODEL` in `.env`. Some models reject
tool calls (web search needs a tool-capable model).

The system prompt comes from config (`config.toml [brain]`,
`NOVA_BRAIN_SYSTEM_PROMPT`). The CLI composes `[system, user]`; `Brain.chat`
itself is stateless.

## Store

The `nova.store` package persists conversations in SQLite. A `Repository`
(a gateway that hides the database) stores sessions and messages; a
`Session` service composes it with the brain.

- `Repository` — `create_session`, `append`, `append_all`, `load`, `list_sessions`.
- `Session.ask(text)` — loads history, prepends the system prompt, asks the
  brain, and persists the user message plus the generated turns.
- Session ids are **uuid7** (time-ordered), so `list_sessions()` is chronological.
- The database lives at `data/nova.db` (gitignored); override with
  `NOVA_STORE_DB_PATH`.

### Demo — a persisted conversation

```bash
python -m nova.brain --session demo "My name is Antunes. Remember it."
python -m nova.brain --session demo "What is my name?"   # recalls it across runs
```

Without `--session`, the CLI stays one-shot (no persistence).

## Logging

Logs go to **stderr** and to a dated file under `logs/`:

```
logs/nova-2026-09-24.log      # first run that day
logs/nova-2026-09-24-2.log    # next run, same day
```

The level is taken from `NOVA_LOG_LEVEL` (default `INFO`). If the log file
cannot be opened, logging continues on the console only. `logs/` is gitignored.

## Layout

```
src/nova/       application package
  audio/        microphone capture (wav helpers, endpointer, command recorder)
  stt/          speech-to-text (whisper.cpp server / cli)
  wake.py       fuzzy wake-phrase matching
  brain/        language model client, tools, router
  store/        SQLite conversation persistence
  tts/          spoken replies (piper, espeak-ng, silent)
  app/          assistant loop, console listener, wiring
  __main__.py   `python -m nova` entry point
tests/          pytest suite
scripts/        build helpers (whisper.cpp Vulkan)
containers/     optional Podman build + test images
docs/           design notes and proofs
logs/           runtime logs (gitignored)
```
