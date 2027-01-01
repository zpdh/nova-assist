"""Nova command line: the voice loop or a typed conversation.

python -m nova                # listen for the wake phrase and answer by voice
python -m nova --text         # type questions instead of speaking them
python -m nova --silent       # answer in the terminal without speaking
python -m nova --session ID   # continue a stored conversation
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from nova.app import Assistant, ConsoleListener, build_assistant
from nova.audio import AudioUnavailable
from nova.brain import BrainError
from nova.config import Config
from nova.logging_setup import setup_logging
from nova.stt import SttUnavailable
from nova.tts import BACKEND_NONE


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="nova", description="Nova voice assistant.")
    parser.add_argument(
        "--text",
        action="store_true",
        help="type questions instead of using the microphone",
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="do not speak the answers aloud",
    )
    parser.add_argument(
        "--session",
        metavar="ID",
        help="continue this stored session (creates it if new)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    setup_logging()
    try:
        config = Config.load()
    except ValueError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.silent:
        config = replace(config, tts=replace(config.tts, backend=BACKEND_NONE))

    listener = ConsoleListener(config.wake.phrase)
    assistant: Assistant | None = None
    try:
        assistant = build_assistant(config, listener, args.session, microphone=not args.text)
        print(f"Session: {assistant.session_id}")
        if args.text:
            _run_text(assistant)
        else:
            assistant.run()
    except KeyboardInterrupt:
        print()
        return 0
    except (AudioUnavailable, SttUnavailable) as exc:
        print(f"audio error: {exc}", file=sys.stderr)
        return 1
    finally:
        if assistant is not None:
            assistant.close()
    return 0


def _run_text(assistant: Assistant) -> None:
    """Read typed commands from stdin until EOF."""
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            assistant.ask(text)
        except BrainError as exc:
            print(f"brain error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
