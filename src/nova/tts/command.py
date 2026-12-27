"""Helpers for running external text-to-speech commands."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from nova.tts.errors import TtsError, TtsUnavailable

log = logging.getLogger(__name__)


def command_available(command: Path) -> bool:
    """True if ``command`` is a path to a file or a bare name found on PATH."""
    if len(command.parts) == 1:
        return shutil.which(str(command)) is not None
    return command.is_file()


def run_command(
    cmd: list[str],
    *,
    label: str,
    timeout: float,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` to completion, mapping OS and timeout failures to TTS errors.

    Raises:
        TtsUnavailable: if the command cannot be started.
        TtsError: if the process times out or exits non-zero.
    """
    log.debug("running: %s", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd,
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except OSError as exc:
        raise TtsUnavailable(f"failed to run {label}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TtsError(f"{label} timed out after {timeout:.0f}s") from exc
    if result.returncode != 0:
        detail = result.stderr.strip()
        suffix = f": {detail}" if detail else ""
        raise TtsError(f"{label} exited with {result.returncode}{suffix}")
    return result


__all__ = ["command_available", "run_command"]
