"""Microphone capture: record 16 kHz mono WAV clips for speech-to-text.

The public surface is the :class:`Recorder` protocol and :func:`build_recorder`,
which selects an implementation from config. Backends keep capture-tool
details private.
"""

from __future__ import annotations

from nova.audio.config import (
    BACKEND_ARECORD,
    BACKEND_AUTO,
    BACKEND_FFMPEG,
    BACKEND_PARECORD,
    BACKEND_PWRECORD,
    AudioConfig,
)
from nova.audio.errors import AudioError, AudioUnavailable
from nova.audio.recorder import CommandRecorder, NullRecorder, Recorder, build_recorder

__all__ = [
    "Recorder",
    "CommandRecorder",
    "NullRecorder",
    "build_recorder",
    "AudioConfig",
    "AudioError",
    "AudioUnavailable",
    "BACKEND_AUTO",
    "BACKEND_FFMPEG",
    "BACKEND_PARECORD",
    "BACKEND_ARECORD",
    "BACKEND_PWRECORD",
]
