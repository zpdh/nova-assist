"""Energy-based voice activity detection.

:class:`Endpointer` consumes fixed-size mono 16-bit PCM frames and decides when
a spoken utterance has ended: after enough voiced frames start it, followed by
a stretch of silence (or the maximum duration cap).
"""

from __future__ import annotations

import math
import sys
from array import array

DEFAULT_FRAME_MS = 20
# Voiced frames needed to start an utterance (~40 ms) so single clicks do not.
DEFAULT_START_FRAMES = 2


def frame_rms(pcm: bytes) -> float:
    """Return the RMS level of 16-bit little-endian PCM as 0..1 of full scale."""
    samples = _samples(pcm)
    if not samples:
        return 0.0
    total = sum(sample * sample for sample in samples)
    return math.sqrt(total / len(samples)) / 32768.0


class Endpointer:
    """Finds the end of one spoken utterance in a stream of PCM frames."""

    def __init__(
        self,
        sample_rate: int,
        *,
        frame_ms: int = DEFAULT_FRAME_MS,
        threshold: float,
        silence_seconds: float,
        max_seconds: float,
    ) -> None:
        if frame_ms <= 0 or sample_rate <= 0:
            raise ValueError("frame_ms and sample_rate must be positive")
        self.frame_bytes = sample_rate * frame_ms // 1000 * 2
        self._threshold = threshold
        self._silence_frames = max(1, round(silence_seconds * 1000 / frame_ms))
        self._max_frames = max(1, round(max_seconds * 1000 / frame_ms))
        self._voiced_frames = 0
        self._trailing_silence = 0
        self._frames = 0
        self.speech_started = False
        self.timed_out = False

    def feed(self, frame: bytes) -> bool:
        """Consume one frame; return True once the utterance is complete."""
        voiced = frame_rms(frame) >= self._threshold
        self._frames += 1
        if not self.speech_started:
            if voiced:
                self._voiced_frames += 1
                if self._voiced_frames >= DEFAULT_START_FRAMES:
                    self.speech_started = True
            else:
                self._voiced_frames = 0
        elif voiced:
            self._trailing_silence = 0
        else:
            self._trailing_silence += 1
            if self._trailing_silence >= self._silence_frames:
                return True
        if self._frames >= self._max_frames:
            self.timed_out = True
            return True
        return False


def _samples(pcm: bytes) -> array:
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


__all__ = ["Endpointer", "frame_rms", "DEFAULT_FRAME_MS", "DEFAULT_START_FRAMES"]
