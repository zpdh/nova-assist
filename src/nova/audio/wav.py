"""WAV helpers built on the standard library ``wave`` module.

The speech-to-text backends expect 16-bit mono PCM WAV files. These helpers
write raw little-endian PCM captured from the microphone and concatenate clips
for rolling-window wake detection.
"""

from __future__ import annotations

import wave
from collections.abc import Sequence
from pathlib import Path

SAMPLE_WIDTH_BYTES = 2  # 16-bit signed little-endian samples


def write_wav(path: Path, pcm: bytes, sample_rate: int, channels: int = 1) -> Path:
    """Write 16-bit little-endian ``pcm`` to ``path`` as a WAV file."""
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)
    return path


def concat_wavs(paths: Sequence[Path], out_path: Path) -> Path:
    """Concatenate WAV files sharing one format into ``out_path``.

    Raises:
        ValueError: if ``paths`` is empty or a file's format differs from the
            first one's.
    """
    if not paths:
        raise ValueError("concat_wavs requires at least one file")
    with wave.open(str(paths[0]), "rb") as first:
        expected = (first.getnchannels(), first.getsampwidth(), first.getframerate())
        frames = [first.readframes(first.getnframes())]
    for path in paths[1:]:
        with wave.open(str(path), "rb") as wav_file:
            actual = (wav_file.getnchannels(), wav_file.getsampwidth(), wav_file.getframerate())
            if actual != expected:
                raise ValueError(f"{path} does not match the format of {paths[0]}")
            frames.append(wav_file.readframes(wav_file.getnframes()))
    with wave.open(str(out_path), "wb") as out:
        out.setnchannels(expected[0])
        out.setsampwidth(expected[1])
        out.setframerate(expected[2])
        out.writeframes(b"".join(frames))
    return out_path


__all__ = ["write_wav", "concat_wavs", "SAMPLE_WIDTH_BYTES"]
