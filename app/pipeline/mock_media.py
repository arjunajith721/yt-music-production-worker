"""Generate real (but clearly fake) media files without any GPU or models.

Used by MOCK_MODE so the whole pipeline, API and storage flow can be tested
end-to-end on a laptop or in CI. Every artifact produced here is flagged as
mock in the job metadata - nothing pretends to be AI generated content.
"""

from __future__ import annotations

import math
import struct
import wave
import zlib
from pathlib import Path


def write_wav(path: Path, duration_seconds: float, sample_rate: int = 22050) -> Path:
    """Write a small melodic placeholder WAV (soft sine arpeggio)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, int(duration_seconds * sample_rate))
    notes = [220.0, 277.18, 329.63, 440.0, 329.63, 277.18]
    note_len = 2.0
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        chunk = bytearray()
        for frame in range(total_frames):
            t = frame / sample_rate
            freq = notes[int(t // note_len) % len(notes)]
            # gentle attack/release inside each note
            phase = t % note_len
            envelope = min(1.0, phase / 0.15, (note_len - phase) / 0.3)
            sample = math.sin(2 * math.pi * freq * t) * 0.22 * max(0.0, envelope)
            sample += math.sin(2 * math.pi * (freq / 2) * t) * 0.08
            chunk += struct.pack("<h", int(max(-1.0, min(1.0, sample)) * 32767))
            if len(chunk) >= 65536:
                wav.writeframes(bytes(chunk))
                chunk.clear()
        if chunk:
            wav.writeframes(bytes(chunk))
    return path


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path: Path, width: int, height: int, color: tuple[int, int, int], accent: tuple[int, int, int]) -> Path:
    """Write a simple gradient placeholder PNG with pure stdlib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter: none
        for x in range(width):
            mix = (x / max(1, width - 1) + y / max(1, height - 1)) / 2
            r = int(color[0] * (1 - mix) + accent[0] * mix)
            g = int(color[1] * (1 - mix) + accent[1] * mix)
            b = int(color[2] * (1 - mix) + accent[2] * mix)
            raw += bytes((r, g, b))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)
    return path


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
