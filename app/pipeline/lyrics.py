"""Lyrics handling: user supplied lyrics, language-aware placeholder
generation and SRT subtitle building.

Real lyric writing can be plugged in by sending lyrics with the job request.
The built-in generator is a deterministic template (clearly marked as such in
the job metadata) that exists so the pipeline is testable offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TEMPLATES: dict[str, list[str]] = {
    "ml": [
        "കടലിന്റെ അലയിൽ ഞാൻ നിന്നു",
        "നിലാവിന്റെ വെളിച്ചത്തിൽ കാത്തിരുന്നു",
        "ഹൃദയം പാടുന്നു നിന്റെ പേരിൽ",
        "സ്വപ്നങ്ങൾ പറക്കുന്നു ആകാശത്തിൽ",
        "ഓർമ്മകൾ മഴയായി പെയ്യുന്നു",
        "മനസ്സിൽ ഒരു തീ പാടുന്നു",
        "കാലം നിന്നു പോകുന്നു",
        "എന്റെ പാട്ട് നിന്നിലേക്ക് ഒഴുകുന്നു",
    ],
    "hi": [
        "समंदर की लहरों में खड़ा हूँ मैं",
        "चाँद की रोशनी में जागता हूँ मैं",
        "दिल गा रहा है तेरा ही नाम",
        "सपने उड़ रहे हैं आसमान में",
    ],
    "en": [
        "Waves of light are calling out my name",
        "Underneath the moon I wait the same",
        "My heart is singing just for you",
        "Dreams are rising in the blue",
        "Memories fall like summer rain",
        "There is a fire inside my brain",
        "Time keeps moving on its way",
        "This song will find you night or day",
    ],
}

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class LyricsResult:
    text: str
    language: str
    source: str
    instrumental: bool = False


def clean_lyrics(text: str, max_chars: int = 20000) -> str:
    text = _CONTROL_CHARS.sub("", text or "")
    text = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").split("\n"))
    return text.strip()[:max_chars]


def generate_template_lyrics(language: str, title: str, genre: str) -> str:
    """Deterministic placeholder lyrics in the requested language."""
    base = language.split("-")[0].lower()
    lines = _TEMPLATES.get(base, _TEMPLATES["en"])
    verses = [
        "[verse]\n" + "\n".join(lines[: len(lines) // 2]),
        "[chorus]\n" + "\n".join(lines[len(lines) // 2 :]),
        "[bridge]\n" + "\n".join(reversed(lines[:2])),
    ]
    header = f"{title} ({genre})"
    return clean_lyrics(header + "\n\n" + "\n\n".join(verses))


def resolve_lyrics(
    lyrics: str | None,
    generate: bool,
    language: str,
    title: str,
    genre: str,
) -> LyricsResult:
    if lyrics and lyrics.strip():
        return LyricsResult(text=clean_lyrics(lyrics), language=language, source="user")
    if generate:
        return LyricsResult(
            text=generate_template_lyrics(language, title, genre),
            language=language,
            source="generated_template",
        )
    return LyricsResult(text="", language=language, source="instrumental", instrumental=True)


def _srt_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    millis = round((seconds - int(seconds)) * 1000)
    if millis == 1000:
        millis = 999
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


# Section headers such as "[VERSE 1 – 0:15–0:45]" or "[CHORUS - 1:40 - 2:05]".
_SECTION_RE = re.compile(
    r"^\[\s*(?P<label>[^\]]*?)\s*[–-]\s*(?P<start>\d{1,2}:\d{2})\s*[–-]\s*(?P<end>\d{1,2}:\d{2})\s*\]$"
)


def _parse_mmss(value: str) -> float:
    minutes, seconds = value.split(":")
    return int(minutes) * 60 + int(seconds)


def parse_timed_sections(lyrics: str) -> list[tuple[float, float, list[str]]]:
    """Extract (start, end, lines) from lyrics with timed section headers.

    Returns an empty list when the lyrics do not carry section timings.
    """
    sections: list[dict] = []
    current: dict | None = None
    for raw in lyrics.splitlines():
        line = raw.strip()
        match = _SECTION_RE.match(line)
        if match:
            current = {
                "start": _parse_mmss(match.group("start")),
                "end": _parse_mmss(match.group("end")),
                "lines": [],
            }
            sections.append(current)
            continue
        if not line or line.startswith("["):
            continue
        if current is not None:
            current["lines"].append(line)
    return [(s["start"], s["end"], s["lines"]) for s in sections if s["lines"]]


def build_srt(lyrics: str, duration: float) -> str:
    """Build SRT subtitles.

    If the lyrics contain timed section headers (as the production briefs do)
    each section's lines are distributed inside its own time range. Otherwise
    all lines are distributed evenly over the track.
    """
    if duration <= 0:
        return ""
    entries: list[tuple[float, float, str]] = []
    sections = parse_timed_sections(lyrics)
    if sections:
        for start, end, lines in sections:
            start = max(0.0, min(start, duration))
            end = max(0.0, min(end, duration))
            if end <= start:
                continue
            slot = (end - start) / len(lines)
            for index, line in enumerate(lines):
                entry_start = start + index * slot
                entry_end = min(end, entry_start + slot * 0.92)
                entries.append((entry_start, entry_end, line))
    else:
        lines = [line.strip() for line in lyrics.splitlines() if line.strip() and not line.strip().startswith("[")]
        if not lines:
            return ""
        slot = duration / len(lines)
        for index, line in enumerate(lines):
            start = index * slot
            end = min(duration, start + slot * 0.92)
            entries.append((start, end, line))

    blocks = []
    for index, (start, end, line) in enumerate(entries):
        blocks.append(f"{index + 1}\n{_srt_timestamp(start)} --> {_srt_timestamp(end)}\n{line}\n")
    return "\n".join(blocks)
