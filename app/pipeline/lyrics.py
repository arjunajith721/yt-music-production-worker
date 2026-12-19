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


def build_srt(lyrics: str, duration: float) -> str:
    """Distribute lyric lines evenly over the track duration."""
    lines = [line.strip() for line in lyrics.splitlines() if line.strip() and not line.strip().startswith("[")]
    if not lines or duration <= 0:
        return ""
    slot = duration / len(lines)
    blocks = []
    for index, line in enumerate(lines):
        start = index * slot
        end = min(duration, start + slot * 0.92)
        blocks.append(f"{index + 1}\n{_srt_timestamp(start)} --> {_srt_timestamp(end)}\n{line}\n")
    return "\n".join(blocks)
