"""Production 002 - Mazhavillin Koottukaar (Malayalam nursery rhyme).

The job package is committed under productions/ so the exact request that will
be submitted can be reviewed (and diffed) before any expensive inference.
"""

import json
from pathlib import Path

from app.pipeline.lyrics import build_srt, parse_timed_sections
from app.schemas import JobRequest

PRODUCTION = Path(__file__).resolve().parents[1] / "productions" / "002_mazhavillin_koottukaar"


def _text(name: str) -> str:
    return (PRODUCTION / name).read_text(encoding="utf-8")


def _seconds(timestamp: str) -> float:
    hours, minutes, rest = timestamp.split(":")
    seconds, millis = rest.split(",")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000


def test_job_is_valid_and_uses_the_supplied_lyrics():
    payload = json.loads(_text("job.json"))
    request = JobRequest.model_validate(payload)

    assert request.duration_seconds == 180
    assert request.language == "ml"
    assert request.generate_lyrics is False
    assert request.use_wan is False
    assert request.monetized is False, "no commercial-use claim before license verification"
    assert request.subtitles is True

    lyrics = _text("lyrics.txt").strip()
    assert request.lyrics is not None and request.lyrics.strip() == lyrics
    assert request.prompt == _text("music_prompt.txt").strip()
    for line in ("മഴവില്ലിൻ പൂന്തോട്ടത്തിൽ", "ചിണുങ്ങി ചിണുങ്ങി ചിരിച്ചിടാം", "ടാറ്റാ ടാറ്റാ കൂട്ടുകാരേ"):
        assert line in lyrics


def test_subtitles_follow_the_supplied_timeline():
    lyrics = _text("lyrics.txt")
    sections = parse_timed_sections(lyrics)
    assert sections[0][0] == 0.0 and sections[0][1] == 15.0
    assert sections[-1][0] == 175.0 and sections[-1][1] == 180.0

    srt = build_srt(lyrics, 180)
    blocks = [block for block in srt.split("\n\n") if block.strip()]
    supplied_lines = [line for line in lyrics.splitlines() if line.strip() and not line.strip().startswith("[")]
    assert len(blocks) == len(supplied_lines)

    start, end = (_seconds(part) for part in blocks[-1].splitlines()[1].split(" --> "))
    assert 175 <= start < end <= 180
    first_start, _ = (_seconds(part) for part in blocks[0].splitlines()[1].split(" --> "))
    assert first_start == 0
