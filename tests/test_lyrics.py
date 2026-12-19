from app.pipeline.lyrics import build_srt, generate_template_lyrics, resolve_lyrics


def test_user_lyrics_win():
    result = resolve_lyrics("line one\nline two", generate=True, language="ml", title="t", genre="g")
    assert result.source == "user"
    assert result.text == "line one\nline two"


def test_generated_malayalam_lyrics():
    result = resolve_lyrics(None, generate=True, language="ml", title="Moon", genre="pop")
    assert result.source == "generated_template"
    assert result.language == "ml"
    assert any("\u0d00" <= char <= "\u0d7f" for char in result.text), "expected Malayalam script"


def test_instrumental_when_no_lyrics():
    result = resolve_lyrics(None, generate=False, language="ml", title="t", genre="g")
    assert result.instrumental is True
    assert result.text == ""


def test_template_is_deterministic():
    a = generate_template_lyrics("ml", "T", "pop")
    b = generate_template_lyrics("ml", "T", "pop")
    assert a == b


def test_srt_distributes_lines():
    srt = build_srt("first\nsecond\n[chorus]\nthird", duration=30)
    entries = [block for block in srt.split("\n\n") if block.strip()]
    assert len(entries) == 3  # section markers are skipped
    assert entries[0].startswith("1\n00:00:00,000 --> 00:00:09,200")
    assert entries[-1].splitlines()[-1] == "third"


def test_srt_empty_without_lyrics():
    assert build_srt("", 30) == ""


def test_srt_uses_timed_section_headers():
    lyrics = "[INTRO – 0:00–0:15]\nla la\n\n[VERSE – 0:15–0:45]\nline one\nline two\n"
    srt = build_srt(lyrics, 45)
    blocks = [block for block in srt.split("\n\n") if block.strip()]
    assert len(blocks) == 3
    assert blocks[0].splitlines()[1].startswith("00:00:00,000")
    assert blocks[1].splitlines()[1].startswith("00:00:15,000")
    assert blocks[2].splitlines()[1].startswith("00:00:30,000")
