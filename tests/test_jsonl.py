from iter8.jsonl import extract_text, parse_iso, wall_seconds


def test_extract_text_string():
    assert extract_text("  hi  ") == "hi"
    assert extract_text("") is None
    assert extract_text(None) is None


def test_extract_text_blocks():
    blocks = [
        {"type": "text", "text": "first"},
        {"type": "tool_use", "name": "Read"},  # ignored
        {"type": "text", "text": "second"},
    ]
    assert extract_text(blocks) == "first\nsecond"


def test_extract_text_nested_content_string():
    assert extract_text([{"content": "body"}]) == "body"


def test_parse_iso():
    assert parse_iso(None) is None
    assert parse_iso("not-a-date") is None
    dt = parse_iso("2026-05-21T10:00:00Z")
    assert dt is not None and dt.year == 2026


def test_wall_seconds():
    assert wall_seconds(None, None) is None
    secs = wall_seconds("2026-05-21T10:00:00Z", "2026-05-21T10:05:00Z")
    assert secs == 300
