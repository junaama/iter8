from iter8.format import fmt_duration, fmt_tokens, fmt_tool_calls, fmt_tool_pairs, slugify


def test_fmt_duration():
    assert fmt_duration(None) == "—"
    assert fmt_duration(0) == "—"
    assert fmt_duration(45) == "45s"
    assert fmt_duration(125) == "2m 5s"
    assert fmt_duration(3700) == "1h 1m"


def test_fmt_tokens():
    assert fmt_tokens(None) == "—"
    assert fmt_tokens(500) == "500"
    assert fmt_tokens(1500) == "1.5K"
    assert fmt_tokens(2_500_000) == "2.5M"


def test_fmt_tool_calls():
    assert fmt_tool_calls(None) == "—"
    assert fmt_tool_calls("{}") == "—"
    assert fmt_tool_calls("not json") == "—"
    out = fmt_tool_calls('{"Read": 3, "Edit": 5}')
    # higher count sorts first
    assert out.startswith("`Edit`×5")


def test_fmt_tool_pairs():
    assert fmt_tool_pairs(()) == "—"
    assert fmt_tool_pairs((("Read", 3), ("Edit", 5))) == "Read×3, Edit×5"


def test_slugify():
    assert slugify("Hello, World!") == "Hello-World"
    assert slugify("") == "session"
