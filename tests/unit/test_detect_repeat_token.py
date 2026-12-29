from chandra.model.util import detect_repeat_token


def test_repeat_requires_one_more_than_the_scaled_limit():
    # With the defaults, a three-character phrase may appear eight times.
    assert not detect_repeat_token("page: " + "图表。" * 8)
    assert detect_repeat_token("page: " + "图表。" * 9)
    assert not detect_repeat_token("图表。" * 5 + "!" + "图表。" * 4)


def test_repeat_before_trailing_text():
    text = "abc" * 9 + " end"
    assert not detect_repeat_token(text)
    assert detect_repeat_token(text, cut_from_end=4)
    assert not detect_repeat_token(text, cut_from_end=len(text))
    assert not detect_repeat_token(text, cut_from_end=len(text) + 1)
