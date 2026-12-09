"""Menu names with a size after a comma are voiced in one piece (Ranger Burgers menu)."""

from kiosk_core.audio_session import _SENTENCE_PATTERN


def _drain(text):
    out, rest = [], text
    while True:
        m = _SENTENCE_PATTERN.match(rest.lstrip())
        if m is None:
            return out, rest
        out.append(m.group(1).strip())
        rest = rest.lstrip()[m.end():]


def test_size_after_a_comma_stays_with_the_name():
    out, _ = _drain("Got it. Two Ranger Nuggets, 10 piece and one Fountain Drink, Medium added. ")
    assert out == ["Got it.", "Two Ranger Nuggets, 10 piece and one Fountain Drink, Medium added."]


def test_iced_tea_with_two_suffixes():
    out, _ = _drain("Would you also like Iced Tea, Sweet, Large? ")
    assert out == ["Would you also like Iced Tea, Sweet, Large?"]


def test_an_ordinary_comma_still_ends_a_phrase():
    out, _ = _drain("Sure, I can help with that. ")
    assert out == ["Sure,", "I can help with that."]
