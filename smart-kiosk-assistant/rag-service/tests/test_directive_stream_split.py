"""Streamed prose is not split inside a dollar price (Ranger Burgers menu)."""

from plugins.kiosk.directive_mode import _split_sentences


def test_price_at_stream_end_is_not_a_sentence_end() -> None:
    complete, rest = _split_sentences("Got it. Ranger Nuggets, 6 piece ($2.")
    assert complete == ["Got it."]
    assert rest == "Ranger Nuggets, 6 piece ($2."


def test_growing_list_releases_each_sentence_once() -> None:
    reply = "Got it. Let me show you our nugget options. Ranger Nuggets, 6 piece ($2.99); Ranger Nuggets, 10 piece ($4.49). Pick one."
    spoken: list[str] = []
    consumed = 0
    for end in range(1, len(reply) + 1):
        complete, _ = _split_sentences(reply[:end])
        spoken += complete[consumed:]
        consumed = len(complete)
    assert spoken == [
        "Got it.",
        "Let me show you our nugget options.",
        "Ranger Nuggets, 6 piece ($2.99); Ranger Nuggets, 10 piece ($4.49).",
        "Pick one.",
    ]


def test_word_at_stream_end_still_releases_at_once() -> None:
    assert _split_sentences("Got it.") == (["Got it."], "")
