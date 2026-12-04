"""The endpoint shortcut trusting the low-latency preview (streaming mode).

With the analyzer's low-latency mode on there is no adaptive-pause commit, so
the shortcut trusts a preview sent after the last speech frame instead
(``RealtimeAnalyzerClient.preview_text_since``). That is safe only after the
adaptive-pause flush of the current silence, the same gate as the committed
text: a routine preview that lands in the short gap between list items
("a Double Chicken Tower, ... and a Cold Coffee") is not the end of the turn.

Reuses the harness in test_endpoint_committed_text.py.
"""

from __future__ import annotations

import pytest

from kiosk_core import config
from test_endpoint_committed_text import (  # noqa: E402  (sibling test module)
    FRAME_DURATION_SECONDS,
    SHORT_SECONDS,
    SILENCE_TIMEOUT_SECONDS,
    _FakeRealtimeClient,
    _make_session,
    _run,
)


class _LowLatencyClient(_FakeRealtimeClient):
    """Mode confirmed; the preview is final-looking and was sent after the last word."""

    def __init__(self, preview_text: str):
        super().__init__(committed_text="", preview_text=preview_text)
        self.preview_since_calls: list[float | None] = []

    def send_frame(self, pcm_bytes: bytes, is_speech=None) -> None:
        pass

    def low_latency_active(self) -> bool:
        return True

    def preview_text_since(self, reference_ts):
        self.preview_since_calls.append(reference_ts)
        return self.preview_text


class TestLowLatencyPreviewGate:
    def test_preview_ends_the_turn_after_the_adaptive_flush(self, monkeypatch):
        fake = _LowLatencyClient("Please add one chocolate brownie to my order.")
        session = _make_session(fake, adaptive_pause=0.1)
        _run(session, monkeypatch, low_latency=True)

        assert config.DEFAULT_ANALYZER_LOW_LATENCY_ENABLED is True
        assert session._endpoint_shortcut_fired is True
        assert session._endpoint_wait_seconds == pytest.approx(SHORT_SECONDS, abs=FRAME_DURATION_SECONDS)

    def test_preview_before_the_adaptive_flush_is_not_trusted(self, monkeypatch):
        # No adaptive flush this silence (pause longer than the timeout): a
        # preview can land in a gap between list items, so it needs the full
        # stability window, which is longer than the timeout here.
        fake = _LowLatencyClient("Can I get a double chicken tower.")
        session = _make_session(fake, adaptive_pause=10.0)
        _run(session, monkeypatch, low_latency=True)

        assert session._endpoint_shortcut_fired is False
        assert session._endpoint_wait_seconds == pytest.approx(SILENCE_TIMEOUT_SECONDS, abs=FRAME_DURATION_SECONDS)
