"""Tests for the playback-stall KPI (kiosk_core.pipeline_latency).

V2V stops on the first sound, so a cached opener followed by seconds of
silence before the answer looked healthy. compute_playback_stalls replays the
published segments as an ideal client and reports that dead air.
"""
import wave

from kiosk_core.audio_session import _wav_duration_seconds
from kiosk_core.pipeline_latency import compute_playback_stalls


def test_back_to_back_segments_have_no_stall():
    # Segment 2 is published while segment 1 is still playing.
    assert compute_playback_stalls([(0.0, 1.0), (0.5, 2.0), (2.9, 1.0)], 150) == (0, 0.0, 0.0)


def test_gap_after_opener_is_a_stall():
    # Opener (0.6 s) at t=0, first answer sentence published at t=9 s: the
    # customer hears 8.4 s of silence.
    assert compute_playback_stalls([(0.0, 0.6), (9.0, 2.0)], 150) == (1, 8400.0, 8400.0)


def test_stalls_accumulate_from_delayed_playback_start():
    # Segment 2 starts late (t=3), so segment 3 is measured from t=5, not t=4.
    timeline = [(0.0, 1.0), (3.0, 2.0), (6.0, 1.0)]
    assert compute_playback_stalls(timeline, 150) == (2, 3000.0, 2000.0)


def test_gaps_within_threshold_are_pacing():
    assert compute_playback_stalls([(0.0, 1.0), (1.1, 1.0)], 150) == (0, 0.0, 0.0)


def test_unknown_duration_or_no_audio_reports_none():
    assert compute_playback_stalls([], 150) is None
    assert compute_playback_stalls([(0.0, None), (1.0, 1.0)], 150) is None


def test_wav_duration_reads_header(tmp_path):
    path = tmp_path / "seg.wav"
    with wave.open(str(path), "wb") as wav_out:
        wav_out.setnchannels(1)
        wav_out.setsampwidth(2)
        wav_out.setframerate(16000)
        wav_out.writeframes(b"\x00\x00" * 8000)
    assert _wav_duration_seconds(path) == 0.5
    assert _wav_duration_seconds(tmp_path / "missing.wav") is None
