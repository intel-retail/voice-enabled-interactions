"""Tests for kiosk_core.service_device.

TurnTrace used to report ``tts.device == "CPU"`` for every run because the
span default was never overwritten -- including asr-*_tts-gpu benchmark runs
where /v1/model-info reported GPU throughout. The device must now come from
the service, and an unreadable service must show UNKNOWN, never a guess.
"""
from unittest.mock import MagicMock, patch

import httpx
import pytest

from kiosk_core import service_device
from kiosk_core.pipeline_latency import AsrSpan, TtsSpan

TTS_URL = "http://text-to-speech:8011/v1/audio/speech"


@pytest.fixture(autouse=True)
def _fresh_cache():
    service_device.clear_cache()
    yield
    service_device.clear_cache()


def _response(payload):
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_model_info_url_derived_from_service_url():
    assert service_device.model_info_url(TTS_URL) == "http://text-to-speech:8011/v1/model-info"


def test_model_info_url_override_wins():
    assert service_device.model_info_url(TTS_URL, "http://x/info") == "http://x/info"


def test_reports_device_upper_cased():
    with patch.object(service_device.httpx, "get", return_value=_response({"device": "gpu"})) as get:
        assert service_device.resolve_device(TTS_URL) == "GPU"
    assert get.call_args.args[0] == "http://text-to-speech:8011/v1/model-info"


def test_successful_lookup_is_cached():
    with patch.object(service_device.httpx, "get", return_value=_response({"device": "GPU"})) as get:
        service_device.resolve_device(TTS_URL, ttl_seconds=60)
        service_device.resolve_device(TTS_URL, ttl_seconds=60)
    assert get.call_count == 1


@pytest.mark.parametrize(
    "side_effect",
    [httpx.ConnectError("down"), _response({}), _response({"device": ""}), _response(["GPU"])],
)
def test_unreadable_service_reports_unknown_and_is_not_cached(side_effect):
    kwargs = {"side_effect": side_effect} if isinstance(side_effect, Exception) else {"return_value": side_effect}
    with patch.object(service_device.httpx, "get", **kwargs):
        assert service_device.resolve_device(TTS_URL) == service_device.UNKNOWN_DEVICE
    with patch.object(service_device.httpx, "get", return_value=_response({"device": "CPU"})):
        assert service_device.resolve_device(TTS_URL) == "CPU"


def test_span_defaults_do_not_claim_cpu():
    assert AsrSpan().device == "UNKNOWN"
    assert TtsSpan().device == "UNKNOWN"
