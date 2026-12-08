"""Resolve the inference device an upstream speech service is running on.

audio-analyzer and text-to-speech both report their configured OpenVINO
device on ``GET /v1/model-info``. TurnTrace stamps that value onto
``asr.device`` / ``tts.device`` so benchmark traces show where inference
actually ran instead of a dataclass default.
"""

import logging
import threading
import time
from urllib.parse import urlsplit, urlunsplit

import httpx

from kiosk_core import config

logger = logging.getLogger(__name__)

UNKNOWN_DEVICE = "UNKNOWN"
MODEL_INFO_PATH = "/v1/model-info"

_cache: dict[str, tuple[float, str]] = {}
_cache_lock = threading.Lock()


def model_info_url(service_url: str, override: str = "") -> str:
    """Return the model-info URL for a service.

    Args:
        service_url: Any endpoint URL of the service, e.g. its
            ``/v1/audio/speech`` URL.
        override: Explicit model-info URL; used verbatim when non-empty.

    Returns:
        ``override`` if set, otherwise ``scheme://host:port/v1/model-info``
        derived from ``service_url``.
    """
    if override:
        return override
    parts = urlsplit(service_url)
    return urlunsplit((parts.scheme, parts.netloc, MODEL_INFO_PATH, "", ""))


def resolve_device(
    service_url: str,
    override: str = "",
    ttl_seconds: float | None = None,
    timeout_seconds: float | None = None,
) -> str:
    """Return the upper-case inference device reported by a service.

    Successful lookups are cached per URL for ``ttl_seconds``; failures are
    not cached, so a service that comes up later is picked up on the next
    turn.

    Args:
        service_url: Any endpoint URL of the service.
        override: Explicit model-info URL (see :func:`model_info_url`).
        ttl_seconds: Cache lifetime; defaults to
            ``config.MODEL_INFO_CACHE_TTL_SECONDS``.
        timeout_seconds: HTTP timeout; defaults to
            ``config.MODEL_INFO_TIMEOUT_SECONDS``.

    Returns:
        The device string (e.g. ``"CPU"``, ``"GPU"``, ``"NPU"``), or
        :data:`UNKNOWN_DEVICE` when it cannot be determined.
    """
    url = model_info_url(service_url, override)
    ttl = config.MODEL_INFO_CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    with _cache_lock:
        cached = _cache.get(url)
        if cached is not None and time.monotonic() - cached[0] < ttl:
            return cached[1]

    device = _fetch_device(url, timeout_seconds or config.MODEL_INFO_TIMEOUT_SECONDS)
    if device != UNKNOWN_DEVICE:
        with _cache_lock:
            _cache[url] = (time.monotonic(), device)
    return device


def clear_cache() -> None:
    """Drop all cached device lookups."""
    with _cache_lock:
        _cache.clear()


def _fetch_device(url: str, timeout_seconds: float) -> str:
    try:
        response = httpx.get(url, timeout=timeout_seconds, trust_env=False)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Could not read inference device from %s: %s", url, exc)
        return UNKNOWN_DEVICE
    device = str(payload.get("device") or "").strip().upper() if isinstance(payload, dict) else ""
    return device or UNKNOWN_DEVICE
