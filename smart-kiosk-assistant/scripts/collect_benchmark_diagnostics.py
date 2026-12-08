#!/usr/bin/env python3
"""Capture the live kiosk stack's state when a benchmark run fails.

``benchmark_smart_kiosk_v2v.py`` (performance-tools) calls this on failure,
*before* it tears the stack down. After ``make down`` the per-turn pipeline
traces, session snapshots and container logs that explain a failure are gone,
and the run leaves only "Warmup run failed with exit code 1".

Writes into ``--out-dir`` (normally ``results/<profile>/diagnostics/``):

* ``reason.json``           -- why the run failed, when, and what was captured
* ``pipeline_recent.json``  -- kiosk-core ``GET /api/v1/pipeline/recent``
* ``sessions.json``         -- kiosk-core ``GET /api/v1/sessions``
* ``asr_model_info.json`` / ``tts_model_info.json`` -- actual inference devices
* ``compose_ps.txt``        -- container state
* ``logs/<service>.log``    -- per-service container logs

Every source is best-effort: an unreachable endpoint is recorded in
``reason.json`` and never stops the rest of the capture.

Usage::

    python3 scripts/collect_benchmark_diagnostics.py \\
        --out-dir results/asr-cpu_tts-gpu/diagnostics --reason "warmup failed"

Stdlib only.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess  # nosec B404
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_KIOSK_URL = "http://localhost:8012"
DEFAULT_ASR_URL = "http://localhost:8010"
DEFAULT_TTS_URL = "http://localhost:8011"
# Maximum the endpoint serves (main.py clamps n to 20).
RECENT_TRACES = 20
HTTP_TIMEOUT_SECONDS = 10.0
COMMAND_TIMEOUT_SECONDS = 60
LOG_TAIL_LINES = 5000

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch_json(url: str, timeout: float = HTTP_TIMEOUT_SECONDS) -> object:
    """GET ``url`` and decode its JSON body, bypassing any proxy.

    Args:
        url: Absolute URL.
        timeout: Socket timeout in seconds.

    Returns:
        The decoded JSON document.
    """
    with _NO_PROXY.open(url, timeout=timeout) as resp:  # nosec B310
        return json.loads(resp.read().decode("utf-8"))


# Compose service names; anything else (a path, a warning word) is never used
# to build a log file name.
_SERVICE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def run_command(
    cmd: list[str], cwd: str | None = None, *, stdout_only: bool = False
) -> str:
    """Run ``cmd`` and return its output, raising if it exits non-zero.

    Args:
        cmd: Argument vector (no shell).
        cwd: Working directory.
        stdout_only: Return only stdout. Use it whenever the output is
            parsed, so warnings on stderr are never mistaken for data.

    Returns:
        stdout, or combined stdout/stderr when ``stdout_only`` is false.

    Raises:
        OSError, subprocess.SubprocessError: The command could not run or
            exited non-zero (``CalledProcessError``), so callers record the
            failure instead of treating an error message as output.
    """
    proc = subprocess.run(  # nosec B603
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
    )
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(
            proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr
        )
    return proc.stdout if stdout_only else proc.stdout + proc.stderr


def _compose_cmd(compose_file: str) -> list[str]:
    # Both optional profiles, so identity/queue containers are captured when
    # they were started and silently absent otherwise.
    return [
        "docker", "compose", "-f", compose_file,
        "--profile", "identity", "--profile", "queue",
    ]


def collect(
    out_dir: Path,
    reason: str,
    kiosk_url: str = DEFAULT_KIOSK_URL,
    asr_url: str = DEFAULT_ASR_URL,
    tts_url: str = DEFAULT_TTS_URL,
    compose_file: str = "docker-compose.yml",
    app_dir: str | None = None,
) -> dict:
    """Capture every diagnostic source into ``out_dir``.

    Args:
        out_dir: Destination directory; created if missing.
        reason: Why the run failed.
        kiosk_url: kiosk-core base URL.
        asr_url: audio-analyzer base URL.
        tts_url: text-to-speech base URL.
        compose_file: Compose file, relative to ``app_dir``.
        app_dir: Directory to run ``docker compose`` from.

    Returns:
        The summary written to ``reason.json``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    captured: list[str] = []
    errors: dict[str, str] = {}

    http_sources = {
        "pipeline_recent.json": f"{kiosk_url}/api/v1/pipeline/recent?n={RECENT_TRACES}",
        "sessions.json": f"{kiosk_url}/api/v1/sessions",
        "asr_model_info.json": f"{asr_url}/v1/model-info",
        "tts_model_info.json": f"{tts_url}/v1/model-info",
    }
    for name, url in http_sources.items():
        try:
            payload = fetch_json(url)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            errors[name] = f"{url}: {exc}"
            continue
        (out_dir / name).write_text(json.dumps(payload, indent=2) + "\n")
        captured.append(name)

    compose = _compose_cmd(compose_file)
    try:
        (out_dir / "compose_ps.txt").write_text(
            run_command(compose + ["ps", "-a"], cwd=app_dir)
        )
        captured.append("compose_ps.txt")
        services = run_command(
            compose + ["ps", "-a", "--services"], cwd=app_dir, stdout_only=True
        ).split()
    except (OSError, subprocess.SubprocessError) as exc:
        errors["compose_ps.txt"] = str(exc)
        services = []

    logs_dir = out_dir / "logs"
    for service in services:
        name = f"logs/{service}.log"
        if not _SERVICE_NAME_RE.fullmatch(service):
            errors[name] = f"skipped: {service!r} is not a compose service name"
            continue
        try:
            text = run_command(
                compose + ["logs", "--no-color", "--timestamps",
                           "--tail", str(LOG_TAIL_LINES), service],
                cwd=app_dir,
            )
            logs_dir.mkdir(exist_ok=True)
            (logs_dir / f"{service}.log").write_text(text)
        except (OSError, subprocess.SubprocessError) as exc:
            errors[name] = str(exc)
            continue
        captured.append(name)

    summary = {
        "reason": reason,
        "collected_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "captured": captured,
        "errors": errors,
    }
    (out_dir / "reason.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    """CLI entry point. Always exits 0: diagnostics must not mask the failure."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reason", default="unspecified")
    ap.add_argument(
        "--kiosk-url",
        default=os.environ.get("SMART_KIOSK_DIAG_KIOSK_URL", DEFAULT_KIOSK_URL),
    )
    ap.add_argument(
        "--asr-url",
        default=os.environ.get("SMART_KIOSK_DIAG_ASR_URL", DEFAULT_ASR_URL),
    )
    ap.add_argument(
        "--tts-url",
        default=os.environ.get("SMART_KIOSK_DIAG_TTS_URL", DEFAULT_TTS_URL),
    )
    ap.add_argument(
        "--compose-file",
        default=os.environ.get("COMPOSE_FILE", "docker-compose.yml"),
    )
    args = ap.parse_args()

    summary = collect(
        Path(args.out_dir),
        args.reason,
        kiosk_url=args.kiosk_url.rstrip("/"),
        asr_url=args.asr_url.rstrip("/"),
        tts_url=args.tts_url.rstrip("/"),
        compose_file=args.compose_file,
    )
    print(
        f"Diagnostics written to {args.out_dir}: "
        f"{len(summary['captured'])} captured, {len(summary['errors'])} failed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
