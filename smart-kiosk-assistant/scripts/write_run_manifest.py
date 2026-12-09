#!/usr/bin/env python3
"""Write a benchmark run manifest capturing exactly what produced a result set.

A latency number found months later is only useful if it can be traced back to
the configuration that produced it: which devices, which models, which image
tag, which commit, on what hardware. ``make benchmark`` calls this before the
measured runs so every ``results/<profile>/`` directory is self-describing.

It builds on ``validate_device_profile.py --json`` (reusing its profile
resolution, device summary and host detection rather than re-deriving them) and
adds run/VCS/host facts on top.

Usage::

    python3 scripts/write_run_manifest.py --results-dir results/asr-npu_tts-cpu \
        --profile asr-npu_tts-cpu --release-tag 2026.1.0 --v2v-runs 3

Stdlib only.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from validate_device_profile import (  # noqa: E402
    detect_gpu,
    detect_npu,
    resolve_profile,
    validate,
    _dev,
    _stack_dev,
)


def _sh(cmd: str) -> str:
    """Run a shell command, returning stripped stdout or "" on any failure."""
    try:
        return subprocess.check_output(
            cmd, shell=True, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def check_source_matches_release(
    release_tag: str,
    branches_containing_head: list[str],
    tags_at_head: list[str],
) -> dict:
    """Decide whether the checkout is the source the release images came from.

    Images carry no source-revision label, so this is a ref-based check: a
    versioned ``RELEASE_TAG`` (``2026.3.0-rc3``) is expected to run from a
    checkout reachable from ``release-2026.3.0`` or tagged with that version.
    It matters because the stack is not image-only: rag-service mounts
    ``./plugins`` from the checkout, so a main checkout under rc3 images runs
    pre-release agent plugins.

    Args:
        release_tag: Image tag the stack runs at.
        branches_containing_head: Local/remote branch names containing HEAD.
        tags_at_head: Tags pointing at HEAD.

    Returns:
        ``{"release_tag", "expected", "matches", "detail"}`` where ``matches``
        is None when the tag makes no claim about the source (empty/latest).
    """
    tag = release_tag.strip()
    if not tag or tag == "latest":
        return {"release_tag": tag, "expected": None, "matches": None,
                "detail": "unversioned image tag; no source expectation"}
    base = re.sub(r"-rc\d+$", "", tag)
    expected = f"release-{base}"
    on_branch = any(
        b.split("/")[-1] == expected for b in branches_containing_head
    )
    on_tag = any(t.lstrip("v") in (tag, base) for t in tags_at_head)
    matches = on_branch or on_tag
    detail = (
        f"HEAD is on {expected} or tagged {tag}" if matches else
        f"RELEASE_TAG={tag} but HEAD is not reachable from {expected} and "
        f"not tagged {tag}; mounted sources (e.g. rag-service ./plugins) may "
        f"not match the images"
    )
    return {"release_tag": tag, "expected": expected, "matches": matches,
            "detail": detail}


def build_manifest(
    profile: str | None,
    release_tag: str,
    v2v_runs: str,
    v2v_warmup_runs: str,
    queue_enabled: str,
    results_dir: str,
    metrics_dir: str,
    forced_off: bool = True,
) -> dict:
    """Assemble the manifest dictionary.

    Args:
        profile: Profile name, or None/"" when running off the bare ``.env``.
        release_tag: Image tag the stack runs at.
        v2v_runs: Measured run count.
        v2v_warmup_runs: Discarded warm-up run count.
        queue_enabled: Whether queue-service was *requested*.
        results_dir: Destination results directory.
        metrics_dir: Hardware counter directory.
        forced_off: True when the V2V orchestrator will override queue-service
            and diarization to off regardless of what was requested, which is
            what ``make benchmark`` always does. The manifest then records the
            effective values, with the requested ones kept alongside.

    Returns:
        A JSON-serialisable manifest.
    """
    source, env = resolve_profile(profile or None, None)
    rep = validate(env, check_hardware=True)

    stack_dev = _stack_dev(env)
    asr_dev = _dev(env, "ASR_DEVICE", stack_dev)
    return {
        "profile": env.get("PROFILE_NAME", "") or (profile or ""),
        "profile_source": source,
        "valid": rep.ok,
        "validation_errors": rep.errors,
        "validation_warnings": rep.warnings,
        "devices": {
            "asr": asr_dev,
            "asr_preview": _dev(env, "ASR_PREVIEW_DEVICE", asr_dev),
            "tts": _dev(env, "TTS_DEVICE", "CPU"),
            "llm": _dev(env, "TARGET_DEVICE", "GPU"),
            "diarization": _dev(env, "DIARIZATION_DEVICE", "CPU"),
            "rag_embedding": _dev(env, "RAG_EMBEDDING_DEVICE", stack_dev),
            "rag_reranker": _dev(env, "RAG_RERANKER_DEVICE", stack_dev),
        },
        "models": {
            "asr": env.get("ASR_MODEL", "distil-whisper/distil-small.en"),
            "tts": env.get("TTS_MODEL", "kokoro"),
            "tts_runtime": env.get("TTS_RUNTIME", "kokoro"),
            "tts_dtype": env.get("TTS_DTYPE", "int8"),
            "tts_speaker": env.get("TTS_SPEAKER", "af_heart"),
            "llm": env.get("OVMS_MODEL_NAME", "OpenVINO/Qwen3-4B-int8-ov"),
        },
        "run": {
            "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "release_tag": release_tag,
            "v2v_runs": v2v_runs,
            "v2v_warmup_runs": v2v_warmup_runs,
            # What actually ran, not what was asked for. The V2V orchestrator
            # (benchmark_smart_kiosk_v2v.py) unconditionally sets
            # KIOSK_CORE_QUEUE_SERVICE_ENABLED and KIOSK_CORE_DIARIZATION_ENABLED
            # to false before bringing the stack up, because queue-service alone
            # costs ~650-750% CPU and would distort the latency figures. A
            # manifest that echoed the requested values would describe a stack
            # that never existed.
            "queue_enabled": "false" if forced_off else queue_enabled,
            "diarization_enabled": (
                "false" if forced_off
                else env.get("KIOSK_CORE_DIARIZATION_ENABLED", "false")
            ),
            "queue_enabled_requested": queue_enabled,
            "diarization_enabled_requested": env.get(
                "KIOSK_CORE_DIARIZATION_ENABLED", "false"
            ),
            "forced_off_by_orchestrator": (
                ["queue_service", "rtsp_streamer", "diarization"]
                if forced_off else []
            ),
            # Flipped to "completed" by scripts/finish_run_manifest.py once the
            # measured runs finish. A manifest still reading "started" means the
            # run died partway, so any result files sitting next to it are left
            # over from an earlier run and do not belong to this timestamp.
            "status": "started",
            "results_dir": results_dir,
            "metrics_dir": metrics_dir,
        },
        "vcs": {
            "git_sha": _sh("git rev-parse --short HEAD"),
            "git_sha_full": _sh("git rev-parse HEAD"),
            "git_describe": _sh("git describe --tags --always --dirty"),
            "source_matches_release": check_source_matches_release(
                release_tag,
                _sh(
                    "git branch -a --contains HEAD --format='%(refname:short)'"
                ).split(),
                _sh("git tag --points-at HEAD").split(),
            ),
            "git_branch": _sh("git rev-parse --abbrev-ref HEAD"),
            "git_dirty": bool(_sh("git status --porcelain")),
        },
        "host": {
            "kernel": _sh("uname -r"),
            "cpu_model": _sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-"),
            "cpu_cores": _sh("nproc"),
            "gpu": detect_gpu()[1],
            "npu": detect_npu()[1],
        },
    }


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--metrics-dir", default="")
    ap.add_argument("--profile", default="")
    ap.add_argument("--release-tag", default="")
    ap.add_argument("--v2v-runs", default="")
    ap.add_argument("--v2v-warmup-runs", default="")
    ap.add_argument("--queue-enabled", default="")
    ap.add_argument(
        "--no-forced-off",
        action="store_true",
        help=(
            "Record the requested queue/diarization values as-is. Only correct "
            "when the stack is NOT brought up by benchmark_smart_kiosk_v2v.py, "
            "which always forces both off."
        ),
    )
    args = ap.parse_args()

    manifest = build_manifest(
        profile=args.profile,
        release_tag=args.release_tag,
        v2v_runs=args.v2v_runs,
        v2v_warmup_runs=args.v2v_warmup_runs,
        queue_enabled=args.queue_enabled,
        results_dir=args.results_dir,
        metrics_dir=args.metrics_dir,
        forced_off=not args.no_forced_off,
    )

    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    # diagnostics/ describes one failed run; never let it outlive that run.
    shutil.rmtree(out / "diagnostics", ignore_errors=True)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {out / 'run_manifest.json'}")
    source = manifest["vcs"]["source_matches_release"]
    if source["matches"] is False:
        print(f"WARNING: {source['detail']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
