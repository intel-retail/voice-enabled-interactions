"""Mark a run manifest as completed or failed and record the images used.

Written as a separate step rather than folded into ``write_run_manifest.py``
because the manifest has to exist *before* the measured runs start -- it
records the configuration the stack was brought up with -- while the fact
that the run finished is only known afterwards.

Without this, a benchmark that dies partway leaves a fresh manifest
timestamp sitting next to whatever result files the *previous* run left in
the same directory, and the two read as if they belong together (PR #112
review, item 16).

``--status failed`` is used by ``make benchmark`` when the orchestrator
exits non-zero, so a failed run is labelled as such instead of being left
at "started" (diagnostics are in ``diagnostics/`` beside the manifest).

Either way the image ID and registry digest of every compose image are
recorded under ``images``, so a result can be traced to the exact binaries
that produced it -- a tag like ``2026.3.0-rc3`` can be re-pushed.

Usage::

    python3 scripts/finish_run_manifest.py --results-dir results
    python3 scripts/finish_run_manifest.py --results-dir results --status failed
    python3 scripts/finish_run_manifest.py --results-dir results \
        --compose-file docker-compose.yml --registry-repo myregistry.example.com/team
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess  # nosec B404
import sys
from pathlib import Path

STATUSES = ("completed", "failed")
_COMMAND_TIMEOUT_SECONDS = 60


def _run(cmd: list[str], env: dict[str, str] | None = None) -> str:
    """Run ``cmd`` and return stdout, or "" on any failure."""
    try:
        return subprocess.run(  # nosec B603
            cmd, capture_output=True, text=True, check=True,
            timeout=_COMMAND_TIMEOUT_SECONDS, env=env,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def collect_images(
    compose_file: str, release_tag: str = "", registry_repo: str = ""
) -> dict[str, dict]:
    """Resolve every compose image to its local image ID and repo digests.

    Args:
        compose_file: Compose file to read image references from.
        release_tag: ``RELEASE_TAG`` the stack ran with; exported to compose
            so the references resolve exactly as ``make up`` resolved them.
        registry_repo: ``REGISTRY_REPO`` the stack ran with (the Makefile's
            normalised ``REGISTRY``), so a private-registry run records the
            private images rather than the ``intel/`` defaults.

    Returns:
        ``{image_ref: {"id": ..., "repo_digests": [...]}}``. An image that is
        not present locally maps to ``{"id": None, "repo_digests": []}``.
    """
    env = dict(os.environ)
    if release_tag:
        env["RELEASE_TAG"] = release_tag
    if registry_repo:
        env["REGISTRY_REPO"] = registry_repo
    refs = _run(
        ["docker", "compose", "-f", compose_file,
         "--profile", "identity", "--profile", "queue", "config", "--images"],
        env=env,
    ).split()
    images: dict[str, dict] = {}
    for ref in sorted(set(refs)):
        raw = _run(["docker", "image", "inspect", ref,
                    "--format", "{{json .}}"])
        try:
            info = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            info = {}
        images[ref] = {
            "id": info.get("Id"),
            "repo_digests": info.get("RepoDigests") or [],
        }
    return images


def finish(
    results_dir: str,
    status: str = "completed",
    compose_file: str = "",
    registry_repo: str = "",
) -> int:
    """Set ``run.status``, stamp the finish time and record image digests.

    Args:
        results_dir: Directory holding ``run_manifest.json``.
        status: ``completed`` or ``failed``.
        compose_file: Compose file whose images are recorded; skipped when
            empty.
        registry_repo: ``REGISTRY_REPO`` used to resolve the image references.

    Returns:
        Process exit code. Always 0 -- a missing or unreadable manifest is
        reported but never fails the benchmark, because the measured runs
        themselves have already succeeded by the time this is called.
    """
    path = Path(results_dir) / "run_manifest.json"
    if not path.exists():
        print(f"No manifest at {path}; nothing to finish.", file=sys.stderr)
        return 0

    try:
        manifest = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read {path}: {exc}", file=sys.stderr)
        return 0

    run = manifest.setdefault("run", {})
    run["status"] = status
    run["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if status == "failed":
        diag = Path(results_dir) / "diagnostics"
        run["diagnostics_dir"] = str(diag) if diag.is_dir() else None
    if compose_file:
        manifest["images"] = collect_images(
            compose_file, run.get("release_tag", ""), registry_repo
        )
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Marked {path} {status}")
    return 0


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--status", choices=STATUSES, default="completed")
    ap.add_argument(
        "--compose-file",
        default="",
        help="Record the image ID/digest of every image in this compose file",
    )
    ap.add_argument(
        "--registry-repo",
        default="",
        help="REGISTRY_REPO the stack ran with (make passes its normalised REGISTRY)",
    )
    args = ap.parse_args()
    return finish(
        args.results_dir, args.status, args.compose_file, args.registry_repo
    )


if __name__ == "__main__":
    sys.exit(main())
