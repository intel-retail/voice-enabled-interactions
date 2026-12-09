"""Tests for the benchmark pre-flight / provenance / diagnostics scripts.

Covers the VEI benchmark follow-ups:
* SpeechT5-on-GPU is rejected as a known-bad matrix cell unless explicitly
  allowed (validate_device_profile.py).
* The run manifest flags a checkout that does not match the release images
  (write_run_manifest.py), can be marked failed, and records image digests
  (finish_run_manifest.py).
* Failure diagnostics are best-effort per source (collect_benchmark_diagnostics.py).
"""
import importlib.util
import json
import subprocess
import sys
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(_SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validate_device_profile = _load("validate_device_profile")
write_run_manifest = _load("write_run_manifest")
finish_run_manifest = _load("finish_run_manifest")
collect_diag = _load("collect_benchmark_diagnostics")

_SPEECHT5 = {
    "PROFILE_NAME": "p",
    "ASR_DEVICE": "CPU",
    "ASR_MODEL": "whisper-base",
    "TTS_MODEL": "microsoft/speecht5_tts",
    "TTS_RUNTIME": "openvino",
    "TTS_DTYPE": "fp16",
    "TTS_SPEAKER": "Ryan",
    "TTS_MODEL_VARIANT": "default",
    "QUEUE": "false",
}


def _rules(messages):
    return {m.split("]")[0].lstrip("[") for m in messages}


class TestSpeechT5OnGpuIsKnownBad:
    def test_rejected_by_default(self, monkeypatch):
        monkeypatch.delenv("ALLOW_KNOWN_BAD_PROFILE", raising=False)
        rep = validate_device_profile.validate(
            {**_SPEECHT5, "TTS_DEVICE": "GPU"}, check_hardware=False
        )
        assert "tts-gpu-speecht5" in _rules(rep.errors)

    def test_override_downgrades_to_warning(self, monkeypatch):
        monkeypatch.setenv("ALLOW_KNOWN_BAD_PROFILE", "true")
        rep = validate_device_profile.validate(
            {**_SPEECHT5, "TTS_DEVICE": "GPU"}, check_hardware=False
        )
        assert rep.ok
        assert "tts-gpu-speecht5" in _rules(rep.warnings)

    @pytest.mark.parametrize("device", ["CPU", "NPU"])
    def test_other_devices_unaffected(self, monkeypatch, device):
        monkeypatch.delenv("ALLOW_KNOWN_BAD_PROFILE", raising=False)
        rep = validate_device_profile.validate(
            {**_SPEECHT5, "TTS_DEVICE": device}, check_hardware=False
        )
        assert "tts-gpu-speecht5" not in _rules(rep.errors + rep.warnings)


class TestSourceMatchesRelease:
    check = staticmethod(write_run_manifest.check_source_matches_release)

    def test_unversioned_tag_makes_no_claim(self):
        assert self.check("latest", [], [])["matches"] is None

    def test_rc_tag_matches_release_branch(self):
        result = self.check("2026.3.0-rc3", ["origin/release-2026.3.0", "main"], [])
        assert result["matches"] is True
        assert result["expected"] == "release-2026.3.0"

    def test_rc_tag_matches_git_tag_at_head(self):
        assert self.check("2026.3.0-rc3", [], ["v2026.3.0-rc3"])["matches"] is True

    def test_main_checkout_under_release_images_is_flagged(self):
        result = self.check("2026.3.0-rc3", ["main", "origin/main"], [])
        assert result["matches"] is False
        assert "plugins" in result["detail"]

    def test_other_release_branch_does_not_match(self):
        assert self.check("2026.3.0-rc3", ["origin/release-2026.2.0"], [])["matches"] is False


class TestFinishRunManifest:
    def _manifest(self, tmp_path, **run):
        (tmp_path / "run_manifest.json").write_text(
            json.dumps({"run": {"status": "started", **run}})
        )

    def _read(self, tmp_path):
        return json.loads((tmp_path / "run_manifest.json").read_text())

    def test_failed_status_points_at_diagnostics(self, tmp_path):
        self._manifest(tmp_path)
        (tmp_path / "diagnostics").mkdir()
        finish_run_manifest.finish(str(tmp_path), status="failed")
        run = self._read(tmp_path)["run"]
        assert run["status"] == "failed"
        assert run["diagnostics_dir"] == str(tmp_path / "diagnostics")
        assert run["finished_at"]

    def test_images_are_recorded_with_the_runs_release_tag(self, tmp_path):
        self._manifest(tmp_path, release_tag="2026.3.0-rc3")
        inspected = {"Id": "sha256:abc", "RepoDigests": ["intel/tts@sha256:abc"]}

        def fake_run(cmd, env=None):
            if "config" in cmd:
                assert env["RELEASE_TAG"] == "2026.3.0-rc3"
                return "intel/tts:2026.3.0-rc3\nbusybox\n"
            if "busybox" in cmd:
                return ""
            return json.dumps(inspected)

        with patch.object(finish_run_manifest, "_run", side_effect=fake_run):
            finish_run_manifest.finish(str(tmp_path), compose_file="dc.yml")
        images = self._read(tmp_path)["images"]
        assert images["intel/tts:2026.3.0-rc3"] == {
            "id": "sha256:abc", "repo_digests": ["intel/tts@sha256:abc"],
        }
        assert images["busybox"] == {"id": None, "repo_digests": []}

    def test_private_registry_resolves_private_images(self, tmp_path):
        self._manifest(tmp_path, release_tag="2026.3.0")
        seen = {}

        def fake_run(cmd, env=None):
            if "config" in cmd:
                seen["registry"] = env.get("REGISTRY_REPO")
                return f"{env['REGISTRY_REPO']}/kiosk-core:2026.3.0\n"
            return json.dumps({"Id": "sha256:p", "RepoDigests": []})

        with patch.object(finish_run_manifest, "_run", side_effect=fake_run):
            finish_run_manifest.finish(
                str(tmp_path), compose_file="dc.yml",
                registry_repo="registry.example.com/team",
            )
        assert seen["registry"] == "registry.example.com/team"
        assert list(self._read(tmp_path)["images"]) == [
            "registry.example.com/team/kiosk-core:2026.3.0"
        ]


class TestCollectDiagnostics:
    def test_unreachable_sources_are_recorded_not_fatal(self, tmp_path):
        def fake_fetch(url, timeout=None):
            if "pipeline/recent" in url:
                return {"traces": [{"tts": {"ms": 100960}}]}
            raise urllib.error.URLError("connection refused")

        def fake_cmd(cmd, cwd=None, stdout_only=False):
            if "--services" in cmd:
                return "kiosk-core\ntext-to-speech\n"
            return f"output of {cmd[-1]}"

        with patch.object(collect_diag, "fetch_json", side_effect=fake_fetch), \
                patch.object(collect_diag, "run_command", side_effect=fake_cmd):
            summary = collect_diag.collect(tmp_path / "diag", "warmup failed")

        out = tmp_path / "diag"
        assert json.loads((out / "pipeline_recent.json").read_text())["traces"]
        assert (out / "logs" / "text-to-speech.log").read_text() == "output of text-to-speech"
        assert set(summary["errors"]) == {
            "sessions.json", "asr_model_info.json", "tts_model_info.json",
        }
        reason = json.loads((out / "reason.json").read_text())
        assert reason["reason"] == "warmup failed"
        assert "logs/kiosk-core.log" in reason["captured"]

    def test_failed_service_listing_is_an_error_not_service_names(self, tmp_path):
        """A compose error must not become log file names; reason.json still lands."""
        def fake_run(cmd, **kwargs):
            if "--services" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Cannot connect to /var/run/docker.sock\n"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="NAME\n", stderr="")

        with patch.object(collect_diag, "fetch_json", side_effect=urllib.error.URLError("x")), \
                patch.object(collect_diag.subprocess, "run", side_effect=fake_run):
            summary = collect_diag.collect(tmp_path / "diag", "run failed")

        out = tmp_path / "diag"
        assert not (out / "logs").exists()
        assert "compose_ps.txt" in summary["errors"]
        assert json.loads((out / "reason.json").read_text())["reason"] == "run failed"

    def test_service_list_ignores_stderr_and_non_service_tokens(self, tmp_path):
        def fake_run(cmd, **kwargs):
            if "--services" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="kiosk-core\n../../etc\n",
                    stderr="WARN[0000] /path/to/docker-compose.yml: version is obsolete\n",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="log line\n", stderr="")

        with patch.object(collect_diag, "fetch_json", side_effect=urllib.error.URLError("x")), \
                patch.object(collect_diag.subprocess, "run", side_effect=fake_run):
            summary = collect_diag.collect(tmp_path / "diag", "run failed")

        logs = sorted(p.name for p in (tmp_path / "diag" / "logs").iterdir())
        assert logs == ["kiosk-core.log"]
        assert "logs/../../etc.log" in summary["errors"]
