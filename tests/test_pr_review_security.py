"""Regression tests for the AgentRun patch-upload security boundary."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "pr-review.yml"
SCAN_SCRIPT = ROOT / "scripts" / "scan-patch-secrets.sh"
SECRET_KEY = "".join(("PASS", "WORD"))
SYNTHETIC_SECRET = "".join(("correct-horse-", "battery-staple-", "12345"))


class WorkflowSecurityTests(unittest.TestCase):
    def test_both_patches_are_scanned_before_upload(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        upload = text.index("agentrun files create")
        full_scan = text.index("bash /tmp/scan-patch-secrets.sh /tmp/changes.full.patch")
        filtered_scan = text.index("bash /tmp/scan-patch-secrets.sh /tmp/changes.patch")
        self.assertLess(full_scan, upload)
        self.assertLess(filtered_scan, upload)

    def test_scanner_runs_from_base_revision_without_credentials(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        # The scanner must come from the trusted base revision, never the PR
        # checkout, and the credential-bearing env vars must not reach it.
        self.assertIn('git show "${BASE_SHA}:scripts/scan-patch-secrets.sh"', text)
        self.assertIn("env -u AGENTRUN_API_KEY -u GH_TOKEN bash /tmp/scan-patch-secrets.sh", text)

    def test_agentrun_payload_excludes_pr_title(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertNotIn("--arg pr_title", text)
        self.assertNotIn("PR title (untrusted)", text)

    def test_workflow_does_not_use_partial_regex_redaction(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertNotIn("redact_block", text)
        self.assertNotIn("re.sub", text)

    def test_betterleaks_is_pinned_and_verified(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn('BETTERLEAKS_VERSION: "1.10.0"', text)
        self.assertIn("9d9ad503cd5d80d18a939352266c3fcca52f10da9b83cd5cfe646989b13940fe", text)
        self.assertIn("sha256sum -c", text)

    def test_scanner_metadata_is_excluded_from_both_patches(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertGreaterEqual(text.count(":(exclude,glob).betterleaksignore"), 2)

    def test_workflow_supplies_empty_scanner_ignore_env(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn('BETTERLEAKS_IGNORE_FILE: ""', text)

    def test_local_graphify_cache_has_no_unscoped_ignore_entry(self) -> None:
        text = (ROOT / ".betterleaksignore").read_text(encoding="utf-8")
        cache_entries = [
            line for line in text.splitlines() if "graphify-out/cache/stat-index.json" in line
        ]
        self.assertEqual(
            cache_entries,
            [
                "78a7185eda725476839e5f79de253ed45926fa8f:"
                "graphify-out/cache/stat-index.json:generic-api-key:1"
            ],
        )


requires_betterleaks = unittest.skipUnless(shutil.which("betterleaks"), "betterleaks is not installed")


@unittest.skipUnless(
    sys.platform.startswith("linux"),
    "the patch-scan boundary targets the ubuntu CI runner; other platforms' bash differs",
)
class PatchScanTests(unittest.TestCase):
    def run_scan(
        self,
        patch_text: str,
        *,
        scanner: str | None = None,
        env_overrides: dict[str, str] | None = None,
        cwd: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            patch = root / "changes.patch"
            patch.write_text(patch_text, encoding="utf-8")
            ignore = root / "empty-betterleaksignore"
            ignore.write_text("", encoding="utf-8")
            env = os.environ.copy()
            env["BETTERLEAKS_BIN"] = scanner or shutil.which("betterleaks") or "betterleaks"
            env["BETTERLEAKS_IGNORE_FILE"] = str(ignore)
            if env_overrides:
                env.update(env_overrides)
            return subprocess.run(
                ["bash", str(SCAN_SCRIPT), str(patch)],
                env=env,
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
            )

    @requires_betterleaks
    def test_clean_patch_is_allowed(self) -> None:
        result = self.run_scan(
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "-old text\n"
            "+new text\n"
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @requires_betterleaks
    def test_added_credential_in_ordinary_config_is_blocked(self) -> None:
        result = self.run_scan(
            "diff --git a/config/settings.py b/config/settings.py\n"
            "--- a/config/settings.py\n"
            "+++ b/config/settings.py\n"
            "@@ -0,0 +1 @@\n"
            f"+{SECRET_KEY}={SYNTHETIC_SECRET}\n"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("upload blocked", result.stderr)
        self.assertNotIn(SYNTHETIC_SECRET, result.stdout + result.stderr)

    @requires_betterleaks
    def test_deleted_credential_is_blocked_without_leaking_it(self) -> None:
        result = self.run_scan(
            "diff --git a/config/settings.py b/config/settings.py\n"
            "--- a/config/settings.py\n"
            "+++ b/config/settings.py\n"
            "@@ -1 +0,0 @@\n"
            f"-{SECRET_KEY}={SYNTHETIC_SECRET}\n"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("upload blocked", result.stderr)
        self.assertNotIn(SYNTHETIC_SECRET, result.stdout + result.stderr)

    @requires_betterleaks
    def test_inline_allow_comments_do_not_bypass_scan(self) -> None:
        for marker in ("betterleaks:allow", "gitleaks:allow"):
            with self.subTest(marker=marker):
                result = self.run_scan(
                    "diff --git a/config/settings.py b/config/settings.py\n"
                    "--- a/config/settings.py\n"
                    "+++ b/config/settings.py\n"
                    "@@ -0,0 +1 @@\n"
                    f"+{SECRET_KEY}={SYNTHETIC_SECRET} # {marker}\n"
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("upload blocked", result.stderr)
                self.assertNotIn(SYNTHETIC_SECRET, result.stdout + result.stderr)

    @requires_betterleaks
    def test_default_temp_ignore_is_used_and_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            patch = root / "changes.patch"
            patch.write_text(
                "diff --git a/config.py b/config.py\n"
                "--- a/config.py\n"
                "+++ b/config.py\n"
                "@@ -0,0 +1 @@\n"
                f"+{SECRET_KEY}={SYNTHETIC_SECRET}\n",
                encoding="utf-8",
            )
            (root / ".betterleaksignore").write_text(":generic-password:5\n", encoding="utf-8")
            scanner_tmp = root / "scanner-tmp"
            scanner_tmp.mkdir()
            env = os.environ.copy()
            env["BETTERLEAKS_BIN"] = shutil.which("betterleaks") or "betterleaks"
            env.pop("BETTERLEAKS_IGNORE_FILE", None)
            env["TMPDIR"] = str(scanner_tmp)
            result = subprocess.run(
                ["bash", str(SCAN_SCRIPT), str(patch)],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("upload blocked", result.stderr)
            self.assertEqual(list(scanner_tmp.iterdir()), [])

    @requires_betterleaks
    def test_environment_config_cannot_disable_scan(self) -> None:
        patch_text = (
            "diff --git a/config.py b/config.py\n"
            "--- a/config.py\n"
            "+++ b/config.py\n"
            "@@ -0,0 +1 @@\n"
            f"+{SECRET_KEY}={SYNTHETIC_SECRET}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_config = root / "empty-config.toml"
            empty_config.write_text("", encoding="utf-8")
            allow_all_toml = "[allowlist]\nregexes = ['''.*''']\n"
            allow_all_config = root / "allow-all.toml"
            allow_all_config.write_text(allow_all_toml, encoding="utf-8")
            malicious_ignore = root / "malicious-ignore"
            malicious_ignore.write_text(":generic-password:5\n", encoding="utf-8")
            for variable, value in (
                ("BETTERLEAKS_CONFIG", str(empty_config)),
                ("BETTERLEAKS_CONFIG", str(allow_all_config)),
                ("BETTERLEAKS_CONFIG_TOML", allow_all_toml),
                ("GITLEAKS_CONFIG", str(allow_all_config)),
                ("GITLEAKS_CONFIG_TOML", allow_all_toml),
                ("GITLEAKS_IGNORE_PATH", str(malicious_ignore)),
            ):
                with self.subTest(variable=variable):
                    result = self.run_scan(patch_text, env_overrides={variable: value})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("upload blocked", result.stderr)
                    self.assertNotIn(SYNTHETIC_SECRET, result.stdout + result.stderr)

    @requires_betterleaks
    def test_poisoned_config_files_are_ignored(self) -> None:
        patch_text = (
            "diff --git a/config.py b/config.py\n"
            "--- a/config.py\n"
            "+++ b/config.py\n"
            "@@ -0,0 +1 @@\n"
            f"+{SECRET_KEY}={SYNTHETIC_SECRET}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poisoned_toml = "[allowlist]\nregexes = ['''.*''']\n"
            for filename in (".betterleaks.toml", ".gitleaks.toml"):
                (root / filename).write_text(poisoned_toml, encoding="utf-8")
            result = self.run_scan(
                patch_text,
                cwd=root,
                env_overrides={"HOME": str(root), "XDG_CONFIG_HOME": str(root)},
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("upload blocked", result.stderr)
        self.assertNotIn(SYNTHETIC_SECRET, result.stdout + result.stderr)

    @requires_betterleaks
    def test_relative_scanner_path_is_resolved_before_changing_directory(self) -> None:
        clean_patch = (
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "-old text\n"
            "+new text\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            scanner = bin_dir / "betterleaks"
            scanner.symlink_to(shutil.which("betterleaks") or "betterleaks")
            result = self.run_scan(clean_patch, scanner="./bin/betterleaks", cwd=root)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_scanner_failure_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "missing-betterleaks")
            result = self.run_scan("clean patch\n", scanner=missing)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("upload blocked", result.stderr)


if __name__ == "__main__":
    unittest.main()
