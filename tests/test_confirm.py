import os
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from server.confirm import DenyConfirmer, ZenityConfirmer


class FakeRunner:
    def __init__(self, returncode=0, error=None):
        self.returncode = returncode
        self.error = error
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return SimpleNamespace(returncode=self.returncode)


class ConfirmerTests(unittest.TestCase):
    def test_default_confirmer_denies(self):
        self.assertFalse(DenyConfirmer().confirm("Start microphone recording"))

    def test_zenity_uses_fixed_argument_list_and_sanitized_environment(self):
        runner = FakeRunner(returncode=0)
        confirmer = ZenityConfirmer(
            executable="/usr/bin/zenity",
            runner=runner,
            timeout_s=3,
        )
        with patch.dict(
            os.environ,
            {
                "LD_LIBRARY_PATH": "/untrusted/libs",
                "LD_PRELOAD": "/untrusted/preload.so",
                "LD_AUDIT": "/untrusted/audit.so",
                "DENG_TEST_SECRET": "not-for-the-child",
            },
        ):
            self.assertTrue(confirmer.confirm("Start microphone recording"))

        args, kwargs = runner.calls[0]
        command = args[0]
        self.assertEqual(command[0], "/usr/bin/zenity")
        self.assertIn("--question", command)
        self.assertIn("--default-cancel", command)
        self.assertIn("--no-markup", command)
        self.assertTrue(any("Start microphone recording" in part for part in command))
        self.assertNotIn("shell", kwargs)
        leaked_keys = [
            key
            for key in (
                "LD_LIBRARY_PATH",
                "LD_PRELOAD",
                "LD_AUDIT",
                "DENG_TEST_SECRET",
            )
            if key in kwargs["env"]
        ]
        self.assertEqual(leaked_keys, [])
        self.assertEqual(kwargs["timeout"], 3)
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stdout"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)

    def test_zenity_denies_cancel_errors_and_timeouts(self):
        for runner in (
            FakeRunner(returncode=1),
            FakeRunner(error=OSError("missing display")),
            FakeRunner(error=subprocess.TimeoutExpired(cmd="zenity", timeout=1)),
        ):
            with self.subTest(runner=runner):
                confirmer = ZenityConfirmer(
                    executable="/usr/bin/zenity",
                    runner=runner,
                    timeout_s=1,
                )
                self.assertFalse(confirmer.confirm("Replay the current audio clip"))


if __name__ == "__main__":
    unittest.main()
