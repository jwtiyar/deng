import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from server.app import create_app
from server.core import DengCore


ORIGIN = "http://127.0.0.1:8765"
HEADERS = {"Origin": ORIGIN, "X-Deng-Client": "deng-web"}


class FakeRecorder:
    def __init__(self):
        self.start_calls = 0
        self.started = False

    def start(self, *, on_level):
        self.start_calls += 1
        self.started = True
        on_level(0.2)

    def stop(self):
        self.started = False
        return np.zeros(16_000 * 4, dtype=np.float32)


class FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return [SimpleNamespace(text=" race transcript ")], None


class RaceConfirmer:
    def __init__(self, core, during_confirmation):
        self.core = core
        self.during_confirmation = during_confirmation
        self.actions = []

    def confirm(self, action):
        self.actions.append(action)
        self.during_confirmation()
        return True


class ConsentRaceTests(unittest.TestCase):
    def make_client(self, confirmer):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        static = Path(temp.name)
        (static / "index.html").write_text(
            "<!doctype html><html><head nonce=\"__DENG_CSP_NONCE__\"></head><body>Deng</body></html>",
            encoding="utf-8",
        )
        self.recorder = FakeRecorder()
        self.model = FakeModel()
        self.copied = []
        self.core = DengCore(
            model=self.model,
            model_name="ct2-ckb-test",
            recorder=self.recorder,
            player=lambda audio, rate: None,
            copier=lambda text: self.copied.append(text),
        )
        self.addCleanup(self.core.close)
        app = create_app(
            self.core,
            static,
            session_secret="test-secret",
            confirmer=confirmer,
        )
        client = TestClient(app, base_url=ORIGIN, raise_server_exceptions=False)
        self.addCleanup(client.close)
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        return client

    def test_stop_approval_cannot_start_recording_after_a_purge(self):
        holder = {}

        def purge_during_dialog():
            holder["core"].purge_private()

        confirmer = RaceConfirmer(None, purge_during_dialog)
        client = self.make_client(confirmer)
        holder["core"] = self.core
        confirmer.core = self.core
        self.core.toggle_record()
        self.assertEqual(self.recorder.start_calls, 1)

        response = client.post("/api/record", json={}, headers=HEADERS)

        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.core.status()["state"], "idle")
        self.assertEqual(self.recorder.start_calls, 1)
        self.assertEqual(self.model.calls, [])
        self.assertIn("Stop recording", confirmer.actions[0])

    def test_start_approval_cannot_stop_and_transcribe_a_new_take(self):
        holder = {}

        def start_during_dialog():
            holder["core"].toggle_record()

        confirmer = RaceConfirmer(None, start_during_dialog)
        client = self.make_client(confirmer)
        holder["core"] = self.core
        confirmer.core = self.core

        response = client.post("/api/record", json={}, headers=HEADERS)

        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.core.status()["state"], "recording")
        self.assertEqual(self.recorder.start_calls, 1)
        time.sleep(0.05)
        self.assertEqual(self.model.calls, [])
        self.assertEqual(self.copied, [])
        self.assertIn("Start microphone", confirmer.actions[0])


if __name__ == "__main__":
    unittest.main()
