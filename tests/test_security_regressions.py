import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from server.app import create_app
from server.core import CoreActionToken, CoreError
from server.security import SecuritySettings


ORIGIN = "http://127.0.0.1:8765"
MUTATION_HEADERS = {"Origin": ORIGIN, "X-Deng-Client": "deng-web"}
SECRET = "دەنگی نهێنی نباید فاش بێت"


class FakeClock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeConfirmer:
    def __init__(self, allowed):
        self.allowed = allowed
        self.actions = []

    def confirm(self, action):
        self.actions.append(action)
        return self.allowed


class FakeCore:
    def __init__(self):
        self.current = self._idle()
        self.audio_available = False
        self.calls = []
        self.purge_calls = 0

    def _idle(self):
        return {
            "state": "idle",
            "model": "ct2-ckb-test",
            "elapsed_s": 0,
            "level": 0,
            "hotwords": False,
            "raw_prediction": "",
            "take_id": 0,
            "duration_s": None,
            "cpu_seconds": None,
            "copied": False,
            "notice": "Ready",
            "error": "",
        }

    def status(self):
        return dict(self.current)

    def action_token(self):
        return CoreActionToken(0, self.current["state"], self.current["take_id"])

    def toggle_record(self, token=None):
        self.calls.append("record")
        if self.current["state"] == "recording":
            self.current.update(
                state="review",
                raw_prediction=SECRET,
                take_id=1,
                duration_s=4.8,
                notice="Transcript ready to review",
            )
            self.audio_available = True
        else:
            self.current = self._idle()
            self.current["state"] = "recording"
            self.current["notice"] = "Listening…"
            self.audio_available = False
        return self.status()

    def wait_for_transcription(self, timeout_s, token=None):
        self.calls.append(("wait", timeout_s))
        return self.status()

    def consume_transcript(self, token=None):
        self.calls.append("consume")
        result = self.status()
        self.current["raw_prediction"] = ""
        return result

    def replay(self, token=None):
        self.calls.append("replay")
        if not self.audio_available:
            raise CoreError(409, "Record a clip before replaying.")
        return self.status()

    def clear(self, token=None):
        self.calls.append("clear")
        self.purge_private()
        return self.status()

    def purge_private(self):
        self.purge_calls += 1
        self.current = self._idle()
        self.audio_available = False

    def set_hotwords(self, enabled, token=None):
        self.calls.append(("hotwords", enabled))
        self.current["hotwords"] = enabled
        return self.status()


class SecurityRegressionTests(unittest.TestCase):
    def make_app(self, *, allowed=True, settings=None, clock=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        static_dir = Path(temp.name)
        (static_dir / "index.html").write_text(
            "<!doctype html><html><head nonce=\"__DENG_CSP_NONCE__\"></head><body>Deng</body></html>",
            encoding="utf-8",
        )
        core = FakeCore()
        confirmer = FakeConfirmer(allowed)
        app = create_app(
            core,
            static_dir,
            settings=settings,
            session_secret="test-secret",
            clock=clock or time.monotonic,
            confirmer=confirmer,
        )
        return app, core, confirmer, static_dir

    def make_client(self, app):
        client = TestClient(app, base_url=ORIGIN, raise_server_exceptions=False)
        self.addCleanup(client.close)
        return client

    def login(self, client):
        response = client.get("/")
        self.assertEqual(response.status_code, 200, response.text)

    def test_direct_client_cannot_record_or_poll_transcript_without_native_approval(self):
        app, core, confirmer, _ = self.make_app(allowed=False)
        client = self.make_client(app)
        self.login(client)
        core.current.update(state="review", raw_prediction=SECRET, take_id=1)
        core.audio_available = True

        state = client.get("/api/state")
        self.assertEqual(state.status_code, 200)
        self.assertNotIn(SECRET, state.text)
        self.assertNotIn("raw_prediction", state.json())

        response = client.post("/api/record", json={}, headers=MUTATION_HEADERS)
        self.assertEqual(response.status_code, 403)
        self.assertNotIn("record", core.calls)
        self.assertEqual(len(confirmer.actions), 1)

    def test_only_confirmed_stop_response_delivers_transcript_once(self):
        app, core, confirmer, _ = self.make_app(allowed=True)
        client = self.make_client(app)
        self.login(client)

        started = client.post("/api/record", json={}, headers=MUTATION_HEADERS)
        self.assertEqual(started.status_code, 200)
        self.assertNotIn("raw_prediction", started.json())

        stopped = client.post("/api/record", json={}, headers=MUTATION_HEADERS)
        self.assertEqual(stopped.status_code, 200)
        self.assertEqual(stopped.json()["raw_prediction"], SECRET)
        self.assertEqual(core.calls.count("consume"), 1)

        polled = client.get("/api/state")
        self.assertNotIn("raw_prediction", polled.json())
        replayed = client.post("/api/replay", json={}, headers=MUTATION_HEADERS)
        self.assertEqual(replayed.status_code, 200)
        self.assertNotIn("raw_prediction", replayed.json())
        self.assertEqual(len(confirmer.actions), 2)

    def test_balanced_policy_skips_native_confirmer_for_secondary_actions(self):
        app, core, confirmer, _ = self.make_app(allowed=False)
        client = self.make_client(app)
        self.login(client)
        core.current.update(state="review", raw_prediction=SECRET, take_id=1)
        core.audio_available = True

        replay = client.post("/api/replay", json={}, headers=MUTATION_HEADERS)
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertNotIn("raw_prediction", replay.json())
        hotwords = client.post(
            "/api/hotwords",
            json={"enabled": True},
            headers=MUTATION_HEADERS,
        )
        self.assertEqual(hotwords.status_code, 200, hotwords.text)
        cleared = client.post("/api/clear", json={}, headers=MUTATION_HEADERS)
        self.assertEqual(cleared.status_code, 200, cleared.text)
        logout = client.delete("/api/session", headers=MUTATION_HEADERS)
        self.assertEqual(logout.status_code, 204, logout.text)
        self.assertEqual(confirmer.actions, [])

    def test_stop_still_requires_native_approval(self):
        app, core, confirmer, _ = self.make_app(allowed=False)
        client = self.make_client(app)
        self.login(client)
        core.current.update(state="recording", take_id=1)

        response = client.post("/api/record", json={}, headers=MUTATION_HEADERS)

        self.assertEqual(response.status_code, 403, response.text)
        self.assertNotIn("record", core.calls)
        self.assertEqual(len(confirmer.actions), 1)
        self.assertIn("Stop recording", confirmer.actions[0])

    def test_logout_purges_private_data_before_a_fresh_session(self):
        app, core, _, _ = self.make_app()
        client = self.make_client(app)
        core.current.update(state="review", raw_prediction=SECRET, take_id=1)
        core.audio_available = True
        self.login(client)

        response = client.delete("/api/session", headers=MUTATION_HEADERS)
        self.assertEqual(response.status_code, 204)
        self.assertGreaterEqual(core.purge_calls, 1)

        fresh = self.make_client(app)
        self.login(fresh)
        state = fresh.get("/api/state")
        self.assertEqual(state.status_code, 200)
        self.assertNotIn(SECRET, state.text)
        self.assertNotIn("raw_prediction", state.json())
        replay = fresh.post("/api/replay", json={}, headers=MUTATION_HEADERS)
        self.assertEqual(replay.status_code, 409)

    def test_idle_and_absolute_expiry_purge_private_data(self):
        for settings in (
            SecuritySettings(session_idle_s=10, session_absolute_s=100),
            SecuritySettings(session_idle_s=1000, session_absolute_s=10),
        ):
            with self.subTest(settings=settings):
                clock = FakeClock()
                app, core, _, _ = self.make_app(settings=settings, clock=clock)
                client = self.make_client(app)
                core.current.update(state="review", raw_prediction=SECRET, take_id=1)
                core.audio_available = True
                self.login(client)
                clock.advance(11)

                self.assertEqual(client.get("/api/state").status_code, 401)
                self.assertGreaterEqual(core.purge_calls, 1)
                fresh = self.make_client(app)
                self.login(fresh)
                state = fresh.get("/api/state")
                self.assertNotIn(SECRET, state.text)
                self.assertNotIn("raw_prediction", state.json())

    def test_assets_root_symlink_is_rejected(self):
        app, _, _, static_dir = self.make_app()
        del app
        outside = static_dir.parent / f"{static_dir.name}-outside"
        outside.mkdir()
        self.addCleanup(lambda: __import__("shutil").rmtree(outside, ignore_errors=True))
        (outside / "secret.txt").write_text("outside secret", encoding="utf-8")
        (static_dir / "assets").symlink_to(outside, target_is_directory=True)

        with self.assertRaises(RuntimeError):
            create_app(
                FakeCore(),
                static_dir,
                session_secret="test-secret",
                confirmer=FakeConfirmer(True),
            )

    def test_index_symlink_is_rejected(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        static_dir = Path(temp.name) / "dist"
        static_dir.mkdir()
        outside = Path(temp.name) / "outside.html"
        outside.write_text("outside index", encoding="utf-8")
        (static_dir / "index.html").symlink_to(outside)

        with self.assertRaises(RuntimeError):
            create_app(
                FakeCore(),
                static_dir,
                session_secret="test-secret",
                confirmer=FakeConfirmer(True),
            )

    def test_cross_site_index_requests_are_rejected_before_consuming_quota(self):
        for headers in (
            {"Origin": "https://evil.example"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            with self.subTest(headers=headers):
                app, _, _, _ = self.make_app(
                    settings=SecuritySettings(session_issue_limit=1)
                )
                client = self.make_client(app)

                rejected = client.get("/", headers=headers)
                self.assertEqual(rejected.status_code, 403)
                allowed = client.get("/")
                self.assertEqual(allowed.status_code, 200)
                self.assertEqual(client.get("/").status_code, 429)


if __name__ == "__main__":
    unittest.main()
