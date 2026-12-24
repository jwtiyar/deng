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


class FakeClock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeConfirmer:
    def confirm(self, action):
        del action
        return True


class StubCore:
    def __init__(self):
        self.calls = []
        self.failure = None

    def _maybe_raise(self):
        if self.failure is not None:
            raise self.failure

    def status(self):
        return {
            "state": "idle",
            "model": "ct2-ckb",
            "elapsed_s": 0,
            "level": 0,
            "hotwords": False,
            "raw_prediction": "",
            "take_id": 0,
            "duration_s": 0,
            "cpu_seconds": 0,
            "copied": False,
            "notice": "Ready",
            "error": None,
        }

    def action_token(self):
        return CoreActionToken(0, "idle", 0)

    def toggle_record(self, token=None):
        self._maybe_raise()
        self.calls.append("record")
        return self.status()

    def wait_for_transcription(self, timeout_s, token=None):
        return self.status()

    def consume_transcript(self, token=None):
        return self.status()

    def replay(self, token=None):
        self._maybe_raise()
        self.calls.append("replay")
        return self.status()

    def clear(self, token=None):
        self._maybe_raise()
        self.calls.append("clear")
        return self.status()

    def set_hotwords(self, enabled, token=None):
        self._maybe_raise()
        self.calls.append(("hotwords", enabled))
        return self.status()

    def purge_private(self):
        return self.status()

    def start(self, loader):
        return None

    def close(self):
        return None


class AppSecurityTests(unittest.TestCase):
    def make_client(self, settings=None, clock=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        static_dir = Path(temp.name)
        (static_dir / "index.html").write_text(
            '<!doctype html><html><head><meta property="csp-nonce" nonce="__DENG_CSP_NONCE__"></head><body>Deng</body></html>',
            encoding="utf-8",
        )
        core = StubCore()
        app = create_app(
            core,
            static_dir,
            settings=settings,
            session_secret="test-secret",
            clock=clock or time.monotonic,
            confirmer=FakeConfirmer(),
        )
        client = TestClient(
            app,
            base_url=ORIGIN,
            raise_server_exceptions=False,
        )
        self.addCleanup(client.close)
        return client, core, app

    def login(self, client):
        response = client.get("/")
        self.assertEqual(response.status_code, 200, response.text)
        return response

    def test_index_creates_strict_session_and_security_headers(self):
        client, _, _ = self.make_client()
        response = self.login(client)

        self.assertNotIn("__DENG_CSP_NONCE__", response.text)
        self.assertIn("nonce=", response.text)
        cookie = response.headers["set-cookie"]
        self.assertIn("deng_session=", cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=strict", cookie)
        self.assertIn("Max-Age=43200", cookie)
        self.assertIn("default-src 'self'", response.headers["content-security-policy"])
        self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])
        self.assertEqual(response.headers["x-frame-options"], "DENY")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertEqual(response.headers["referrer-policy"], "no-referrer")
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_api_requires_a_session(self):
        client, _, _ = self.make_client()
        self.assertEqual(client.get("/api/state").status_code, 401)
        self.assertEqual(client.post("/api/record", json={}).status_code, 401)

    def test_mutations_require_same_origin_and_custom_header(self):
        client, _, _ = self.make_client()
        self.login(client)

        self.assertEqual(client.post("/api/record", json={}).status_code, 403)
        self.assertEqual(
            client.post("/api/record", json={}, headers={"Origin": "https://evil.example", "X-Deng-Client": "deng-web"}).status_code,
            403,
        )
        self.assertEqual(
            client.post("/api/record", json={}, headers={"Origin": ORIGIN}).status_code,
            403,
        )
        self.assertEqual(
            client.post("/api/record", json={}, headers=MUTATION_HEADERS).status_code,
            200,
        )

    def test_host_allowlist_rejects_dns_rebinding(self):
        client, _, _ = self.make_client()
        response = client.get("/", headers={"Host": "evil.example"})
        self.assertEqual(response.status_code, 421)

    def test_tampered_session_is_rejected(self):
        client, _, _ = self.make_client()
        self.login(client)
        client.cookies.set("deng_session", "tampered")
        self.assertEqual(client.get("/api/state").status_code, 401)

    def test_revoked_session_cannot_be_replayed(self):
        client, _, _ = self.make_client()
        self.login(client)
        old_cookie = client.cookies.get("deng_session")

        response = client.delete("/api/session", headers=MUTATION_HEADERS)
        self.assertEqual(response.status_code, 204)

        client.cookies.set("deng_session", old_cookie)
        self.assertEqual(client.get("/api/state").status_code, 401)

    def test_idle_and_absolute_session_expiry(self):
        idle_clock = FakeClock()
        idle_client, _, _ = self.make_client(
            SecuritySettings(session_idle_s=10, session_absolute_s=100),
            idle_clock,
        )
        self.login(idle_client)
        idle_clock.advance(11)
        self.assertEqual(idle_client.get("/api/state").status_code, 401)

        absolute_clock = FakeClock()
        absolute_client, _, _ = self.make_client(
            SecuritySettings(session_idle_s=1000, session_absolute_s=10),
            absolute_clock,
        )
        self.login(absolute_client)
        absolute_clock.advance(11)
        self.assertEqual(absolute_client.get("/api/state").status_code, 401)

    def test_body_limit_and_strict_input_schema(self):
        limited, _, _ = self.make_client(SecuritySettings(max_body_bytes=15))
        self.login(limited)
        response = limited.post("/api/hotwords", json={"enabled": True}, headers=MUTATION_HEADERS)
        self.assertEqual(response.status_code, 413)

        client, _, _ = self.make_client()
        self.login(client)
        self.assertEqual(
            client.post("/api/hotwords", json={"enabled": True, "path": "/etc"}, headers=MUTATION_HEADERS).status_code,
            422,
        )
        self.assertEqual(
            client.post("/api/hotwords", json={"enabled": "yes"}, headers=MUTATION_HEADERS).status_code,
            422,
        )

    def test_session_and_record_rate_limits(self):
        sessions, _, _ = self.make_client(SecuritySettings(session_issue_limit=2))
        self.login(sessions)
        self.login(sessions)
        self.assertEqual(sessions.get("/").status_code, 429)

        records, core, _ = self.make_client(SecuritySettings(record_limit=1))
        self.login(records)
        self.assertEqual(records.post("/api/record", json={}, headers=MUTATION_HEADERS).status_code, 200)
        self.assertEqual(records.post("/api/record", json={}, headers=MUTATION_HEADERS).status_code, 429)
        self.assertEqual(core.calls, ["record"])

    def test_errors_do_not_expose_internal_details(self):
        client, core, _ = self.make_client()
        self.login(client)
        core.failure = CoreError(400, "Microphone error. Check your input and try again.")
        response = client.post("/api/record", json={}, headers=MUTATION_HEADERS)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "Microphone error. Check your input and try again."})

        core.failure = RuntimeError("secret internal detail")
        response = client.post("/api/record", json={}, headers=MUTATION_HEADERS)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret internal detail", response.text)

    def test_no_arbitrary_file_or_checkpoint_route(self):
        client, _, _ = self.make_client()
        for path in ("/server/app.py", "/model.bin", "/assets/../server/app.py"):
            response = client.get(path)
            self.assertEqual(response.status_code, 404, path)

        self.login(client)
        response = client.get("/api/state")
        self.assertNotIn("/home", response.text)
        self.assertNotIn("path", response.json())

    def test_security_headers_are_present_on_errors(self):
        client, _, _ = self.make_client()
        response = client.get("/api/state")
        self.assertEqual(response.status_code, 401)
        self.assertIn("default-src 'self'", response.headers["content-security-policy"])
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertEqual(response.headers["x-frame-options"], "DENY")


if __name__ == "__main__":
    unittest.main()
