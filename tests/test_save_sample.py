import csv
import importlib
import importlib.util
import inspect
import tempfile
import threading
import time
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

import server.app as app_module
from server.app import create_app
from server.core import CoreError, DengCore


ORIGIN = "http://127.0.0.1:8765"
HEADERS = {"Origin": ORIGIN, "X-Deng-Client": "deng-web"}
RAW = "dem asr"
CORRECTED = "دەباشە بڕۆ"


def load_samples_module(test):
    if importlib.util.find_spec("server.samples") is None:
        test.fail("server.samples module is missing")
    return importlib.import_module("server.samples")


class FakeRecorder:
    def start(self, *, on_level):
        on_level(0.2)

    def stop(self):
        return np.zeros(16_000, dtype=np.float32)


class FakeModel:
    def transcribe(self, audio, **kwargs):
        del audio, kwargs
        return [SimpleNamespace(text=RAW)], None


class FakeConfirmer:
    def __init__(self, allowed, events=None):
        self.allowed = allowed
        self.actions = []
        self.events = events

    def confirm(self, action):
        self.actions.append(action)
        if self.events is not None:
            self.events.append(("confirm", action))
        return self.allowed


class SampleExporterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_writes_wav_and_four_column_metadata(self):
        module = load_samples_module(self)
        exporter = module.SampleExporter(self.root)
        audio = np.linspace(-1, 1, 16_000, dtype=np.float32)

        result = exporter.save(audio, "  debashe\nbro  ", RAW)

        self.assertEqual(result.filename, "0001.wav")
        self.assertEqual(result.relative_path, "clips/0001.wav")
        self.assertEqual(result.total, 1)
        with wave.open(str(self.root / "clips" / "0001.wav"), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.getframerate(), 16_000)
            self.assertEqual(wav.getnframes(), 16_000)
        with (self.root / "metadata.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["path"], "clips/0001.wav")
        self.assertEqual(rows[0]["sentence"], "debashe bro")
        self.assertEqual(rows[0]["duration_s"], "1.00")
        self.assertEqual(rows[0]["raw_prediction"], RAW)

    def test_uses_next_numeric_filename_without_overwrite(self):
        module = load_samples_module(self)
        clips = self.root / "clips"
        clips.mkdir()
        (clips / "0001.wav").write_bytes(b"first")
        (clips / "0003.wav").write_bytes(b"third")
        (self.root / "metadata.tsv").write_text(
            "path\tsentence\tduration_s\traw_prediction\n",
            encoding="utf-8",
        )
        exporter = module.SampleExporter(self.root)

        result = exporter.save(np.zeros(16_000, dtype=np.float32), "corrected", RAW)

        self.assertEqual(result.filename, "0004.wav")
        self.assertEqual((clips / "0001.wav").read_bytes(), b"first")
        self.assertEqual((clips / "0003.wav").read_bytes(), b"third")
        self.assertTrue((clips / "0004.wav").is_file())

    def test_rolls_back_wav_when_metadata_fails(self):
        module = load_samples_module(self)
        (self.root / "metadata.tsv").mkdir()
        exporter = module.SampleExporter(self.root)

        with self.assertRaises(module.SampleExportError):
            exporter.save(np.zeros(16_000, dtype=np.float32), "corrected", RAW)

        self.assertEqual(list((self.root / "clips").glob("*.wav")), [])

    def test_rejects_symlinked_clips_and_tsv_controls(self):
        module = load_samples_module(self)
        outside = self.root / "outside"
        outside.mkdir()
        (self.root / "clips").symlink_to(outside, target_is_directory=True)
        exporter = module.SampleExporter(self.root)
        with self.assertRaises(module.SampleExportError):
            exporter.save(np.zeros(16_000, dtype=np.float32), "corrected", RAW)
        self.assertEqual(list(outside.glob("*.wav")), [])

        (self.root / "clips").unlink()
        with self.assertRaises(module.SampleExportError):
            exporter.save(np.zeros(16_000, dtype=np.float32), "corrected", "bad\traw")


    def test_rejects_invalid_existing_metadata_without_modifying_it(self):
        module = load_samples_module(self)
        header = b"path\tsentence\tduration_s\traw_prediction\n"
        cases = (
            header + b"clips/old.wav\told sentence\t1.00\told raw",
            b"clips/old.wav\told sentence\t1.00\told raw\n",
            b"wrong\theader\n",
        )
        for content in cases:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                metadata = root / "metadata.tsv"
                metadata.write_bytes(content)
                exporter = module.SampleExporter(root)

                with self.assertRaises(module.SampleExportError):
                    exporter.save(np.zeros(1_600, dtype=np.float32), "new sentence", RAW)

                self.assertEqual(metadata.read_bytes(), content)
                clips = root / "clips"
                self.assertEqual(list(clips.glob("*.wav")) if clips.exists() else [], [])

    def test_rejects_a_symlinked_dataset_root(self):
        module = load_samples_module(self)
        outside = self.root / "outside"
        outside.mkdir()
        linked = self.root / "linked-data"
        linked.symlink_to(outside, target_is_directory=True)

        with self.assertRaises(module.SampleExportError):
            exporter = module.SampleExporter(linked)
            exporter.save(np.zeros(1_600, dtype=np.float32), "corrected", RAW)

        self.assertFalse((outside / "metadata.tsv").exists())
        self.assertEqual(list(outside.glob("*.wav")), [])

    def test_rollback_preserves_another_exporters_committed_row(self):
        module = load_samples_module(self)
        first_exporter = module.SampleExporter(self.root)
        second_exporter = module.SampleExporter(self.root)
        first = first_exporter.save(np.zeros(1_600, dtype=np.float32), "first", RAW)
        second = second_exporter.save(np.zeros(1_600, dtype=np.float32), "second", RAW)

        first_exporter.rollback(first)

        with (self.root / "metadata.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual([row["path"] for row in rows], [second.relative_path])
        self.assertFalse((self.root / "clips" / first.filename).exists())
        self.assertTrue((self.root / "clips" / second.filename).is_file())

    def test_separate_exporters_serialize_the_shared_transaction(self):
        module = load_samples_module(self)
        for _ in range(5):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                exporters = [module.SampleExporter(root), module.SampleExporter(root)]
                barrier = threading.Barrier(3)

                def save_when_ready(exporter):
                    barrier.wait(timeout=2)
                    return exporter.save(np.zeros(1_600, dtype=np.float32), "corrected", RAW)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(save_when_ready, exporter) for exporter in exporters]
                    barrier.wait(timeout=2)
                    results = [future.result(timeout=3) for future in futures]

                self.assertEqual({result.filename for result in results}, {"0001.wav", "0002.wav"})
                self.assertEqual({result.total for result in results}, {1, 2})
                metadata = (root / "metadata.tsv").read_bytes()
                self.assertEqual(metadata.count(b"path\tsentence\tduration_s\traw_prediction\n"), 1)
                with (root / "metadata.tsv").open(encoding="utf-8", newline="") as handle:
                    self.assertEqual(len(list(csv.DictReader(handle, delimiter="\t"))), 2)


    def test_reverse_order_rollback_removes_each_matching_row(self):
        module = load_samples_module(self)
        first_exporter = module.SampleExporter(self.root)
        second_exporter = module.SampleExporter(self.root)
        first = first_exporter.save(np.zeros(1_600, dtype=np.float32), "first", "raw-first")
        second = second_exporter.save(np.zeros(1_600, dtype=np.float32), "second", "raw-second")

        first_exporter.rollback(first)
        second_exporter.rollback(second)

        metadata = self.root / "metadata.tsv"
        if metadata.exists():
            with metadata.open(encoding="utf-8", newline="") as handle:
                self.assertEqual(list(csv.DictReader(handle, delimiter="\t")), [])
        self.assertEqual(list((self.root / "clips").glob("*.wav")), [])

    def test_rejects_parent_directory_replacement(self):
        module = load_samples_module(self)
        parent = self.root / "parent"
        root = parent / "root"
        root.mkdir(parents=True)
        exporter = module.SampleExporter(root)
        original_parent = self.root / "parent-original"
        parent.rename(original_parent)
        outside_parent = self.root / "outside-parent"
        outside_root = outside_parent / "root"
        outside_root.mkdir(parents=True)
        parent.symlink_to(outside_parent, target_is_directory=True)

        with self.assertRaises(module.SampleExportError):
            exporter.save(np.zeros(1_600, dtype=np.float32), "corrected", RAW)

        self.assertFalse((outside_root / "metadata.tsv").exists())
        self.assertEqual(list(outside_root.glob("*.wav")), [])
        self.assertFalse((original_parent / "root" / "metadata.tsv").exists())


class BlockingExporter:
    def __init__(self, delegate):
        self.delegate = delegate
        self.entered = threading.Event()
        self.release = threading.Event()

    def save(self, audio, sentence, raw_prediction):
        self.entered.set()
        if not self.release.wait(timeout=2):
            raise RuntimeError("timed out waiting to release export")
        return self.delegate.save(audio, sentence, raw_prediction)

    def rollback(self, result):
        return self.delegate.rollback(result)


class SaveSampleConcurrencyTests(unittest.TestCase):
    def test_purge_during_export_rolls_back_and_returns_conflict(self):
        module = load_samples_module(self)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        core = DengCore(
            model=FakeModel(),
            model_name="ct2-ckb-test",
            recorder=FakeRecorder(),
            player=lambda audio, rate: None,
            copier=lambda text: True,
        )
        self.addCleanup(core.close)
        core.toggle_record()
        core.toggle_record()
        deadline = time.monotonic() + 2
        while core.status()["state"] != "review" and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(core.status()["state"], "review")
        core.consume_transcript()
        token = core.action_token()
        exporter = BlockingExporter(module.SampleExporter(root))
        errors = []
        results = []

        def save():
            try:
                results.append(core.save_sample(token, CORRECTED, RAW, exporter))
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=save, daemon=True)
        thread.start()
        self.assertTrue(exporter.entered.wait(timeout=1))
        purge = threading.Thread(target=core.purge_private, daemon=True)
        purge.start()
        purge.join(timeout=0.2)
        self.assertFalse(purge.is_alive(), "purge waited for the export")
        exporter.release.set()
        thread.join(timeout=2)
        purge.join(timeout=1)

        self.assertFalse(thread.is_alive())
        self.assertEqual(results, [])
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], CoreError)
        self.assertEqual(errors[0].status_code, 409)
        self.assertFalse(core.status()["saved"])
        self.assertFalse((root / "metadata.tsv").exists())
        clips = root / "clips"
        self.assertEqual(list(clips.glob("*.wav")) if clips.exists() else [], [])


class SaveSampleAppTests(unittest.TestCase):
    def make_client(
        self,
        *,
        allowed=True,
        configure_exporter=True,
        events=None,
        clock=None,
        exporter_factory=None,
    ):
        module = load_samples_module(self)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        static = root / "static"
        data = root / "data"
        static.mkdir()
        data.mkdir()
        (static / "index.html").write_text(
            "<!doctype html><html><head nonce=\"__DENG_CSP_NONCE__\"></head><body>Deng</body></html>",
            encoding="utf-8",
        )
        core = DengCore(
            model=FakeModel(),
            model_name="ct2-ckb-test",
            recorder=FakeRecorder(),
            player=lambda audio, rate: None,
            copier=lambda text: True,
        )
        self.addCleanup(core.close)
        confirmer = FakeConfirmer(allowed, events)
        kwargs = {
            "settings": None,
            "session_secret": "test-secret",
            "confirmer": confirmer,
        }
        if clock is not None:
            kwargs["clock"] = clock
        if configure_exporter and "sample_exporter" in inspect.signature(create_app).parameters:
            exporter = module.SampleExporter(data)
            if exporter_factory is not None:
                exporter = exporter_factory(exporter)
            kwargs["sample_exporter"] = exporter
        app = create_app(core, static, **kwargs)
        client = TestClient(app, base_url=ORIGIN, raise_server_exceptions=False)
        self.addCleanup(client.close)
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        return client, core, confirmer, data

    def record_direct(self, core):
        core.toggle_record()
        core.toggle_record()
        deadline = time.monotonic() + 2
        while core.status()["state"] != "review" and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(core.status()["state"], "review")
        core.consume_transcript()

    def record_review(self, client):
        started = client.post("/api/record", json={}, headers=HEADERS)
        self.assertEqual(started.status_code, 200, started.text)
        stopped = client.post("/api/record", json={}, headers=HEADERS)
        self.assertEqual(stopped.status_code, 200, stopped.text)
        self.assertEqual(stopped.json()["raw_prediction"], RAW)
        return stopped.json()

    def approve_save(self, client, take_id=1):
        response = client.post(
            "/api/save-sample/approve",
            json={"take_id": take_id},
            headers=HEADERS,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["approval"]

    @staticmethod
    def save_headers(approval):
        return {**HEADERS, "X-Deng-Save-Approval": approval}

    def payload(self, **overrides):
        body = {
            "take_id": 1,
            "sentence": f"  {CORRECTED}\n",
            "raw_prediction": RAW,
        }
        body.update(overrides)
        return body

    def test_confirmed_save_writes_wav_and_both_text_fields_once(self):
        client, _, confirmer, data = self.make_client()
        self.record_review(client)
        approval = self.approve_save(client)

        response = client.post(
            "/api/save-sample",
            json=self.payload(),
            headers=self.save_headers(approval),
        )

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["saved"])
        self.assertEqual(body["saved_path"], "clips/0001.wav")
        self.assertEqual(body["sample_count"], 1)
        self.assertNotIn("raw_prediction", body)
        self.assertNotIn(RAW, response.text)
        with wave.open(str(data / "clips" / "0001.wav"), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.getframerate(), 16_000)
            self.assertEqual(wav.getnframes(), 16_000)
        with (data / "metadata.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sentence"], CORRECTED)
        self.assertEqual(rows[0]["raw_prediction"], RAW)
        self.assertEqual(rows[0]["duration_s"], "1.00")
        self.assertTrue(any("both transcripts" in action for action in confirmer.actions))

        state = client.get("/api/state").json()
        self.assertTrue(state["saved"])
        self.assertNotIn("raw_prediction", state)
        reused = client.post(
            "/api/save-sample",
            json=self.payload(),
            headers=self.save_headers(approval),
        )
        self.assertEqual(reused.status_code, 403)
        duplicate_approval = self.approve_save(client)
        duplicate = client.post(
            "/api/save-sample",
            json=self.payload(),
            headers=self.save_headers(duplicate_approval),
        )
        self.assertEqual(duplicate.status_code, 409)
        replay = client.post("/api/replay", json={}, headers=HEADERS)
        self.assertEqual(replay.status_code, 409)
        with (data / "metadata.tsv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle, delimiter="\t"))), 1)

    def test_denied_and_invalid_saves_never_write(self):
        def assert_no_export(data):
            self.assertFalse((data / "metadata.tsv").exists())
            clips = data / "clips"
            self.assertEqual(list(clips.glob("*.wav")) if clips.exists() else [], [])

        denied, denied_core, _, denied_data = self.make_client(allowed=False)
        self.record_direct(denied_core)
        response = denied.post(
            "/api/save-sample/approve",
            json={"take_id": 1},
            headers=HEADERS,
        )
        self.assertEqual(response.status_code, 403, response.text)
        assert_no_export(denied_data)

        cases = (
            ({"raw_prediction": "wrong"}, 422),
            ({"sentence": "   "}, 422),
            ({"take_id": 99}, 409),
            ({"path": "../../outside"}, 422),
        )
        for overrides, expected in cases:
            with self.subTest(expected=expected, overrides=overrides):
                client, core, _, data = self.make_client()
                self.record_direct(core)
                approval = self.approve_save(client)
                response = client.post(
                    "/api/save-sample",
                    json=self.payload(**overrides),
                    headers=self.save_headers(approval),
                )
                self.assertEqual(response.status_code, expected, response.text)
                assert_no_export(data)

        client, core, _, data = self.make_client()
        self.record_direct(core)
        approval = self.approve_save(client)
        response = client.post(
            "/api/save-sample",
            json=self.payload(),
            headers={
                **self.save_headers(approval),
                "Origin": "https://evil.example",
            },
        )
        self.assertEqual(response.status_code, 403, response.text)
        assert_no_export(data)

    def test_raw_body_is_read_only_after_valid_native_approval(self):
        def event_recorder(events):
            original = app_module._read_json

            async def record(request, settings, model, **kwargs):
                payload = await original(request, settings, model, **kwargs)
                events.append((model.__name__, getattr(payload, "raw_prediction", None)))
                return payload

            return record

        events = []
        client, core, _, data = self.make_client(events=events)
        self.record_direct(core)
        with mock.patch.object(app_module, "_read_json", new=event_recorder(events)):
            missing = client.post("/api/save-sample", json=self.payload(), headers=HEADERS)
            self.assertEqual(missing.status_code, 403, missing.text)
            self.assertEqual(events, [])

            approval = self.approve_save(client)
            response = client.post(
                "/api/save-sample",
                json=self.payload(),
                headers=self.save_headers(approval),
            )
            self.assertEqual(response.status_code, 200, response.text)

        self.assertEqual([event[0] for event in events], [
            "SaveSampleIntent",
            "confirm",
            "SaveSampleInput",
        ])
        self.assertIsNone(events[0][1])
        self.assertEqual(events[2][1], RAW)
        self.assertTrue((data / "clips" / "0001.wav").is_file())

        denied_events = []
        denied, denied_core, _, denied_data = self.make_client(
            allowed=False,
            events=denied_events,
        )
        self.record_direct(denied_core)
        with mock.patch.object(
            app_module,
            "_read_json",
            new=event_recorder(denied_events),
        ):
            response = denied.post(
                "/api/save-sample/approve",
                json={"take_id": 1},
                headers=HEADERS,
            )
            self.assertEqual(response.status_code, 403, response.text)
        self.assertEqual([event[0] for event in denied_events], [
            "SaveSampleIntent",
            "confirm",
        ])
        self.assertNotIn(RAW, [event[1] for event in denied_events])
        self.assertFalse((denied_data / "metadata.tsv").exists())

    def test_expired_approval_cannot_write(self):
        now = [1_000.0]
        client, core, _, data = self.make_client(clock=lambda: now[0])
        self.record_direct(core)
        approval = self.approve_save(client)
        now[0] += 31

        response = client.post(
            "/api/save-sample",
            json=self.payload(),
            headers=self.save_headers(approval),
        )

        self.assertEqual(response.status_code, 403, response.text)
        self.assertFalse((data / "metadata.tsv").exists())
        clips = data / "clips"
        self.assertEqual(list(clips.glob("*.wav")) if clips.exists() else [], [])

    def test_stale_action_approval_is_rejected_before_body_read(self):
        client, core, _, data = self.make_client()
        self.record_direct(core)
        approval = self.approve_save(client)
        core.clear()
        events = []
        original = app_module._read_json

        async def record(request, settings, model, **kwargs):
            payload = await original(request, settings, model, **kwargs)
            events.append((model.__name__, getattr(payload, "raw_prediction", None)))
            return payload

        with mock.patch.object(app_module, "_read_json", new=record):
            response = client.post(
                "/api/save-sample",
                json=self.payload(),
                headers=self.save_headers(approval),
            )

        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(events, [])
        self.assertFalse((data / "metadata.tsv").exists())

    def test_logout_during_commit_returns_conflict_and_rolls_back(self):
        exporters = []

        def exporter_factory(delegate):
            exporter = BlockingExporter(delegate)
            exporters.append(exporter)
            return exporter

        client, core, _, data = self.make_client(exporter_factory=exporter_factory)
        self.record_review(client)
        approval = self.approve_save(client)
        responses = []

        def commit():
            responses.append(client.post(
                "/api/save-sample",
                json=self.payload(),
                headers=self.save_headers(approval),
            ))

        thread = threading.Thread(target=commit, daemon=True)
        thread.start()
        self.assertTrue(exporters[0].entered.wait(timeout=1))
        try:
            logout = client.delete("/api/session", headers=HEADERS)
            self.assertEqual(logout.status_code, 204, logout.text)
            self.assertFalse(core.status()["saved"])
        finally:
            exporters[0].release.set()
            thread.join(timeout=2)

        self.assertFalse(thread.is_alive())
        self.assertEqual(len(responses), 1)
        self.assertEqual(responses[0].status_code, 409, responses[0].text)
        self.assertNotIn(RAW, responses[0].text)
        self.assertFalse(core.status()["saved"])
        self.assertFalse((data / "metadata.tsv").exists())
        clips = data / "clips"
        self.assertEqual(list(clips.glob("*.wav")) if clips.exists() else [], [])

    def test_save_requires_exporter_configuration(self):
        client, core, _, data = self.make_client(configure_exporter=False)
        core.toggle_record()
        core.toggle_record()
        import time
        deadline = time.monotonic() + 2
        while core.status()["state"] != "review" and time.monotonic() < deadline:
            time.sleep(0.01)
        core.consume_transcript()

        response = client.post("/api/save-sample", json=self.payload(), headers=HEADERS)

        self.assertEqual(response.status_code, 503, response.text)
        self.assertFalse((data / "metadata.tsv").exists())


if __name__ == "__main__":
    unittest.main()
