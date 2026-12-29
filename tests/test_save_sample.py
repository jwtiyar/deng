import csv
import tempfile
import threading
import time
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import deng.samples as samples_module
from deng.core import CoreError, DengCore

RAW = "dem asr"
CORRECTED = "دەباشە بڕۆ"


class FakeRecorder:
    def start(self, *, on_level):
        on_level(0.2)

    def stop(self):
        return np.zeros(16_000, dtype=np.float32)


class FakeModel:
    def transcribe(self, audio, **kwargs):
        del audio, kwargs
        return [SimpleNamespace(text=RAW)], None


class SampleExporterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_writes_wav_and_four_column_metadata(self):
        exporter = samples_module.SampleExporter(self.root)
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
        clips = self.root / "clips"
        clips.mkdir()
        (clips / "0001.wav").write_bytes(b"first")
        (clips / "0003.wav").write_bytes(b"third")
        (self.root / "metadata.tsv").write_text(
            "path\tsentence\tduration_s\traw_prediction\n",
            encoding="utf-8",
            newline="\n",
        )
        exporter = samples_module.SampleExporter(self.root)

        result = exporter.save(np.zeros(16_000, dtype=np.float32), "corrected", RAW)

        self.assertEqual(result.filename, "0004.wav")
        self.assertEqual((clips / "0001.wav").read_bytes(), b"first")
        self.assertEqual((clips / "0003.wav").read_bytes(), b"third")
        self.assertTrue((clips / "0004.wav").is_file())

    def test_rolls_back_wav_when_metadata_fails(self):
        (self.root / "metadata.tsv").mkdir()
        exporter = samples_module.SampleExporter(self.root)

        with self.assertRaises(samples_module.SampleExportError):
            exporter.save(np.zeros(16_000, dtype=np.float32), "corrected", RAW)

        self.assertEqual(list((self.root / "clips").glob("*.wav")), [])

    def test_rejects_symlinked_clips_and_tsv_controls(self):
        outside = self.root / "outside"
        outside.mkdir()
        (self.root / "clips").symlink_to(outside, target_is_directory=True)
        exporter = samples_module.SampleExporter(self.root)
        with self.assertRaises(samples_module.SampleExportError):
            exporter.save(np.zeros(16_000, dtype=np.float32), "corrected", RAW)
        self.assertEqual(list(outside.glob("*.wav")), [])

        (self.root / "clips").unlink()
        with self.assertRaises(samples_module.SampleExportError):
            exporter.save(np.zeros(16_000, dtype=np.float32), "corrected", "bad\traw")

    def test_rejects_invalid_existing_metadata_without_modifying_it(self):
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
                exporter = samples_module.SampleExporter(root)

                with self.assertRaises(samples_module.SampleExportError):
                    exporter.save(np.zeros(1_600, dtype=np.float32), "new sentence", RAW)

                self.assertEqual(metadata.read_bytes(), content)
                clips = root / "clips"
                self.assertEqual(list(clips.glob("*.wav")) if clips.exists() else [], [])

    def test_rejects_a_symlinked_dataset_root(self):
        outside = self.root / "outside"
        outside.mkdir()
        linked = self.root / "linked-data"
        linked.symlink_to(outside, target_is_directory=True)

        with self.assertRaises(samples_module.SampleExportError):
            exporter = samples_module.SampleExporter(linked)
            exporter.save(np.zeros(1_600, dtype=np.float32), "corrected", RAW)

        self.assertFalse((outside / "metadata.tsv").exists())
        self.assertEqual(list(outside.glob("*.wav")), [])

    def test_rollback_preserves_another_exporters_committed_row(self):
        first_exporter = samples_module.SampleExporter(self.root)
        second_exporter = samples_module.SampleExporter(self.root)
        first = first_exporter.save(np.zeros(1_600, dtype=np.float32), "first", RAW)
        second = second_exporter.save(np.zeros(1_600, dtype=np.float32), "second", RAW)

        first_exporter.rollback(first)

        with (self.root / "metadata.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual([row["path"] for row in rows], [second.relative_path])
        self.assertFalse((self.root / "clips" / first.filename).exists())
        self.assertTrue((self.root / "clips" / second.filename).is_file())

    def test_separate_exporters_serialize_the_shared_transaction(self):
        for _ in range(5):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                exporters = [
                    samples_module.SampleExporter(root),
                    samples_module.SampleExporter(root),
                ]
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
        first_exporter = samples_module.SampleExporter(self.root)
        second_exporter = samples_module.SampleExporter(self.root)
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
        parent = self.root / "parent"
        root = parent / "root"
        root.mkdir(parents=True)
        exporter = samples_module.SampleExporter(root)
        original_parent = self.root / "parent-original"
        parent.rename(original_parent)
        outside_parent = self.root / "outside-parent"
        outside_root = outside_parent / "root"
        outside_root.mkdir(parents=True)
        parent.symlink_to(outside_parent, target_is_directory=True)

        with self.assertRaises(samples_module.SampleExportError):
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
        exporter = BlockingExporter(samples_module.SampleExporter(root))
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


if __name__ == "__main__":
    unittest.main()
