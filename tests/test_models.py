import os
import tempfile
import unittest
from pathlib import Path

from server.models import find_latest_checkpoint, resolve_checkpoint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def make_checkpoint(self, name, mtime, valid=True):
        path = self.root / name
        path.mkdir()
        for filename in ("config.json", "vocabulary.json"):
            (path / filename).write_text("{}", encoding="utf-8")
        if valid:
            (path / "model.bin").write_bytes(b"model")
            os.utime(path / "model.bin", (mtime, mtime))
        return path

    def test_selects_newest_valid_checkpoint(self):
        self.make_checkpoint("ct2-ckb-epoch2", 100)
        newest = self.make_checkpoint("ct2-ckb", 300)
        self.make_checkpoint("ct2-ckb-epoch3", 200)
        self.make_checkpoint("ct2-ckb-broken", 400, valid=False)
        (self.root / "unrelated").mkdir()

        selected = find_latest_checkpoint(self.root)

        self.assertEqual(selected.path, newest.resolve())
        self.assertEqual(selected.name, "ct2-ckb")
        self.assertEqual(selected.modified, 300)

    def test_ignores_checkpoint_symlink_outside_asr_root(self):
        outside = self.root / "outside"
        outside.mkdir()
        for filename in ("config.json", "model.bin", "vocabulary.json"):
            (outside / filename).write_bytes(b"x")
        os.utime(outside / "model.bin", (999, 999))
        (self.root / "ct2-ckb-link").symlink_to(outside, target_is_directory=True)
        valid = self.make_checkpoint("ct2-ckb", 100)

        selected = find_latest_checkpoint(self.root)

        self.assertEqual(selected.path, valid.resolve())

    def test_raises_when_no_valid_checkpoint_exists(self):
        self.make_checkpoint("ct2-ckb-broken", 100, valid=False)
        with self.assertRaises(FileNotFoundError):
            find_latest_checkpoint(self.root)

    def test_explicit_checkpoint_override_is_validated(self):
        explicit = self.make_checkpoint("custom-model", 100)
        selected = resolve_checkpoint(explicit, self.root / "missing")
        self.assertEqual(selected.path, explicit.resolve())

        with self.assertRaises(FileNotFoundError):
            resolve_checkpoint(self.root / "missing", self.root)


if __name__ == "__main__":
    unittest.main()
