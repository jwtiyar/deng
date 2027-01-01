"""Tests for CT2/GGUF model store validation, import, persistence, and GGUF adapter."""

from __future__ import annotations

import os
import shutil
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from deng.gguf import GgufWhisperAdapter
from deng.model_store import (
    ModelEntry,
    ModelStoreError,
    delete_managed_model,
    import_ct2_dir,
    import_ct2_zip,
    import_gguf_file,
    list_models,
    load_active_model,
    save_active_model,
    validate_gguf_file,
)


def _write_ct2(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "vocabulary.json").write_text("[]", encoding="utf-8")
    (directory / "model.bin").write_bytes(b"weights")


def _write_gguf(path: Path, version: int = 3, tensors: int = 4) -> None:
    path.write_bytes(b"GGUF" + struct.pack("<IQ", version, tensors) + b"\x00" * 16)


def _write_tzf(path: Path) -> None:
    path.write_bytes(b"TZF1" + b"\x00" * 64)


class ModelStoreTests(unittest.TestCase):
    def test_validate_and_import_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "whisper-small-ckb-Q8_0.gguf"
            _write_gguf(src)
            dest = root / "models"

            entry = import_gguf_file(src, dest)
            self.assertEqual(entry.format, "gguf")
            self.assertTrue(entry.managed)
            self.assertTrue(entry.path.is_file())
            self.assertEqual(entry.path.parent, dest.resolve())

            dup = import_gguf_file(src, dest)
            self.assertNotEqual(dup.path, entry.path)

    def test_rejects_bad_gguf_header_and_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_ext = root / "legacy.bin"
            bad_ext.write_bytes(b"GGUF" + struct.pack("<IQ", 3, 1))
            with self.assertRaises(ModelStoreError):
                validate_gguf_file(bad_ext)

            bad_magic = root / "broken.gguf"
            bad_magic.write_bytes(b"NOTG" + struct.pack("<IQ", 3, 1) + b"\x00" * 16)
            with self.assertRaises(ModelStoreError):
                validate_gguf_file(bad_magic)

            bad_ver = root / "v1.gguf"
            _write_gguf(bad_ver, version=1, tensors=1)
            with self.assertRaises(ModelStoreError):
                validate_gguf_file(bad_ver)

    def test_import_ct2_dir_and_zip_and_reject_zip_slip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "my-ct2"
            _write_ct2(src_dir)
            dest = root / "models"

            entry = import_ct2_dir(src_dir, dest)
            self.assertEqual(entry.format, "ct2")
            self.assertTrue((entry.path / "model.bin").is_file())

            good_zip = root / "good.zip"
            with zipfile.ZipFile(good_zip, "w") as zf:
                zf.writestr("nested/config.json", "{}")
                zf.writestr("nested/vocabulary.json", "[]")
                zf.writestr("nested/model.bin", b"ok")
            zip_entry = import_ct2_zip(good_zip, dest)
            self.assertEqual(zip_entry.format, "ct2")
            self.assertTrue((zip_entry.path / "model.bin").is_file())

            slip_zip = root / "slip.zip"
            with zipfile.ZipFile(slip_zip, "w") as zf:
                zf.writestr("../escape.txt", "nope")
            with self.assertRaises(ModelStoreError):
                import_ct2_zip(slip_zip, dest)

    def test_list_delete_guard_and_active_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "managed"
            asr_root = root / "kurdish-asr"
            _write_ct2(asr_root / "ct2-ckb")
            (asr_root / "gguf").mkdir(parents=True)
            _write_gguf(asr_root / "gguf" / "ext.gguf")

            imported = import_gguf_file(asr_root / "gguf" / "ext.gguf", models_dir)
            entries = list_models(models_dir, asr_root)
            self.assertEqual({e.format for e in entries}, {"ct2", "gguf"})
            self.assertEqual(len(entries), 3)

            ext_entry = next(e for e in entries if not e.managed and e.format == "gguf")
            with self.assertRaises(ModelStoreError):
                delete_managed_model(ext_entry, models_dir)

            with self.assertRaises(ModelStoreError):
                delete_managed_model(imported, models_dir, active_path=imported.path)

            save_active_model(root, imported)
            loaded = load_active_model(root)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.path, imported.path)
            self.assertEqual(loaded.format, "gguf")

            delete_managed_model(imported, models_dir, active_path=ext_entry.path)
            self.assertFalse(imported.path.exists())

    def test_delete_downloaded_tinyasr_preset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "managed"
            sub = models_dir / "tinyasr-ku"
            sub.mkdir(parents=True)
            tzf = sub / "ku.tzf"
            _write_tzf(tzf)

            entries = list_models(models_dir, None)
            entry = next(e for e in entries if e.format == "tinyasr")
            # Downloaded presets live in a subfolder and are scanned as
            # unmanaged, but they are still inside Deng's model folder and
            # must be deletable.
            self.assertFalse(entry.managed)
            delete_managed_model(entry, models_dir)
            self.assertFalse(tzf.exists())

            # A path escape attempt outside models_dir must stay rejected.
            outside = Path(tmp) / "elsewhere" / "ku.tzf"
            outside.parent.mkdir()
            _write_tzf(outside)
            outside_entry = entry.__class__(
                name="ku",
                format="tinyasr",
                path=outside,
                size_bytes=68,
                managed=False,
            )
            with self.assertRaises(ModelStoreError):
                delete_managed_model(outside_entry, models_dir)
            self.assertTrue(outside.exists())

    def test_delete_directory_containing_active_model_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "managed"
            models_dir.mkdir()
            outer = models_dir / "ct2-bundle"
            _write_ct2(outer / "ct2-ckb")
            outer_entry = ModelEntry(
                name="ct2-bundle",
                format="ct2",
                path=outer,
                size_bytes=64,
                managed=True,
            )
            active_inside = outer / "ct2-ckb" / "model.bin"
            with self.assertRaises(ModelStoreError):
                delete_managed_model(outer_entry, models_dir, active_path=active_inside)
            self.assertTrue(active_inside.exists())

    def test_delete_descendant_of_active_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "managed"
            models_dir.mkdir()
            active_dir = models_dir / "ct2-ckb"
            # A nested checkpoint directory inside the active model's folder.
            inner_dir = active_dir / "inner-ct2"
            _write_ct2(inner_dir)
            inner_entry = ModelEntry(
                name="inner-ct2",
                format="ct2",
                path=inner_dir,
                size_bytes=64,
                managed=True,
            )
            with self.assertRaises(ModelStoreError):
                delete_managed_model(inner_entry, models_dir, active_path=active_dir)
            self.assertTrue((inner_dir / "model.bin").exists())

    def test_delete_symlinked_entry_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "managed"
            models_dir.mkdir()
            victim = models_dir / "ct2-ckb"
            _write_ct2(victim)
            link = models_dir / "ku.tzf"
            link.symlink_to(victim, target_is_directory=True)
            entry = ModelEntry(
                name="ku",
                format="tinyasr",
                path=link,
                size_bytes=8,
                managed=True,
            )
            with self.assertRaises(ModelStoreError):
                delete_managed_model(entry, models_dir)
            # The redirection target must be untouched.
            self.assertTrue((victim / "model.bin").exists())
            self.assertTrue(link.is_symlink())

    def test_delete_stale_file_entry_replaced_by_directory_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "managed"
            models_dir.mkdir()
            tzf = models_dir / "ku.tzf"
            _write_tzf(tzf)
            entry = ModelEntry(
                name="ku",
                format="tinyasr",
                path=tzf,
                size_bytes=68,
                managed=True,
            )
            # Stale entry: the file was replaced by an unrelated directory.
            tzf.unlink()
            tzf.mkdir()
            (tzf / "unrelated.txt").write_text("keep me", encoding="utf-8")
            with self.assertRaises(ModelStoreError):
                delete_managed_model(entry, models_dir)
            self.assertTrue((tzf / "unrelated.txt").exists())

    def test_delete_through_symlinked_parent_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "managed"
            models_dir.mkdir()
            victim = models_dir / "real-model.tzf"
            _write_tzf(victim)
            sub = models_dir / "tinyasr-ku"
            sub.mkdir()
            sub.rmdir()
            # The intermediate folder is swapped for a symlink pointing at
            # the store root: entry paths through it resolve to other models.
            sub.symlink_to(models_dir, target_is_directory=True)
            entry = ModelEntry(
                name="ku",
                format="tinyasr",
                path=sub / "real-model.tzf",
                size_bytes=68,
                managed=False,
            )
            with self.assertRaises(ModelStoreError):
                delete_managed_model(entry, models_dir)
            self.assertTrue(victim.exists())

    def test_mixed_relative_root_absolute_entry_symlink_walk_still_applies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "managed"
            models_dir.mkdir()
            victim = models_dir / "real-model.tzf"
            _write_tzf(victim)
            sub = models_dir / "tinyasr-ku"
            sub.mkdir()
            sub.rmdir()
            sub.symlink_to(models_dir, target_is_directory=True)
            entry = ModelEntry(
                name="ku",
                format="tinyasr",
                path=sub / "real-model.tzf",
                size_bytes=68,
                managed=False,
            )
            # A relative store root (resolved against cwd) and an absolute
            # entry path must not skip the intermediate-symlink walk.
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with self.assertRaises(ModelStoreError) as ctx:
                    delete_managed_model(entry, Path("managed"))
            finally:
                os.chdir(cwd)
            self.assertIn("symlinked folder", str(ctx.exception))
            self.assertTrue(victim.exists())

    def test_delete_via_external_symlink_alias_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "managed"
            models_dir.mkdir()
            victim = models_dir / "real-model.tzf"
            _write_tzf(victim)
            alias = Path(tmp) / "alias.tzf"
            alias.symlink_to(victim)
            entry = ModelEntry(
                name="alias",
                format="tinyasr",
                path=alias,
                size_bytes=68,
                managed=False,
            )
            # Lexically outside the store even though it resolves inside:
            # the alias must not delete the real in-store model.
            with self.assertRaises(ModelStoreError):
                delete_managed_model(entry, models_dir)
            self.assertTrue(victim.exists())

    def test_gguf_adapter_invokes_cli_and_cleans_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf = root / "m.gguf"
            _write_gguf(gguf)
            fake_cli = root / "transcribe-cli"
            fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")

            seen_args: list[str] = []

            def fake_run(cmd, **_kwargs):
                seen_args.extend(cmd)
                wav_path = Path(cmd[-1])
                self.assertTrue(wav_path.is_file())
                return mock.Mock(
                    returncode=0,
                    stdout="model: m.gguf -> ok\nrun: ok\ntext: سڵاو\n  realtime: 4x\n",
                    stderr="",
                )

            adapter = GgufWhisperAdapter(gguf, cli_path=fake_cli)
            with mock.patch("deng.gguf.subprocess.run", side_effect=fake_run):
                segs, info = adapter.transcribe(np.zeros(1600, dtype=np.float32), language="fa")

            self.assertEqual([s.text for s in segs], ["سڵاو"])
            self.assertEqual(info["backend"], "transcribe.cpp")
            self.assertIn("--timestamps", seen_args)
            self.assertIn("none", seen_args)
            self.assertFalse(Path(seen_args[-1]).exists())


class CommitInstallTests(unittest.TestCase):
    """The rename-aside install swap in deng.provision."""

    def test_swap_replaces_previous_model_and_clears_backup(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            target.mkdir()
            (target / "model.bin").write_bytes(b"old")
            src = root / "new-ckpt"
            src.mkdir()
            (src / "model.bin").write_bytes(b"new")
            _commit_install(src, target)
            self.assertEqual((target / "model.bin").read_bytes(), b"new")
            self.assertFalse((root / "ct2-ckb.deng-old").exists())

    @mock.patch("deng.provision.shutil.copytree")
    def test_failed_install_restores_previous_model(self, copytree) -> None:
        from deng.provision import _commit_install

        copytree.side_effect = OSError("simulated copy failure")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            target.mkdir()
            (target / "model.bin").write_bytes(b"old")
            src = root / "new-ckpt"
            src.mkdir()
            (src / "model.bin").write_bytes(b"new")
            with self.assertRaises(OSError):
                _commit_install(src, target)
            # The previous model must be back in place.
            self.assertEqual((target / "model.bin").read_bytes(), b"old")
            self.assertFalse((root / "ct2-ckb.deng-old").exists())
            # No staging leftovers.
            self.assertEqual(list(root.glob(".deng-new-*")), [])

    def test_interrupted_swap_is_recovered_on_next_install(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            target.mkdir()
            (target / "model.bin").write_bytes(b"old")
            # Simulate a swap interrupted between the two renames: the
            # previous model is only in the backup, target is gone.
            os.rename(target, root / "ct2-ckb.deng-old")
            (root / ".deng-new-interrupted").mkdir()
            src = root / "new-ckpt"
            src.mkdir()
            (src / "model.bin").write_bytes(b"new")
            _commit_install(src, target)
            # The interrupted installation recovered the previous model,
            # then installed the new one, and left nothing behind.
            self.assertEqual((target / "model.bin").read_bytes(), b"new")
            self.assertFalse((root / "ct2-ckb.deng-old").exists())
            self.assertEqual(list(root.glob(".deng-new-*")), [])

    def test_delete_parent_traversal_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "managed"
            models_dir.mkdir()
            link = models_dir / "link"
            link.mkdir()
            victim = models_dir / "real-model.tzf"
            _write_tzf(victim)
            entry = ModelEntry(
                name="ku",
                format="tinyasr",
                path=models_dir / "link" / ".." / "real-model.tzf",
                size_bytes=68,
                managed=False,
            )
            with self.assertRaises(ModelStoreError):
                delete_managed_model(entry, models_dir)
            self.assertTrue(victim.exists())


if __name__ == "__main__":
    unittest.main()
