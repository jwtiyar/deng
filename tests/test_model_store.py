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

    def _write_ct2_dir(self, path: Path, payload: bytes) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text("{}", encoding="utf-8")
        (path / "vocabulary.json").write_text("[]", encoding="utf-8")
        (path / "model.bin").write_bytes(payload)

    def test_interrupted_swap_is_recovered_on_next_install(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            self._write_ct2_dir(target, b"old")
            # Simulate a swap interrupted between the two renames: the
            # previous valid checkpoint is only in the backup, target is gone.
            os.rename(target, root / "ct2-ckb.deng-old")
            (root / ".ct2-ckb.deng-swap").write_text("ct2-ckb.deng-old", encoding="utf-8")
            unrelated_stage = root / ".deng-new-other"
            unrelated_stage.mkdir()
            (unrelated_stage / "keep.txt").write_text("keep", encoding="utf-8")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")
            _commit_install(src, target)
            # The interrupted installation recovered the previous model,
            # then installed the new one, and left unrelated staging untouched.
            self.assertEqual((target / "model.bin").read_bytes(), b"new")
            self.assertFalse((root / "ct2-ckb.deng-old").exists())
            self.assertTrue((unrelated_stage / "keep.txt").is_file())
            self.assertEqual(list(root.glob(".deng-new-ct2-ckb-*")), [])

    def test_unrelated_existing_deng_old_is_not_deleted(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            self._write_ct2_dir(target, b"old")
            unrelated_old = root / "ct2-ckb.deng-old"
            unrelated_old.mkdir()
            (unrelated_old / "notes.txt").write_text("preserve me", encoding="utf-8")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")
            _commit_install(src, target)
            self.assertEqual((target / "model.bin").read_bytes(), b"new")
            self.assertTrue((unrelated_old / "notes.txt").is_file())
            self.assertEqual(list(root.glob(".ct2-ckb.deng-old-*")), [])

    def test_valid_unrelated_deng_old_without_journal_is_preserved(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            unrelated_old = root / "ct2-ckb.deng-old"
            self._write_ct2_dir(unrelated_old, b"unrelated-valid")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")
            _commit_install(src, target)
            self.assertEqual((target / "model.bin").read_bytes(), b"new")
            self.assertEqual((unrelated_old / "model.bin").read_bytes(), b"unrelated-valid")

    def test_lock_acquisition_observes_cancel(self) -> None:
        import threading

        from deng.provision import DownloadCancelled, _install_lock

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "ct2-ckb"
            target.mkdir()
            held = threading.Event()
            release = threading.Event()
            cancel = threading.Event()

            def holder() -> None:
                with _install_lock(target):
                    held.set()
                    release.wait(timeout=5)

            t = threading.Thread(target=holder)
            t.start()
            try:
                self.assertTrue(held.wait(timeout=5))
                cancel.set()
                with self.assertRaises(DownloadCancelled):
                    with _install_lock(target, should_cancel=cancel.is_set):
                        self.fail("should not have acquired contended lock after cancel")
            finally:
                release.set()
                t.join(timeout=5)

    def test_backup_cleanup_oserror_does_not_fail_completed_install(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            self._write_ct2_dir(target, b"old")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")
            real_rmtree = __import__("shutil").rmtree

            def flaky_rmtree(path, *args, **kwargs):
                if Path(path).name.startswith("ct2-ckb.deng-old"):
                    raise OSError("simulated busy backup")
                return real_rmtree(path, *args, **kwargs)

            with mock.patch("deng.provision.shutil.rmtree", side_effect=flaky_rmtree):
                ckpt = _commit_install(src, target, validate_dest_root=root)

            self.assertIsNotNone(ckpt)
            self.assertEqual((target / "model.bin").read_bytes(), b"new")
            # Journal is kept when backup removal failed so the next install cleans it up.
            self.assertTrue((root / ".ct2-ckb.deng-swap").is_file())
            self.assertTrue((root / "ct2-ckb.deng-old").is_dir())
            _commit_install(src, target, validate_dest_root=root)
            self.assertFalse((root / ".ct2-ckb.deng-swap").exists())
            self.assertFalse((root / "ct2-ckb.deng-old").exists())

    def test_recovery_prefers_newest_valid_backup(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            older = root / "ct2-ckb.deng-old"
            newer = root / ".ct2-ckb.deng-old-abcdef12"
            self._write_ct2_dir(older, b"older")
            self._write_ct2_dir(newer, b"newer")
            (root / ".ct2-ckb.deng-swap").write_text(
                f"{older.name}\n{newer.name}\n", encoding="utf-8"
            )
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")
            real_rename = os.rename

            def fail_swap(old, new):
                if Path(old).name.startswith(".deng-new-"):
                    raise OSError("swap failed")
                return real_rename(old, new)

            with mock.patch("deng.provision.os.rename", side_effect=fail_swap):
                with self.assertRaises(OSError):
                    _commit_install(src, target, validate_dest_root=root)

            self.assertEqual((target / "model.bin").read_bytes(), b"newer")

    def test_safe_extract_zip_enforces_size_cap_and_rejects_symlinks(self) -> None:
        from deng.model_store import ModelStoreError, safe_extract_zip

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Symlink member rejected
            sym_zip = root / "sym.zip"
            with zipfile.ZipFile(sym_zip, "w") as zf:
                info = zipfile.ZipInfo("evil-link")
                info.external_attr = 0o120777 << 16
                zf.writestr(info, "/etc/passwd")
            with self.assertRaises(ModelStoreError):
                safe_extract_zip(sym_zip, root / "out1")

            # Size cap enforced
            big_zip = root / "big.zip"
            with zipfile.ZipFile(big_zip, "w") as zf:
                zf.writestr("a.bin", b"x" * 2048)
            with self.assertRaises(ModelStoreError):
                safe_extract_zip(big_zip, root / "out2", max_bytes=1024)

            # Member count limit enforced
            many_zip = root / "many.zip"
            with zipfile.ZipFile(many_zip, "w") as zf:
                for i in range(3):
                    zf.writestr(f"empty-{i}.txt", b"")
            with self.assertRaises(ModelStoreError):
                safe_extract_zip(many_zip, root / "out3", max_members=2)

    def test_validate_download_url_blocks_http_and_file_by_default(self) -> None:
        from deng.provision import _HttpsOnlyRedirectHandler, _validate_download_url

        _validate_download_url("https://huggingface.co/jwtiyar/tinyasr-ckb/resolve/main/ku.tzf.gz")
        with self.assertRaises(ValueError):
            _validate_download_url("http://example.com/model.zip")
        with self.assertRaises(ValueError):
            _validate_download_url("file:///etc/passwd")
        handler = _HttpsOnlyRedirectHandler()
        with self.assertRaises(ValueError):
            handler.redirect_request(None, None, 302, "Found", {}, "http://evil.example/model.zip")
        with mock.patch.dict(os.environ, {"DENG_ALLOW_LOCAL_MODEL_URL": "1"}):
            with self.assertRaises(ValueError):
                handler.redirect_request(None, None, 302, "Found", {}, "file:///etc/passwd")

    def test_invalid_target_does_not_discard_valid_journaled_backup(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            target.mkdir()
            (target / "corrupt.txt").write_text("bad", encoding="utf-8")
            backup = root / "ct2-ckb.deng-old"
            self._write_ct2_dir(backup, b"last-good")
            (root / ".ct2-ckb.deng-swap").write_text("ct2-ckb.deng-old\n", encoding="utf-8")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")

            with mock.patch("deng.provision.shutil.copytree", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    _commit_install(src, target, validate_dest_root=root)

            # Backup must still be intact because target was invalid.
            self.assertTrue((backup / "model.bin").is_file())
            self.assertEqual((backup / "model.bin").read_bytes(), b"last-good")

    def test_repeated_backup_cleanup_failure_tracks_both_backups(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            self._write_ct2_dir(target, b"v1")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"v2")
            real_rmtree = __import__("shutil").rmtree

            def busy_rmtree(path, *args, **kwargs):
                if "deng-old" in Path(path).name:
                    raise OSError("busy")
                return real_rmtree(path, *args, **kwargs)

            with mock.patch("deng.provision.shutil.rmtree", side_effect=busy_rmtree):
                _commit_install(src, target, validate_dest_root=root)
                self._write_ct2_dir(src, b"v3")
                _commit_install(src, target, validate_dest_root=root)

            journal_lines = (root / ".ct2-ckb.deng-swap").read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(journal_lines), 2)
            # Once cleanup succeeds, the next install clears every tracked backup.
            self._write_ct2_dir(src, b"v4")
            _commit_install(src, target, validate_dest_root=root)
            self.assertFalse((root / ".ct2-ckb.deng-swap").exists())
            self.assertEqual(list(root.glob("*deng-old*")), [])

    def test_validation_failure_rolls_back_previous_model(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            self._write_ct2_dir(target, b"old")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")

            with mock.patch("deng.provision._from_directory", return_value=None):
                with self.assertRaises(FileNotFoundError):
                    _commit_install(src, target, validate_dest_root=root)

            self.assertEqual((target / "model.bin").read_bytes(), b"old")
            self.assertFalse((root / "ct2-ckb.deng-old").exists())
            self.assertFalse((root / ".ct2-ckb.deng-swap").exists())
            self.assertEqual(list(root.glob(".deng-new-ct2-ckb-*")), [])

    def test_journal_pointing_to_unrelated_model_is_ignored(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            other = root / "other-model"
            self._write_ct2_dir(other, b"do-not-touch")
            (root / ".ct2-ckb.deng-swap").write_text("other-model", encoding="utf-8")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")

            _commit_install(src, target, validate_dest_root=root)

            self.assertEqual((target / "model.bin").read_bytes(), b"new")
            self.assertEqual((other / "model.bin").read_bytes(), b"do-not-touch")

    def test_failed_second_rename_rolls_back_previous_model(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            self._write_ct2_dir(target, b"old")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")
            real_rename = os.rename
            calls = [0]

            def flaky_rename(old, new):
                calls[0] += 1
                if calls[0] == 2:
                    raise OSError("simulated second rename failure")
                return real_rename(old, new)

            with mock.patch("deng.provision.os.rename", side_effect=flaky_rename):
                with self.assertRaises(OSError):
                    _commit_install(src, target)

            self.assertEqual((target / "model.bin").read_bytes(), b"old")
            self.assertFalse((root / "ct2-ckb.deng-old").exists())
            self.assertEqual(list(root.glob(".deng-new-ct2-ckb-*")), [])

    def test_concurrent_installs_preserve_staging_and_swap_safely(self) -> None:
        import threading

        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            self._write_ct2_dir(target, b"initial")
            src_a = root / "src-a"
            src_b = root / "src-b"
            self._write_ct2_dir(src_a, b"payload-a")
            self._write_ct2_dir(src_b, b"payload-b")
            barrier = threading.Barrier(2)
            errors: list[Exception] = []

            def worker(src: Path) -> None:
                try:
                    barrier.wait(timeout=5)
                    _commit_install(src, target)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            t1 = threading.Thread(target=worker, args=(src_a,))
            t2 = threading.Thread(target=worker, args=(src_b,))
            t1.start()
            t2.start()
            t1.join(timeout=5)
            t2.join(timeout=5)

            self.assertEqual(errors, [])
            self.assertIn((target / "model.bin").read_bytes(), {b"payload-a", b"payload-b"})
            self.assertTrue((target / "config.json").is_file())
            self.assertTrue((target / "vocabulary.json").is_file())
            self.assertEqual(list(root.glob(".deng-new-ct2-ckb-*")), [])

    def test_existing_non_directory_destinations_rejected(self) -> None:
        from deng.provision import _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")

            # Regular file
            file_target = root / "as-file"
            file_target.write_bytes(b"keep-file")
            with self.assertRaises(NotADirectoryError):
                _commit_install(src, file_target)
            self.assertEqual(file_target.read_bytes(), b"keep-file")
            self.assertEqual(list(root.glob(".deng-new-as-file-*")), [])

            # Symlink to directory
            real_dir = root / "real-dir"
            self._write_ct2_dir(real_dir, b"keep-dir")
            link_dir = root / "link-dir"
            link_dir.symlink_to(real_dir, target_is_directory=True)
            with self.assertRaises(NotADirectoryError):
                _commit_install(src, link_dir)
            self.assertTrue(link_dir.is_symlink())
            self.assertEqual((real_dir / "model.bin").read_bytes(), b"keep-dir")
            self.assertEqual(list(root.glob(".deng-new-link-dir-*")), [])

            # Broken symlink
            broken_link = root / "broken-link"
            broken_link.symlink_to(root / "missing-target")
            with self.assertRaises(NotADirectoryError):
                _commit_install(src, broken_link)
            self.assertTrue(broken_link.is_symlink())
            self.assertEqual(list(root.glob(".deng-new-broken-link-*")), [])

    def test_cancel_during_staging_skips_swap_and_cleans_up(self) -> None:
        from deng.provision import DownloadCancelled, _commit_install

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "ct2-ckb"
            self._write_ct2_dir(target, b"old")
            src = root / "new-ckpt"
            self._write_ct2_dir(src, b"new")
            checks = iter([False, True])

            def should_cancel() -> bool:
                try:
                    return next(checks)
                except StopIteration:
                    return True

            with self.assertRaises(DownloadCancelled):
                _commit_install(src, target, should_cancel=should_cancel)
            self.assertEqual((target / "model.bin").read_bytes(), b"old")
            self.assertEqual(list(root.glob(".deng-new-ct2-ckb-*")), [])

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
