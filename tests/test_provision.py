import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from deng import provision


def _make_model_dir(parent: Path, name: str = "ct2-ckb") -> Path:
    ckpt = parent / name
    ckpt.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "model.bin", "vocabulary.json"):
        (ckpt / fname).write_bytes(b"{}" if fname.endswith(".json") else b"bin")
    return ckpt


class ProvisionTests(unittest.TestCase):
    def test_sample_data_dir_uses_asr_root_when_unfrozen(self):
        root = Path("/tmp/fake-asr-root")
        with mock.patch.object(provision, "is_frozen", return_value=False):
            self.assertEqual(provision.sample_data_dir(root), root / "my_data")

    def test_sample_data_dir_uses_user_data_when_frozen(self):
        root = Path("/tmp/readonly-bundle")
        with (
            mock.patch.object(provision, "is_frozen", return_value=True),
            mock.patch.object(provision, "user_data_dir", return_value=Path("/tmp/user-deng")),
        ):
            self.assertEqual(provision.sample_data_dir(root), Path("/tmp/user-deng/my_data"))

    def test_download_model_extracts_validates_and_reports_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src_parent = base / "src"
            ckpt = _make_model_dir(src_parent, "ct2-ckb-v3")
            zip_path = base / "model.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for item in ckpt.iterdir():
                    zf.write(item, arcname=f"ct2-ckb-v3/{item.name}")

            dest = base / "dest"
            events = []
            result = provision.download_model(
                dest,
                url=zip_path.as_uri(),
                progress=lambda frac, msg: events.append((frac, msg)),
            )

            self.assertEqual(result.name, "ct2-ckb-v3")
            self.assertTrue((dest / "ct2-ckb-v3" / "model.bin").is_file())
            self.assertTrue(events)
            self.assertEqual(events[-1][0], 1.0)

    def test_ensure_checkpoint_returns_existing_without_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_model_dir(root, "ct2-ckb")
            with mock.patch.object(provision, "download_model") as dl:
                ckpt, resolved = provision.ensure_checkpoint(None, root)
            self.assertEqual(ckpt.name, "ct2-ckb")
            self.assertEqual(resolved, root)
            dl.assert_not_called()


if __name__ == "__main__":
    unittest.main()
