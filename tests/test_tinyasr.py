from __future__ import annotations

import gzip
import struct
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from deng.model_store import (
    ModelStoreError,
    list_models,
    load_active_model,
    save_active_model,
    validate_tzf_file,
)
from deng.provision import (
    MODEL_CATALOG,
    describe_model_entry,
    download_tzf_model,
    preset_dest_path,
    preset_installed,
)
from deng.tinyasr import (
    TinyAsrAdapter,
    detect_tzf_lang,
    extract_transcript_text,
)

_REAL_TINYASR_DIR = Path.home() / ".local" / "share" / "deng" / "models" / "tinyasr-ku"


def _make_tzf7(cfg: dict[str, int], text: dict[str, str]) -> bytes:
    """Build a synthetic TZF7 header: magic, cfg entries, then text entries."""
    out = b"TZF7"
    out += struct.pack("<I", len(cfg))
    for key, value in cfg.items():
        key_bytes = key.encode("utf-8")
        out += struct.pack("<H", len(key_bytes)) + key_bytes + struct.pack("<i", value)
    out += struct.pack("<I", len(text))
    for key, value in text.items():
        key_bytes = key.encode("utf-8")
        value_bytes = value.encode("utf-8")
        out += (
            struct.pack("<H", len(key_bytes))
            + key_bytes
            + struct.pack("<H", len(value_bytes))
            + value_bytes
        )
    return out


def test_detect_tzf_lang_reads_synthetic_tzf7_headers(tmp_path: Path) -> None:
    ckb = tmp_path / "ckb-short.tzf"
    ckb.write_bytes(_make_tzf7({"n_langs": 2}, {"lang.0": "kmr", "lang.1": "ckb"}))
    assert detect_tzf_lang(ckb) == "ckb"

    ku = tmp_path / "ku.tzf"
    ku.write_bytes(
        _make_tzf7({}, {"lang.0": "ku-Kurmanji", "lang.1": "ku-Sorani"})
    )
    assert detect_tzf_lang(ku) == "ku-Sorani"

    only_lang0 = tmp_path / "only0.tzf"
    only_lang0.write_bytes(_make_tzf7({}, {"lang.0": "kmr"}))
    assert detect_tzf_lang(only_lang0) == "kmr"


def test_detect_tzf_lang_falls_back_on_bad_or_truncated_headers(tmp_path: Path) -> None:
    empty_header = tmp_path / "empty.tzf"
    empty_header.write_bytes(b"TZF7\x00\x00\x00\x00")
    assert detect_tzf_lang(empty_header) == "ku-Sorani"

    bad_magic = tmp_path / "bad.tzf"
    bad_magic.write_bytes(b"NOPE\x00\x00\x00\x00")
    assert detect_tzf_lang(bad_magic) == "ku-Sorani"

    truncated = _make_tzf7(
        {"n_langs": 2}, {"lang.0": "kmr", "lang.1": "ckb"}
    )[:14]
    truncated_path = tmp_path / "trunc.tzf"
    truncated_path.write_bytes(truncated)
    assert detect_tzf_lang(truncated_path) == "ku-Sorani"

    missing = tmp_path / "missing.tzf"
    assert detect_tzf_lang(missing) == "ku-Sorani"


@pytest.mark.skipif(
    not (_REAL_TINYASR_DIR / "ckb-short.tzf").is_file()
    or not (_REAL_TINYASR_DIR / "ku.tzf").is_file()
    or not (_REAL_TINYASR_DIR / "ku-blend-0.85.tzf").is_file(),
    reason="local TinyASR models are not installed",
)
def test_detect_tzf_lang_matches_real_local_models() -> None:
    assert detect_tzf_lang(_REAL_TINYASR_DIR / "ckb-short.tzf") == "ckb"
    assert detect_tzf_lang(_REAL_TINYASR_DIR / "ku.tzf") == "ku-Sorani"
    assert detect_tzf_lang(_REAL_TINYASR_DIR / "ku-blend-0.85.tzf") == "ku-Sorani"


def test_model_catalog_has_four_presets_with_descriptions() -> None:
    ids = [preset.id for preset in MODEL_CATALOG]
    assert ids == ["ct2-ckb", "ku", "ckb-short", "ku-blend-0.85"]
    for preset in MODEL_CATALOG:
        assert preset.description.strip()
        assert preset.url.startswith("https://")
        assert preset.size_label
        if preset.format == "tinyasr":
            assert preset.filename.endswith(".tzf")
        else:
            assert preset.format == "ct2"
            assert preset.filename == ""
    by_id = {preset.id: preset for preset in MODEL_CATALOG}
    assert by_id["ct2-ckb"].description.startswith("Best accuracy on short read speech")
    assert by_id["ku"].description.startswith("Fastest. Best TinyASR")
    assert by_id["ckb-short"].description.startswith("Fastest. Best for very short greetings")
    assert by_id["ku-blend-0.85"].description.startswith("Fastest. Best all-rounder")


def test_preset_installed_and_describe_entry(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    tiny_dir = models_dir / "tinyasr-ku"
    tiny_dir.mkdir(parents=True)
    (tiny_dir / "ku.tzf").write_bytes(b"TZF7\x00\x00\x00\x00")

    by_id = {preset.id: preset for preset in MODEL_CATALOG}
    assert preset_installed(by_id["ku"], models_dir)
    assert not preset_installed(by_id["ckb-short"], models_dir)
    assert not preset_installed(by_id["ct2-ckb"], models_dir)
    assert preset_dest_path(by_id["ku"], models_dir) == tiny_dir / "ku.tzf"
    assert preset_dest_path(by_id["ct2-ckb"], models_dir) == models_dir / "ct2-ckb"

    assert describe_model_entry("ku", tiny_dir / "ku.tzf").startswith("Fastest")
    assert describe_model_entry("ckb-short", tiny_dir / "ckb-short.tzf").startswith(
        "Fastest"
    )
    assert describe_model_entry("ct2-ckb-v3").startswith("Best accuracy on short read speech")
    assert describe_model_entry("custom-model") == ""


def test_download_tzf_model_gunzips_atomically(tmp_path: Path) -> None:
    payload = _make_tzf7({}, {"lang.1": "ku-Sorani"})
    gz_path = tmp_path / "ku.tzf.gz"
    gz_path.write_bytes(gzip.compress(payload))

    models_dir = tmp_path / "models"
    dest = models_dir / "tinyasr-ku" / "ku.tzf"
    events = []
    with patch.dict("os.environ", {"DENG_ALLOW_LOCAL_MODEL_URL": "1"}):
        result = download_tzf_model(
            gz_path.as_uri(),
            dest,
            progress=lambda frac, msg: events.append((frac, msg)),
        )

    assert result == dest
    assert dest.read_bytes() == payload
    assert validate_tzf_file(dest)
    assert events and events[-1][0] == 1.0
    assert not [p for p in dest.parent.iterdir() if p.name.startswith(".deng-")]


def test_download_tzf_model_handles_plain_tzf_and_rejects_bad_files(
    tmp_path: Path,
) -> None:
    payload = _make_tzf7({}, {"lang.1": "ckb"})
    plain = tmp_path / "ckb-short.tzf"
    plain.write_bytes(payload)

    models_dir = tmp_path / "models"
    dest = models_dir / "tinyasr-ku" / "ckb-short.tzf"
    with patch.dict("os.environ", {"DENG_ALLOW_LOCAL_MODEL_URL": "1"}):
        download_tzf_model(plain.as_uri(), dest)
        assert dest.read_bytes() == payload

        bad = tmp_path / "bad.tzf.gz"
        bad.write_bytes(gzip.compress(b"NOT-A-TZF-MODEL"))
        bad_dest = models_dir / "tinyasr-ku" / "bad.tzf"
        with pytest.raises(ModelStoreError):
            download_tzf_model(bad.as_uri(), bad_dest)
    assert not bad_dest.exists()
    assert not [p for p in bad_dest.parent.iterdir() if p.name.startswith(".deng-")]


def test_validate_tzf_file_accepts_tzf7_and_rejects_bad_header(tmp_path: Path) -> None:
    good = tmp_path / "ku.tzf"
    good.write_bytes(b"TZF7\x00\x00\x00\x00")
    assert validate_tzf_file(good) == good.resolve()

    bad = tmp_path / "bad.tzf"
    bad.write_bytes(b"NOPE\x00\x00\x00\x00")
    with pytest.raises(ModelStoreError):
        validate_tzf_file(bad)

    wrong_ext = tmp_path / "ku.bin"
    wrong_ext.write_bytes(b"TZF7\x00\x00\x00\x00")
    with pytest.raises(ModelStoreError):
        validate_tzf_file(wrong_ext)


def test_list_and_persist_tinyasr_model(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    tiny_dir = models_dir / "tinyasr-ku"
    tiny_dir.mkdir(parents=True)
    tzf = tiny_dir / "ku.tzf"
    tzf.write_bytes(b"TZF7\x00\x00\x00\x00")

    entries = list_models(models_dir)
    assert len(entries) == 1
    assert entries[0].format == "tinyasr"
    assert entries[0].name == "ku"

    save_active_model(tmp_path, entries[0])
    loaded = load_active_model(tmp_path)
    assert loaded is not None
    assert loaded.format == "tinyasr"
    assert loaded.path == tzf.resolve()


def test_tinyasr_adapter_invokes_cli_and_extracts_text(tmp_path: Path) -> None:
    tzf = tmp_path / "ku.tzf"
    tzf.write_bytes(b"TZF7\x00\x00\x00\x00")
    fake_cli = tmp_path / "tinyasr-cli"
    fake_cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_cli.chmod(0o755)

    adapter = TinyAsrAdapter(tzf, cli_path=fake_cli)
    fake_proc = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="text: سڵاو هاوڕێ\n",
        stderr="",
    )
    with patch("deng.tinyasr.subprocess.run", return_value=fake_proc) as run_mock:
        segs, info = adapter.transcribe(np.zeros(1600, dtype=np.float32))

    assert [s.text for s in segs] == ["سڵاو هاوڕێ"]
    assert info == {"backend": "tinyasr"}
    cmd = run_mock.call_args.args[0]
    assert cmd[0] == str(fake_cli)
    assert "--model" in cmd and str(tzf.resolve()) in cmd
    assert extract_transcript_text("noise\ntext: باشە\n") == "باشە"
