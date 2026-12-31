from __future__ import annotations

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
from deng.tinyasr import TinyAsrAdapter, extract_transcript_text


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
