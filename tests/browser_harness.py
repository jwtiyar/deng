"""Isolated Deng server for browser checks; no microphone or real model is used."""

import os
import secrets
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import uvicorn

from server.app import create_app
from server.core import DengCore
from server.models import PROJECT_ROOT
from server.samples import SampleExporter
from server.security import SecuritySettings

RAW_TEXT = "دەم ئەسر بڕۆ برا"


class FakeConfirmer:
    def __init__(self, log_path: Path | None):
        self.log_path = log_path

    def confirm(self, action):
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{action}\n")
        return True


class FakeRecorder:
    def start(self, *, on_level):
        on_level(0.65)

    def stop(self):
        return np.zeros(76_800, dtype=np.float32)


class FakeModel:
    def transcribe(self, audio, **kwargs):
        del audio, kwargs
        time.sleep(0.35)
        return [SimpleNamespace(text=RAW_TEXT)], None


def browser_port():
    return int(os.environ.get("DENG_TEST_PORT", "8765"))


def create_browser_app():
    port = browser_port()
    data_dir = Path(
        os.environ.get("DENG_TEST_DATA_DIR")
        or tempfile.mkdtemp(prefix="deng-browser-data-")
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    core = DengCore(
        model=FakeModel(),
        model_name="ct2-ckb-test",
        recorder=FakeRecorder(),
        player=lambda audio, rate: None,
        copier=lambda text: True,
    )
    confirm_log = os.environ.get("DENG_TEST_CONFIRM_LOG")
    settings = SecuritySettings(
        allowed_hosts=(f"127.0.0.1:{port}", f"localhost:{port}"),
    )
    return create_app(
        core,
        PROJECT_ROOT / "dist",
        settings=settings,
        session_secret=secrets.token_hex(32),
        confirmer=FakeConfirmer(Path(confirm_log) if confirm_log else None),
        sample_exporter=SampleExporter(data_dir),
    )


def main():
    uvicorn.run(
        create_browser_app(),
        host="127.0.0.1",
        port=browser_port(),
        access_log=False,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
