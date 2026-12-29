"""Locate or download the CTranslate2 checkpoint for packaged installs."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .models import Checkpoint, _from_directory

DEFAULT_MODEL_URL = (
    "https://github.com/jwtiyar/deng/releases/download/model-v3/"
    "deng-model-ct2-ckb.zip"
)


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resource_dir() -> Path:
    """Read-only bundled resources (dist/, models/, server/assets)."""
    if is_frozen():
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def user_data_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "deng"


def bundled_models_dir() -> Path:
    return resource_dir() / "models"


def user_models_dir() -> Path:
    return user_data_dir() / "models"


def sample_data_dir(asr_root: Path) -> Path:
    """Return the writable fine-tuning export directory for this install."""
    return (user_data_dir() if is_frozen() else asr_root) / "my_data"


def has_checkpoint(root: Path) -> bool:
    try:
        return any(
            path.name.startswith("ct2-ckb") and _from_directory(path, root) is not None
            for path in root.iterdir()
        )
    except OSError:
        return False


def default_asr_root() -> Path:
    """Pick the checkpoint root for this install.

    Frozen builds prefer the bundled model, then the per-user models dir.
    Source checkouts prefer ../kurdish-asr when it contains a checkpoint,
    otherwise fall back to the per-user models dir (the download target).
    """
    env_root = os.environ.get("DENG_ASR_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    if is_frozen():
        bundled = bundled_models_dir()
        if has_checkpoint(bundled):
            return bundled
        return user_models_dir()
    from .models import DEFAULT_ASR_ROOT

    if has_checkpoint(DEFAULT_ASR_ROOT):
        return DEFAULT_ASR_ROOT
    return user_models_dir()


def _report(progress: float, message: str) -> None:
    print(f"[deng] {message} ({progress:.0%})", flush=True)


def download_model(
    dest_root: Path,
    url: str = DEFAULT_MODEL_URL,
    progress=None,
) -> Checkpoint:
    """Download and extract the ct2-ckb checkpoint into dest_root."""
    dest_root.mkdir(parents=True, exist_ok=True)
    report = progress or (lambda frac, msg: _report(frac, msg))
    last_percent = [-1]

    def throttled(frac: float, msg: str) -> None:
        percent = int(frac * 100)
        if progress is None and percent == last_percent[0]:
            return
        last_percent[0] = percent
        report(frac, msg)

    with tempfile.TemporaryDirectory(prefix="deng-model-") as tmp:
        archive = Path(tmp) / "model.zip"
        throttled(0.0, "Downloading Sorani ASR model")
        with urllib.request.urlopen(url, timeout=60) as response:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            with archive.open("wb") as out:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        throttled(0.9 * downloaded / total, "Downloading Sorani ASR model")
        throttled(0.92, "Extracting model")
        extract_dir = Path(tmp) / "extracted"
        extract_dir.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(extract_dir)

        candidates = [
            path
            for path in extract_dir.rglob("*")
            if path.is_dir() and path.name.startswith("ct2-ckb")
        ]
        valid = [path for path in candidates if _from_directory(path) is not None]
        if not valid:
            # Archive may contain the checkpoint files at its root.
            flat = _from_directory(extract_dir)
            if flat is not None:
                target = dest_root / "ct2-ckb"
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(extract_dir, target)
                checkpoint = _from_directory(target, dest_root)
                assert checkpoint is not None
                throttled(1.0, "Model ready")
                return checkpoint
            raise FileNotFoundError(
                "Model archive did not contain a valid ct2-ckb checkpoint"
            )
        source = max(valid, key=lambda p: len(p.parts))
        target = dest_root / source.name
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(source), target)
        checkpoint = _from_directory(target, dest_root)
        if checkpoint is None:
            raise FileNotFoundError("Extracted checkpoint failed validation")
        throttled(1.0, "Model ready")
        return checkpoint


def ensure_checkpoint(
    model_dir: Path | None,
    asr_root: Path | None,
    url: str = DEFAULT_MODEL_URL,
    progress=None,
) -> tuple[Checkpoint, Path]:
    """Resolve a checkpoint, downloading the default model when missing."""
    from .models import resolve_checkpoint

    if model_dir is not None:
        checkpoint = resolve_checkpoint(model_dir, asr_root or default_asr_root())
        return checkpoint, asr_root or default_asr_root()

    root = Path(asr_root).expanduser() if asr_root else default_asr_root()
    try:
        return resolve_checkpoint(None, root), root
    except FileNotFoundError:
        url = os.environ.get("DENG_MODEL_URL", url)
        if (
            is_frozen()
            or os.environ.get("DENG_AUTO_MODEL")
            or os.environ.get("DENG_MODEL_URL")
            or (asr_root is None and root == user_models_dir())
        ):
            checkpoint = download_model(root, url, progress)
            return checkpoint, root
        raise
