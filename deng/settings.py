"""Per-user app settings persisted in user_data_dir()/settings.json."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

SETTINGS_FILE = "settings.json"


class SettingsError(ValueError):
    """Raised when a user-supplied setting value is invalid."""


@dataclass(frozen=True)
class AppSettings:
    """User preferences stored locally on this device."""

    sample_dir: str | None = None
    share_samples_opt_in: bool = False


def settings_path(config_dir: Path) -> Path:
    return Path(config_dir).expanduser() / SETTINGS_FILE


def load_settings(config_dir: Path) -> AppSettings:
    """Load settings from config_dir, falling back to defaults if missing or invalid."""
    path = settings_path(config_dir)
    if not path.is_file() or path.is_symlink():
        return AppSettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return AppSettings()
    if not isinstance(raw, dict):
        return AppSettings()
    sample_dir_raw = raw.get("sample_dir")
    sample_dir = (
        sample_dir_raw.strip()
        if isinstance(sample_dir_raw, str) and sample_dir_raw.strip()
        else None
    )
    share_raw = raw.get("share_samples_opt_in")
    share = bool(share_raw) if isinstance(share_raw, bool) else False
    return AppSettings(sample_dir=sample_dir, share_samples_opt_in=share)


def save_settings(config_dir: Path, settings: AppSettings) -> Path:
    """Atomically persist settings to config_dir/settings.json."""
    root = Path(config_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    target = root / SETTINGS_FILE
    payload = {
        "sample_dir": settings.sample_dir,
        "share_samples_opt_in": False,
    }
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".settings-", suffix=".tmp", dir=str(root))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def validate_sample_dir(raw_path: str | Path) -> Path:
    """Validate and ensure a writable, non-symlink sample export directory."""
    text = str(raw_path).strip()
    if not text:
        raise SettingsError("Sample clips folder cannot be empty.")
    expanded = Path(text).expanduser()
    if expanded.is_symlink():
        raise SettingsError("Sample clips folder cannot be a symlink.")
    candidate = Path(os.path.abspath(os.fspath(expanded)))
    if candidate.exists() and not candidate.is_dir():
        raise SettingsError(f"Not a directory: {candidate}")
    try:
        candidate.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SettingsError(f"Cannot create folder {candidate}: {exc}") from exc
    if candidate.is_symlink() or not candidate.is_dir():
        raise SettingsError(f"Invalid folder: {candidate}")
    if not os.access(candidate, os.W_OK | os.X_OK):
        raise SettingsError(f"Folder is not writable: {candidate}")
    return candidate


def effective_sample_dir(settings: AppSettings, default_dir: Path) -> Path:
    """Return the validated custom sample directory or default_dir."""
    if settings.sample_dir:
        try:
            return validate_sample_dir(settings.sample_dir)
        except SettingsError:
            pass
    return Path(default_dir)
