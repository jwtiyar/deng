"""Per-user app settings persisted in user_data_dir()/settings.json."""

from __future__ import annotations

import json
import os
import stat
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


def _expand_user(path: str | Path, description: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    try:
        return candidate.expanduser()
    except RuntimeError as exc:
        raise SettingsError(f"Could not resolve {description}: {exc}") from exc


_WINDOWS_LINK_REPARSE_TAGS = frozenset({0xA000000C, 0xA0000003})


def _is_link_or_reparse(info: os.stat_result) -> bool:
    if stat.S_ISLNK(info.st_mode):
        return True
    if os.name == "nt":
        tag = getattr(info, "st_reparse_tag", None)
        if tag is not None:
            # Allow cloud-sync reparse tags, but reject symlinks and junctions.
            return tag in _WINDOWS_LINK_REPARSE_TAGS
        reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        return bool(getattr(info, "st_file_attributes", 0) & reparse_attr)
    return False


def _reject_final_link(path: Path) -> None:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise SettingsError(f"Cannot inspect folder {path}: {exc}") from exc
    if _is_link_or_reparse(info):
        raise SettingsError("Sample clips folder cannot be a symlink or junction.")


def _resolve_candidate(path: Path) -> Path:
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise SettingsError(f"Cannot resolve folder {path}: {exc}") from exc


def settings_path(config_dir: Path) -> Path:
    return _expand_user(config_dir, "the settings folder") / SETTINGS_FILE


def load_settings(config_dir: Path) -> AppSettings:
    """Load settings from config_dir, falling back to defaults if missing or invalid."""
    try:
        path = settings_path(config_dir)
    except SettingsError:
        return AppSettings()
    try:
        if not path.is_file() or path.is_symlink():
            return AppSettings()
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
    root = _expand_user(config_dir, "the settings folder")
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


def canonical_sample_dir(raw_path: str | Path) -> Path:
    """Return a canonical sample path without creating it or checking writability.

    Ancestor components resolve in kernel order — each symlink resolves
    before a later ``..`` applies — so ``/data/link/../clips`` lands beside
    link's target, not beside the link. A final-component link is rejected
    on the user's own path before anything follows it.
    """
    text = str(raw_path).strip()
    if not text:
        raise SettingsError("Sample clips folder cannot be empty.")
    if "\x00" in text:
        raise SettingsError("Sample clips folder contains an invalid null byte.")
    expanded = _expand_user(text, "the sample clips folder")
    try:
        resolved = Path(os.path.realpath(os.fspath(expanded)))
    except (OSError, RuntimeError) as exc:
        raise SettingsError(f"Could not resolve the sample clips folder: {exc}") from exc
    final = expanded.name
    if final and final not in {os.curdir, os.pardir}:
        try:
            parent_real = Path(os.path.realpath(os.fspath(expanded.parent)))
        except (OSError, RuntimeError) as exc:
            raise SettingsError(f"Could not resolve the sample clips folder: {exc}") from exc
        _reject_final_link(parent_real / final)
    canonical = _resolve_candidate(resolved)
    _reject_final_link(canonical)
    return canonical


def validate_sample_dir(raw_path: str | Path) -> Path:
    """Return a writable canonical directory, rejecting a final-component link.

    Ancestor links are resolved before creation and the canonical destination is
    returned for persistence and export. A path that changes during validation is
    rejected rather than silently redirecting a later save.
    """
    canonical = canonical_sample_dir(raw_path)
    try:
        if canonical.exists() and not canonical.is_dir():
            raise SettingsError(f"Not a directory: {canonical}")
    except OSError as exc:
        raise SettingsError(f"Cannot inspect folder {canonical}: {exc}") from exc
    try:
        canonical.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SettingsError(f"Cannot create folder {canonical}: {exc}") from exc
    _reject_final_link(canonical)
    resolved = _resolve_candidate(canonical)
    if resolved != canonical:
        raise SettingsError("Sample clips folder changed during validation.")
    _reject_final_link(resolved)
    try:
        if not resolved.is_dir():
            raise SettingsError(f"Invalid folder: {resolved}")
    except OSError as exc:
        raise SettingsError(f"Cannot inspect folder {resolved}: {exc}") from exc
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=".deng-write-", dir=str(resolved)
        ) as probe:
            probe.write(b"\0")
    except OSError as exc:
        raise SettingsError(f"Folder is not writable: {resolved}") from exc
    return resolved


def effective_sample_dir(settings: AppSettings, default_dir: Path) -> Path:
    """Return the validated custom directory or the validated default directory."""
    if settings.sample_dir:
        try:
            return validate_sample_dir(settings.sample_dir)
        except SettingsError:
            pass
    return validate_sample_dir(default_dir)
