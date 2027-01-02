"""User-managed model store supporting CTranslate2 directories/ZIPs and GGUF files."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .models import _REQUIRED_FILES, _from_directory

ModelFormat = Literal["ct2", "gguf", "tinyasr"]

_GGUF_MAGIC = b"GGUF"
_GGUF_SUPPORTED_VERSIONS = (2, 3)
_TZF_MAGIC = b"TZF"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ACTIVE_MODEL_FILE = "active_model.json"


class ModelStoreError(Exception):
    """Actionable error raised when validating, importing, or deleting a model."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class ModelEntry:
    name: str
    format: ModelFormat
    path: Path
    size_bytes: int
    managed: bool


def _sanitize_name(raw: str, fallback: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("-", raw.strip()).strip(".-_")
    return cleaned or fallback


def _unique_dest(dest_root: Path, base: str, suffix: str = "") -> Path:
    candidate = dest_root / f"{base}{suffix}"
    if not candidate.exists():
        return candidate
    for idx in range(2, 1000):
        numbered = dest_root / f"{base}-{idx}{suffix}"
        if not numbered.exists():
            return numbered
    raise ModelStoreError(f"Could not pick a unique destination name for {base}{suffix}.")


def _dir_size(path: Path) -> int:
    total = 0
    for item in path.iterdir():
        if item.is_file() and not item.is_symlink():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def validate_ct2_dir(path: Path) -> Path:
    """Validate a CTranslate2 checkpoint directory and return its resolved path."""
    ckpt = _from_directory(Path(path).expanduser())
    if ckpt is None:
        needed = ", ".join(_REQUIRED_FILES)
        raise ModelStoreError(
            f"Invalid CTranslate2 folder: expected regular files ({needed}) in {path}."
        )
    return ckpt.path


def validate_tzf_file(path: Path) -> Path:
    """Validate a TinyASR TZF1-TZF9 file header and return its resolved path."""
    candidate = Path(path).expanduser()
    if candidate.is_symlink() or not candidate.is_file():
        raise ModelStoreError(f"TinyASR model must be a regular local file: {path}")
    resolved = candidate.resolve(strict=True)
    if resolved.suffix.lower() != ".tzf":
        raise ModelStoreError("Expected a .tzf TinyASR model file.")
    try:
        with resolved.open("rb") as fh:
            header = fh.read(4)
    except OSError as exc:
        raise ModelStoreError(f"Could not read TinyASR file: {exc}") from exc
    if len(header) < 4 or header[:3] != _TZF_MAGIC or not (ord("1") <= header[3] <= ord("9")):
        raise ModelStoreError("Invalid TinyASR header (expected TZF1-TZF9).")
    return resolved


def validate_gguf_file(path: Path) -> Path:
    """Validate a transcribe.cpp GGUF v2/v3 file header and return its resolved path."""
    candidate = Path(path).expanduser()
    if candidate.is_symlink() or not candidate.is_file():
        raise ModelStoreError(f"GGUF model must be a regular local file: {path}")
    resolved = candidate.resolve(strict=True)
    if resolved.suffix.lower() != ".gguf":
        raise ModelStoreError(
            "Expected a .gguf file (transcribe.cpp format). "
            "Legacy whisper.cpp .bin files are not supported."
        )
    try:
        with resolved.open("rb") as fh:
            header = fh.read(16)
    except OSError as exc:
        raise ModelStoreError(f"Could not read GGUF file: {exc}") from exc
    if len(header) < 16 or header[:4] != _GGUF_MAGIC:
        raise ModelStoreError(
            "Invalid GGUF header (missing GGUF magic bytes). "
            "Only transcribe.cpp GGUF v2/v3 files are supported."
        )
    version = struct.unpack_from("<I", header, 4)[0]
    tensor_count = struct.unpack_from("<Q", header, 8)[0]
    if version not in _GGUF_SUPPORTED_VERSIONS:
        raise ModelStoreError(
            f"Unsupported GGUF version {version}. Expected version 2 or 3."
        )
    if tensor_count == 0:
        raise ModelStoreError("Invalid GGUF file: tensor count is zero.")
    return resolved


def import_ct2_dir(src: Path, dest_root: Path) -> ModelEntry:
    """Copy a validated CTranslate2 checkpoint folder into the managed models directory."""
    resolved_src = validate_ct2_dir(src)
    dest_root = Path(dest_root).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    base = _sanitize_name(resolved_src.name, "ct2-model")
    dest = _unique_dest(dest_root, base)

    staging = Path(tempfile.mkdtemp(prefix=".deng-import-", dir=dest_root))
    try:
        allowed = (*_REQUIRED_FILES, "tokenizer.json")
        for name in allowed:
            file_src = resolved_src / name
            if file_src.is_file() and not file_src.is_symlink():
                shutil.copy2(file_src, staging / name)
        os.replace(staging, dest)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return ModelEntry(
        name=dest.name,
        format="ct2",
        path=dest,
        size_bytes=_dir_size(dest),
        managed=True,
    )


def _safe_zip_member(member: zipfile.ZipInfo, root: Path) -> Path:
    name = member.filename
    if name.startswith(("/", "\\")) or "\\" in name:
        raise ModelStoreError(f"Refusing unsafe ZIP entry path: {name}")
    parts = Path(name).parts
    if any(part == ".." for part in parts):
        raise ModelStoreError(f"Refusing unsafe ZIP entry path: {name}")
    mode = (member.external_attr >> 16) & 0o170000
    if mode == 0o120000:
        raise ModelStoreError(f"Refusing symlink inside ZIP archive: {name}")
    target = (root / name).resolve()
    if root not in target.parents and target != root:
        raise ModelStoreError(f"ZIP entry escapes destination directory: {name}")
    return target


MAX_ZIP_EXTRACT_BYTES = 2 * (1 << 30)  # 2 GiB total uncompressed limit
MAX_ZIP_MEMBERS = 1024  # prevent inode exhaustion from many empty entries


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    should_cancel=None,
    cancel_exc=None,
    max_bytes: int = MAX_ZIP_EXTRACT_BYTES,
    max_members: int = MAX_ZIP_MEMBERS,
) -> None:
    """Extract a ZIP archive safely, blocking traversal, symlinks, and bombs."""
    dest_resolved = Path(dest_dir).resolve()
    total_written = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.infolist()
            if len(members) > max_members:
                raise ModelStoreError(
                    f"ZIP archive has too many entries ({len(members)} > {max_members})."
                )
            for member in members:
                if should_cancel is not None and should_cancel():
                    if cancel_exc is not None:
                        raise cancel_exc()
                    raise ModelStoreError("ZIP extraction cancelled.")
                target = _safe_zip_member(member, dest_resolved)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src_fh, target.open("wb") as dst_fh:
                    while True:
                        if should_cancel is not None and should_cancel():
                            if cancel_exc is not None:
                                raise cancel_exc()
                            raise ModelStoreError("ZIP extraction cancelled.")
                        chunk = src_fh.read(1 << 20)
                        if not chunk:
                            break
                        total_written += len(chunk)
                        if total_written > max_bytes:
                            raise ModelStoreError(
                                f"ZIP archive exceeds maximum uncompressed size ({max_bytes} bytes)."
                            )
                        dst_fh.write(chunk)
    except zipfile.BadZipFile as exc:
        raise ModelStoreError("Selected file is not a valid ZIP archive.") from exc


def import_ct2_zip(src_zip: Path, dest_root: Path) -> ModelEntry:
    """Safely extract and import a CTranslate2 checkpoint from a ZIP archive."""
    zip_path = Path(src_zip).expanduser()
    if zip_path.is_symlink() or not zip_path.is_file():
        raise ModelStoreError(f"ZIP archive must be a regular local file: {src_zip}")
    dest_root = Path(dest_root).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    base = _sanitize_name(zip_path.stem, "ct2-model")
    dest = _unique_dest(dest_root, base)

    staging = Path(tempfile.mkdtemp(prefix=".deng-zip-", dir=dest_root))
    try:
        safe_extract_zip(zip_path, staging)

        # Allow either root-level checkpoint files or a single nested folder.
        if _from_directory(staging) is not None:
            ckpt_dir = staging
        else:
            children = [p for p in staging.iterdir() if p.is_dir()]
            if len(children) == 1 and _from_directory(children[0]) is not None:
                ckpt_dir = children[0]
            else:
                needed = ", ".join(_REQUIRED_FILES)
                raise ModelStoreError(
                    f"ZIP archive must contain a CTranslate2 checkpoint ({needed})."
                )
        final_dir = Path(tempfile.mkdtemp(prefix=".deng-ct2-", dir=dest_root))
        try:
            for name in (*_REQUIRED_FILES, "tokenizer.json"):
                f = ckpt_dir / name
                if f.is_file() and not f.is_symlink():
                    shutil.copy2(f, final_dir / name)
            os.replace(final_dir, dest)
        except Exception:
            shutil.rmtree(final_dir, ignore_errors=True)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return ModelEntry(
        name=dest.name,
        format="ct2",
        path=dest,
        size_bytes=_dir_size(dest),
        managed=True,
    )


def import_gguf_file(src: Path, dest_root: Path) -> ModelEntry:
    """Validate and copy a transcribe.cpp GGUF model into the managed models directory."""
    resolved_src = validate_gguf_file(src)
    dest_root = Path(dest_root).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    base = _sanitize_name(resolved_src.stem, "model")
    dest = _unique_dest(dest_root, base, ".gguf")

    fd, tmp_name = tempfile.mkstemp(prefix=".deng-gguf-", suffix=".tmp", dir=dest_root)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(resolved_src, tmp_path)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return ModelEntry(
        name=dest.stem,
        format="gguf",
        path=dest,
        size_bytes=dest.stat().st_size,
        managed=True,
    )


def _scan_dir(root: Path, *, managed: bool, ct2_prefix: str | None = None) -> list[ModelEntry]:
    entries: list[ModelEntry] = []
    if not root.is_dir():
        return entries
    resolved_root = root.resolve()
    for item in sorted(resolved_root.iterdir(), key=lambda p: p.name.lower()):
        if item.name.startswith(".") or item.is_symlink():
            continue
        if item.is_dir():
            if ct2_prefix is not None and not item.name.startswith(ct2_prefix):
                continue
            ckpt = _from_directory(item, resolved_root)
            if ckpt is not None:
                entries.append(
                    ModelEntry(
                        name=ckpt.name,
                        format="ct2",
                        path=ckpt.path,
                        size_bytes=_dir_size(ckpt.path),
                        managed=managed,
                    )
                )
        elif item.is_file() and item.suffix.lower() == ".tzf":
            try:
                tzf_path = validate_tzf_file(item)
            except ModelStoreError:
                continue
            entries.append(
                ModelEntry(
                    name=tzf_path.stem,
                    format="tinyasr",
                    path=tzf_path,
                    size_bytes=tzf_path.stat().st_size,
                    managed=managed,
                )
            )
        elif item.is_file() and item.suffix.lower() == ".gguf":
            try:
                gguf_path = validate_gguf_file(item)
            except ModelStoreError:
                continue
            entries.append(
                ModelEntry(
                    name=gguf_path.stem,
                    format="gguf",
                    path=gguf_path,
                    size_bytes=gguf_path.stat().st_size,
                    managed=managed,
                )
            )
    return entries


def list_models(models_dir: Path, asr_root: Path | None = None) -> list[ModelEntry]:
    """List managed user models and read-only models from the workspace ASR root."""
    seen: set[Path] = set()
    result: list[ModelEntry] = []
    for entry in _scan_dir(models_dir, managed=True):
        seen.add(entry.path.resolve())
        result.append(entry)
    tinyasr_sub = Path(models_dir).expanduser() / "tinyasr-ku"
    if tinyasr_sub.is_dir() and not tinyasr_sub.is_symlink():
        for entry in _scan_dir(tinyasr_sub, managed=False):
            if entry.format == "tinyasr" and entry.path.resolve() not in seen:
                seen.add(entry.path.resolve())
                result.append(entry)
    if asr_root is not None and asr_root.is_dir():
        for entry in _scan_dir(asr_root, managed=False, ct2_prefix="ct2-ckb"):
            if entry.path.resolve() not in seen:
                seen.add(entry.path.resolve())
                result.append(entry)
        gguf_sub = asr_root / "gguf"
        if gguf_sub.is_dir() and not gguf_sub.is_symlink():
            for entry in _scan_dir(gguf_sub, managed=False):
                if entry.format == "gguf" and entry.path.resolve() not in seen:
                    seen.add(entry.path.resolve())
                    result.append(entry)
    return result


def can_delete(
    entry: ModelEntry,
    models_dir: Path,
    active_path: Path | None = None,
) -> bool:
    """Return True when entry satisfies all deletion eligibility rules."""
    if ".." in Path(str(models_dir)).parts or ".." in Path(str(entry.path)).parts:
        return False
    raw_root = Path(os.path.abspath(os.path.expanduser(str(models_dir))))
    raw_target = Path(os.path.abspath(os.path.expanduser(str(entry.path))))
    if raw_target.is_symlink() or (hasattr(raw_target, "is_junction") and raw_target.is_junction()):
        return False
    resolved_root = raw_root.resolve()
    relative: Path | None = None
    walk_root = raw_root
    for candidate_root in (raw_root, resolved_root):
        try:
            relative = raw_target.relative_to(candidate_root)
            walk_root = candidate_root
            break
        except ValueError:
            continue
    if relative is None or not relative.parts:
        return False
    probe = walk_root
    for part in relative.parts[:-1]:
        probe = probe / part
        if probe.is_symlink() or (hasattr(probe, "is_junction") and probe.is_junction()):
            return False
    resolved_target = raw_target.resolve()
    if resolved_target == resolved_root or not resolved_target.is_relative_to(resolved_root):
        return False
    if active_path is not None:
        resolved_active = Path(active_path).expanduser().resolve()
        if (
            resolved_active == resolved_target
            or resolved_target in resolved_active.parents
            or resolved_active in resolved_target.parents
        ):
            return False
    return True


def delete_managed_model(
    entry: ModelEntry,
    models_dir: Path,
    active_path: Path | None = None,
) -> None:
    """Delete an app-managed model inside models_dir. Never touches external or active models."""
    # Lexical absolute normalization (no symlink resolution): a relative
    # store root and an absolute entry path must still compare correctly,
    # or the symlink-component walk below would be skipped.
    if ".." in Path(str(models_dir)).parts or ".." in Path(str(entry.path)).parts:
        # Parent traversal can skip the symlink-component walk after
        # normalization and delete a different file than the entry names.
        raise ModelStoreError("Refusing to delete a path with parent traversal.")
    raw_root = Path(os.path.abspath(os.path.expanduser(str(models_dir))))
    raw_target = Path(os.path.abspath(os.path.expanduser(str(entry.path))))
    if raw_target.is_symlink() or (hasattr(raw_target, "is_junction") and raw_target.is_junction()):
        # A swapped entry must not redirect deletion at its target.
        raise ModelStoreError("Refusing to delete a symlinked model entry.")
    # A stale entry may no longer match its expected type: TinyASR/GGUF
    # models are files, CT2 models are folders.
    if entry.format in ("tinyasr", "gguf") and not raw_target.is_file():
        raise ModelStoreError(f"Model entry is not a file anymore; refusing to delete: {entry.path}")
    if entry.format == "ct2":
        if not raw_target.is_dir():
            raise ModelStoreError(f"Model entry is not a folder anymore; refusing to delete: {entry.path}")
        if not all(
            not (raw_target / fname).is_symlink() and (raw_target / fname).is_file()
            for fname in _REQUIRED_FILES
        ):
            raise ModelStoreError(
                f"Model folder is no longer a valid CTranslate2 checkpoint; refusing to delete: {entry.path}"
            )
    # A symlinked folder between the store root and the entry must not
    # redirect deletion at another in-store model. Match against either the
    # lexical root or the resolved root so OS-level temp prefixes (macOS
    # /var -> /private/var, Windows 8.3 short names) still match list_models()
    # output without skipping the intermediate-symlink walk inside the store.
    resolved_root = raw_root.resolve()
    relative: Path | None = None
    walk_root = raw_root
    for candidate_root in (raw_root, resolved_root):
        try:
            relative = raw_target.relative_to(candidate_root)
            walk_root = candidate_root
            break
        except ValueError:
            continue
    if relative is None or not relative.parts:
        # Not lexically inside the store: an external alias through a
        # symlink could otherwise resolve into the store and delete a real
        # in-store model.
        raise ModelStoreError("Only models in Deng's model folder can be deleted.")
    probe = walk_root
    for part in relative.parts[:-1]:
        probe = probe / part
        if probe.is_symlink() or (hasattr(probe, "is_junction") and probe.is_junction()):
            raise ModelStoreError("Refusing to delete through a symlinked folder.")
    resolved_target = raw_target.resolve()
    if resolved_target == resolved_root or not resolved_target.is_relative_to(resolved_root):
        raise ModelStoreError("Only models in Deng's model folder can be deleted.")
    if active_path is not None:
        resolved_active = Path(active_path).expanduser().resolve()
        # Refuse both directions: deleting a folder that contains the active
        # model, and deleting something inside the active model's directory.
        if (
            resolved_active == resolved_target
            or resolved_target in resolved_active.parents
            or resolved_active in resolved_target.parents
        ):
            raise ModelStoreError("Switch to another model before deleting the active model.")
    if resolved_target.is_dir():
        shutil.rmtree(resolved_target)
    elif resolved_target.is_file():
        resolved_target.unlink()
    else:
        raise ModelStoreError("Refusing to delete an unrecognized model entry.")


def load_active_model(data_dir: Path) -> ModelEntry | None:
    """Load the persisted active model selection if it still exists and is valid."""
    cfg_path = Path(data_dir).expanduser() / _ACTIVE_MODEL_FILE
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw_path = Path(str(data["path"])).expanduser()
        fmt = str(data["format"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    try:
        if fmt == "ct2":
            resolved = validate_ct2_dir(raw_path)
            size = _dir_size(resolved)
            name = resolved.name
        elif fmt == "gguf":
            resolved = validate_gguf_file(raw_path)
            size = resolved.stat().st_size
            name = resolved.stem
        elif fmt == "tinyasr":
            resolved = validate_tzf_file(raw_path)
            size = resolved.stat().st_size
            name = resolved.stem
        else:
            return None
    except ModelStoreError:
        return None
    return ModelEntry(name=name, format=fmt, path=resolved, size_bytes=size, managed=False)


def save_active_model(data_dir: Path, entry: ModelEntry) -> None:
    """Persist the active model path and format under the user data directory."""
    root = Path(data_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / _ACTIVE_MODEL_FILE
    payload = json.dumps(
        {"path": str(entry.path.resolve()), "format": entry.format},
        indent=2,
    )
    cfg_path.write_text(payload + "\n", encoding="utf-8")


def format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024 * 1024:
        return f"{num_bytes / (1024**3):.2f} GB"
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024**2):.0f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes} B"
