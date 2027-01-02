"""Locate or download the CTranslate2 checkpoint and TinyASR models."""

from __future__ import annotations

import contextlib
import errno
import gzip
import os
import re
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .model_store import safe_extract_zip, validate_tzf_file
from .models import Checkpoint, _from_directory

DEFAULT_MODEL_URL = (
    "https://github.com/jwtiyar/deng/releases/download/model-v3/"
    "deng-model-ct2-ckb.zip"
)
_TINYASR_KU_URL = (
    "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/ku.tzf.gz"
)
_TINYASR_CKB_SHORT_URL = (
    "https://github.com/jwtiyar/deng/releases/download/models-tinyasr-v1/ckb-short.tzf.gz"
)
_TINYASR_BLEND_URL = (
    "https://github.com/jwtiyar/deng/releases/download/models-tinyasr-v1/"
    "ku-blend-0.85.tzf.gz"
)


@dataclass(frozen=True)
class ModelPreset:
    """A downloadable model advertised in the Models tab."""

    id: str
    name: str
    format: str  # "ct2" or "tinyasr"
    size_label: str
    description: str
    filename: str = ""
    url: str = ""


MODEL_CATALOG: tuple[ModelPreset, ...] = (
    ModelPreset(
        id="ct2-ckb",
        name="Whisper Small CKB",
        format="ct2",
        size_label="~215 MB",
        description=(
            "Best accuracy on short read speech; slower on CPU. Degrades on "
            "long recordings — prefer a TinyASR model for long audio."
        ),
        url=DEFAULT_MODEL_URL,
    ),
    ModelPreset(
        id="ku",
        name="TinyASR ku (Telegram)",
        format="tinyasr",
        size_label="~37 MB",
        description=(
            "Fastest. Best TinyASR for read speech & rare words; can drop "
            "short greetings."
        ),
        filename="ku.tzf",
        url=_TINYASR_KU_URL,
    ),
    ModelPreset(
        id="ckb-short",
        name="TinyASR ckb-short (Fine-tuned)",
        format="tinyasr",
        size_label="~37 MB",
        description=(
            "Fastest. Best for very short greetings; some drift on read "
            "speech & rare words."
        ),
        filename="ckb-short.tzf",
        url=_TINYASR_CKB_SHORT_URL,
    ),
    ModelPreset(
        id="ku-blend-0.85",
        name="TinyASR ku-blend-0.85 (Soup)",
        format="tinyasr",
        size_label="~37 MB",
        description=(
            "Fastest. Best all-rounder for dictation & long audio (lowest WER "
            "on 4-min streams); small read-speech cost."
        ),
        filename="ku-blend-0.85.tzf",
        url=_TINYASR_BLEND_URL,
    ),
)


def preset_dest_path(preset: ModelPreset, models_dir: Path) -> Path:
    """Local install target for a catalog preset inside models_dir."""
    models_dir = Path(models_dir)
    if preset.format == "tinyasr":
        return models_dir / "tinyasr-ku" / preset.filename
    return models_dir / preset.id


def preset_installed(
    preset: ModelPreset,
    models_dir: Path,
    asr_root: Path | None = None,
) -> bool:
    """Check whether a catalog preset is already available locally."""
    models_dir = Path(models_dir)
    if preset.format == "tinyasr":
        return preset_dest_path(preset, models_dir).is_file()
    if _from_directory(preset_dest_path(preset, models_dir)) is not None:
        return True
    return asr_root is not None and has_checkpoint(Path(asr_root))


def describe_model_entry(name: str, path: Path | None = None) -> str:
    """Return the catalog "best for" description for an installed model, or ""."""
    file_name = Path(path).name if path is not None else ""
    for preset in MODEL_CATALOG:
        if preset.format == "tinyasr":
            if name == Path(preset.filename).stem or file_name == preset.filename:
                return preset.description
        elif name.startswith(preset.id):
            return preset.description
    return ""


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


class DownloadCancelled(Exception):
    """Raised inside a download when the user cancels it."""


_READ_CHUNK = 1 << 16  # 64 KiB keeps cancellation checks frequent
_READ_TIMEOUT = 15.0  # seconds the socket may stall before the download aborts
MAX_DOWNLOAD_BYTES = 1 << 30  # 1 GiB cap on streamed HTTP model downloads
MAX_TZF_UNPACK_BYTES = 256 * (1 << 20)  # 256 MiB cap on decompressed .tzf files


def _validate_download_url(url: str, *, allow_local: bool = True) -> None:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme == "https":
        return
    if scheme == "http" and os.environ.get("DENG_ALLOW_HTTP_MODEL_URL") == "1":
        return
    if allow_local and scheme == "file" and os.environ.get("DENG_ALLOW_LOCAL_MODEL_URL") == "1":
        return
    raise ValueError(f"Refusing non-HTTPS model download URL: {url}")


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        _validate_download_url(newurl, allow_local=False)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_chunk(response, cancelled):
    """Read the next transfer chunk.

    Prefers read1(), which returns after a single underlying recv, so a
    trickling server cannot hold the loop hostage for a whole chunk.
    A stalled server makes the socket timeout fire instead of blocking
    forever; if the user cancelled meanwhile, report that instead of a
    generic error so the dialog never sticks on "Cancelling…".
    """
    try:
        try:
            chunk = response.read1(_READ_CHUNK)
        except AttributeError:  # non-http response objects lack read1()
            chunk = response.read(_READ_CHUNK)
    except TimeoutError:
        if cancelled():
            raise DownloadCancelled() from None
        raise
    return chunk


def _open_url(url: str, timeout: float):
    """Open a URL through the HTTPS-only redirect opener."""
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    return opener.open(url, timeout=timeout)


def _open_response(url, cancelled):
    """Open a download connection, honoring a pending cancellation.

    urlopen covers connection establishment and header retrieval; a
    cancel there must still surface as a cancellation, not a failure.
    """
    if cancelled():
        raise DownloadCancelled()
    _validate_download_url(url)
    try:
        return _open_url(url, timeout=_READ_TIMEOUT)
    except urllib.error.URLError as exc:
        # urlopen wraps socket timeouts in URLError; a pending cancel must
        # still surface as a cancellation, not a download failure.
        if isinstance(exc.reason, TimeoutError) and cancelled():
            raise DownloadCancelled() from None
        raise
    except TimeoutError:
        if cancelled():
            raise DownloadCancelled() from None
        raise


_INSTALL_LOCKS_GUARD = threading.Lock()
_INSTALL_LOCKS: dict[Path, threading.Lock] = {}


@contextlib.contextmanager
def _install_lock(target: Path, should_cancel=None):
    """Serialize installs targeting the same checkpoint path across threads and processes."""
    import time

    def cancelled() -> bool:
        return should_cancel is not None and should_cancel()

    key = target.expanduser().resolve()
    with _INSTALL_LOCKS_GUARD:
        thread_lock = _INSTALL_LOCKS.setdefault(key, threading.Lock())
    while not thread_lock.acquire(timeout=0.05):
        if cancelled():
            raise DownloadCancelled()
    lock_path = target.with_name(f".{target.name}.deng.lock")
    try:
        lock_file = lock_path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                lock_file.seek(0)
                if lock_path.stat().st_size == 0:
                    lock_file.write(b"\x00")
                    lock_file.flush()
                    lock_file.seek(0)
                while True:
                    try:
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                            raise
                        if cancelled():
                            raise DownloadCancelled()
                        time.sleep(0.05)
            else:
                import fcntl

                while True:
                    try:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if cancelled():
                            raise DownloadCancelled()
                        time.sleep(0.05)
            try:
                yield
            finally:
                if os.name == "nt":
                    import msvcrt

                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            lock_file.close()
    finally:
        thread_lock.release()


def _is_owned_backup_name(name: str, target_name: str) -> bool:
    canonical = f"{target_name}.deng-old"
    return name == canonical or bool(
        re.fullmatch(rf"\.{re.escape(target_name)}\.deng-old-[0-9a-f]{{8}}", name)
    )


def _write_swap_journal(journal_path: Path, backup_names: list[str]) -> None:
    deduped = list(dict.fromkeys(backup_names))
    if not deduped:
        try:
            journal_path.unlink(missing_ok=True)
        except OSError:
            pass
        return
    tmp = journal_path.with_name(journal_path.name + f".{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text("\n".join(deduped) + "\n", encoding="utf-8")
    os.replace(tmp, journal_path)


def _read_swap_journal(journal_path: Path, target_name: str) -> list[str]:
    if journal_path.is_symlink() or not journal_path.is_file():
        return []
    lines = journal_path.read_text(encoding="utf-8").splitlines()
    return [n.strip() for n in lines if _is_owned_backup_name(n.strip(), target_name)]


def _commit_install(
    source: Path,
    target: Path,
    should_cancel=None,
    *,
    validate_dest_root: Path | None = None,
) -> Checkpoint | None:
    """Install a checkpoint at target without ever losing the previous one.

    The new model is staged on the destination filesystem and swapped in
    with atomic renames: the previous model is renamed aside first (with a
    journal file recording ownership), staged data is renamed into place,
    and the backup is removed only once the new model is installed. A
    previous swap interrupted between the two renames is recovered only
    when the journal confirms we own the backup.
    """

    def cancelled() -> bool:
        return should_cancel is not None and should_cancel()

    def _copy_file(src: str, dst: str) -> str:
        with open(src, "rb") as reader, open(dst, "wb") as writer:
            while True:
                if cancelled():
                    raise DownloadCancelled()
                chunk = reader.read(1 << 20)
                if not chunk:
                    break
                writer.write(chunk)
        shutil.copystat(src, dst)
        return dst

    if cancelled():
        raise DownloadCancelled()

    canonical_backup = target.with_name(target.name + ".deng-old")
    journal_path = target.with_name(f".{target.name}.deng-swap")
    # Recover any interrupted swap before staging so a disk-full staging error
    # cannot leave the previous valid checkpoint stranded in its backup.
    with _install_lock(target, should_cancel=should_cancel):
        if cancelled():
            raise DownloadCancelled()
        owned_backup_names = _read_swap_journal(journal_path, target.name)
        if owned_backup_names and not target.is_symlink() and not target.exists():
            for owned_name in reversed(owned_backup_names):
                owned_backup = target.with_name(owned_name)
                if (
                    not owned_backup.is_symlink()
                    and owned_backup.exists()
                    and _from_directory(owned_backup) is not None
                ):
                    os.rename(owned_backup, target)
                    _write_swap_journal(
                        journal_path, [n for n in owned_backup_names if n != owned_name]
                    )
                    break
    staged = Path(tempfile.mkdtemp(prefix=f".deng-new-{target.name}-", dir=target.parent))
    try:
        copy_fn = _copy_file if should_cancel is not None else shutil.copy2
        shutil.copytree(source, staged, dirs_exist_ok=True, copy_function=copy_fn)
        if cancelled():
            raise DownloadCancelled()
        with _install_lock(target, should_cancel=should_cancel):
            if cancelled():
                raise DownloadCancelled()
            # Only recover/clean backups explicitly owned by our swap journal.
            # Recover newest valid backup first so an obsolete earlier backup
            # is never promoted ahead of a newer one.
            remaining_backups: list[str] = []
            owned_backup_names = _read_swap_journal(journal_path, target.name)
            if owned_backup_names:
                recovered_name: str | None = None
                if not target.is_symlink() and not target.exists():
                    for owned_name in reversed(owned_backup_names):
                        owned_backup = target.with_name(owned_name)
                        if (
                            not owned_backup.is_symlink()
                            and owned_backup.exists()
                            and _from_directory(owned_backup) is not None
                        ):
                            os.rename(owned_backup, target)
                            recovered_name = owned_name
                            break
                target_is_valid_dir = (
                    not target.is_symlink()
                    and target.is_dir()
                    and _from_directory(target) is not None
                )
                for owned_name in owned_backup_names:
                    if owned_name == recovered_name:
                        continue
                    owned_backup = target.with_name(owned_name)
                    if owned_backup.is_symlink() or not owned_backup.exists():
                        continue
                    if target_is_valid_dir:
                        if owned_backup.is_dir():
                            try:
                                shutil.rmtree(owned_backup)
                            except OSError:
                                pass
                        if not owned_backup.exists():
                            continue
                    # Keep tracking backups that could not be cleaned up or
                    # while target is invalid / a symlink.
                    remaining_backups.append(owned_name)
                _write_swap_journal(journal_path, remaining_backups)
            if cancelled():
                raise DownloadCancelled()
            if target.is_symlink() or (target.exists() and not target.is_dir()):
                raise NotADirectoryError(
                    f"Refusing to replace non-directory checkpoint destination: {target}"
                )
            backup: Path | None = None
            if target.is_dir():
                if not canonical_backup.is_symlink() and not canonical_backup.exists():
                    backup = canonical_backup
                else:
                    backup = target.with_name(f".{target.name}.deng-old-{uuid.uuid4().hex[:8]}")
                _write_swap_journal(journal_path, [*remaining_backups, backup.name])
                try:
                    os.rename(target, backup)
                except Exception:
                    _write_swap_journal(journal_path, remaining_backups)
                    raise
            swapped = False
            validated: Checkpoint | None = None
            try:
                os.rename(staged, target)
                swapped = True
                # Validate while still holding the install lock and before
                # removing the backup so a validation failure restores it.
                if validate_dest_root is not None:
                    validated = _from_directory(target, validate_dest_root)
                    if validated is None:
                        raise FileNotFoundError("Extracted checkpoint failed validation")
            except Exception:
                if swapped and not target.is_symlink() and target.is_dir():
                    try:
                        os.rename(target, staged)
                    except OSError:
                        pass
                if backup is not None and backup.is_dir() and not target.exists():
                    os.rename(backup, target)
                next_journal = (
                    [*remaining_backups, backup.name]
                    if backup is not None and backup.exists()
                    else remaining_backups
                )
                _write_swap_journal(journal_path, next_journal)
                raise
            # The new model is in place and validated; clean up our backup
            # best-effort and retain any unremoved backup names in the journal.
            if backup is not None and backup.is_dir():
                try:
                    shutil.rmtree(backup)
                except OSError:
                    remaining_backups.append(backup.name)
            try:
                _write_swap_journal(journal_path, remaining_backups)
            except OSError:
                pass
            return validated
    finally:
        if staged.exists():
            try:
                shutil.rmtree(staged)
            except OSError:
                pass


def download_model(
    dest_root: Path,
    url: str = DEFAULT_MODEL_URL,
    progress=None,
    should_cancel=None,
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

    def cancelled() -> bool:
        return should_cancel is not None and should_cancel()

    with tempfile.TemporaryDirectory(prefix="deng-model-") as tmp:
        archive = Path(tmp) / "model.zip"
        throttled(0.0, "Downloading Sorani ASR model")
        with _open_response(url, cancelled) as response:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            with archive.open("wb") as out:
                while True:
                    if cancelled():
                        raise DownloadCancelled()
                    chunk = _read_chunk(response, cancelled)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if downloaded > MAX_DOWNLOAD_BYTES:
                        raise ValueError(
                            f"Model download exceeds maximum size ({MAX_DOWNLOAD_BYTES} bytes)."
                        )
                    if total:
                        throttled(0.9 * downloaded / total, "Downloading Sorani ASR model")
        throttled(0.92, "Extracting model")
        if cancelled():
            raise DownloadCancelled()
        extract_dir = Path(tmp) / "extracted"
        extract_dir.mkdir()
        safe_extract_zip(
            archive,
            extract_dir,
            should_cancel=cancelled,
            cancel_exc=DownloadCancelled,
        )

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
                if cancelled():
                    raise DownloadCancelled()
                target = dest_root / "ct2-ckb"
                checkpoint = _commit_install(
                    extract_dir,
                    target,
                    should_cancel=should_cancel,
                    validate_dest_root=dest_root,
                )
                assert checkpoint is not None
                throttled(1.0, "Model ready")
                return checkpoint
            raise FileNotFoundError(
                "Model archive did not contain a valid ct2-ckb checkpoint"
            )
        source = max(valid, key=lambda p: len(p.parts))
        if cancelled():
            raise DownloadCancelled()
        target = dest_root / source.name
        checkpoint = _commit_install(
            source,
            target,
            should_cancel=should_cancel,
            validate_dest_root=dest_root,
        )
        if checkpoint is None:
            raise FileNotFoundError("Extracted checkpoint failed validation")
        throttled(1.0, "Model ready")
        return checkpoint


def download_tzf_model(
    url: str,
    dest_path: Path,
    progress=None,
    should_cancel=None,
) -> Path:
    """Download a TinyASR .tzf(.gz) model and install it atomically at dest_path."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    report = progress or (lambda frac, msg: _report(frac, msg))

    def cancelled() -> bool:
        return should_cancel is not None and should_cancel()

    fd, tmp_name = tempfile.mkstemp(prefix=".deng-tzf-", suffix=".tzf", dir=dest_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    candidate = tmp_path
    try:
        report(0.0, "Downloading TinyASR model")
        head = b""
        with _open_response(url, cancelled) as response:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            with tmp_path.open("wb") as out:
                while True:
                    if cancelled():
                        raise DownloadCancelled()
                    chunk = _read_chunk(response, cancelled)
                    if not chunk:
                        break
                    if len(head) < 2:
                        # Incremental reads can split the gzip signature
                        # across chunks; accumulate it.
                        head = (head + chunk)[:2]
                    out.write(chunk)
                    downloaded += len(chunk)
                    if downloaded > MAX_DOWNLOAD_BYTES:
                        raise ValueError(
                            f"TinyASR download exceeds maximum size ({MAX_DOWNLOAD_BYTES} bytes)."
                        )
                    if total:
                        report(0.9 * downloaded / total, "Downloading TinyASR model")
        if head == b"\x1f\x8b":
            if cancelled():
                raise DownloadCancelled()
            report(0.92, "Unpacking TinyASR model")
            fd2, out_name = tempfile.mkstemp(
                prefix=".deng-tzf-", suffix=".tzf", dir=dest_path.parent
            )
            os.close(fd2)
            unpacked = Path(out_name)
            try:
                unpacked_bytes = 0
                with gzip.open(tmp_path, "rb") as src, unpacked.open("wb") as out:
                    while True:
                        if cancelled():
                            raise DownloadCancelled()
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        unpacked_bytes += len(chunk)
                        if unpacked_bytes > MAX_TZF_UNPACK_BYTES:
                            raise ValueError(
                                f"Unpacked TinyASR model exceeds maximum size ({MAX_TZF_UNPACK_BYTES} bytes)."
                            )
                        out.write(chunk)
                tmp_path.unlink()
                candidate = unpacked
                if cancelled():
                    raise DownloadCancelled()
            except Exception:
                unpacked.unlink(missing_ok=True)
                raise
        report(0.97, "Validating TinyASR model")
        validate_tzf_file(candidate)
        # Last cooperative checkpoint: after this the model is committed.
        if cancelled():
            raise DownloadCancelled()
        report(0.99, "Installing TinyASR model")
        os.replace(candidate, dest_path)
    except Exception:
        candidate.unlink(missing_ok=True)
        if candidate != tmp_path:
            tmp_path.unlink(missing_ok=True)
        raise
    report(1.0, "TinyASR model ready")
    return dest_path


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
