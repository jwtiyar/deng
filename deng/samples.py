"""Explicit local export of one take to the kurdish-asr sample dataset."""

from __future__ import annotations

import hashlib
import os
import stat
import threading
import time
import wave
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np

from .core import MAX_SAMPLES, SAMPLE_RATE

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_HEADER = b"path\tsentence\tduration_s\traw_prediction\n"
_LOCK_NAME = ".deng-save.lock"
_SAVE_ERROR = "Sample could not be saved. Check the dataset folder and try again."
_METADATA_ERROR = "Sample metadata is invalid. Repair metadata.tsv before saving."
_DIR_FLAGS = (
    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
)
_BINARY_FLAG = getattr(os, "O_BINARY", 0)
_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


class SampleExportError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class SampleSave:
    filename: str
    relative_path: str
    duration_s: float
    total: int
    _metadata_existed: bool = field(default=False, repr=False, compare=False)
    _original_size: int = field(default=0, repr=False, compare=False)
    _metadata_identity: tuple[int, int] | None = field(default=None, repr=False, compare=False)
    _wav_identity: tuple[int, int] | None = field(default=None, repr=False, compare=False)
    _row_digest: str | None = field(default=None, repr=False, compare=False)


@contextmanager
def _owned_fd(fd: int) -> Iterator[int]:
    try:
        yield fd
    finally:
        os.close(fd)


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _is_link_or_reparse(info: os.stat_result) -> bool:
    if stat.S_ISLNK(info.st_mode):
        return True
    if os.name == "nt":
        if getattr(info, "st_reparse_tag", 0):
            return True
        if getattr(info, "st_file_attributes", 0) & _REPARSE_ATTR:
            return True
    return False


def _lock_windows_fd(fd: int, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise SampleExportError(_SAVE_ERROR)
            time.sleep(0.05)


def _unlock_windows_fd(fd: int) -> None:
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def _write_wav_fd(wav_fd: int, samples: np.ndarray) -> None:
    with os.fdopen(wav_fd, "wb") as raw_file:
        with wave.open(raw_file, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
            wav.writeframes(pcm.tobytes())


class SampleExporter:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(os.path.abspath(os.fspath(Path(data_dir).expanduser())))
        try:
            info = os.lstat(self.data_dir)
        except OSError as exc:
            raise SampleExportError("Sample dataset folder is unavailable.") from exc
        if _is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
            raise SampleExportError("Sample dataset folder is unavailable.")
        self._root_identity = _identity(info)
        self._root_resolved = self.data_dir.resolve(strict=True)
        self._lock = threading.Lock()

    def _open_root(self) -> int:
        fd = os.open(self.data_dir, _DIR_FLAGS)
        try:
            opened = os.fstat(fd)
            current = os.lstat(self.data_dir)
            if (
                not stat.S_ISDIR(opened.st_mode)
                or _is_link_or_reparse(current)
                or _identity(opened) != self._root_identity
                or _identity(current) != self._root_identity
            ):
                raise SampleExportError("Sample dataset folder is unavailable.")
            return fd
        except Exception:
            os.close(fd)
            raise

    @staticmethod
    def _open_lock(root_fd: int, *, blocking: bool = True) -> int:
        # Create-then-open: O_NOFOLLOW | O_CREAT on a missing file fails with
        # ENOENT on macOS, and O_EXCL keeps the create phase symlink-safe.
        try:
            fd = os.open(
                _LOCK_NAME,
                os.O_RDWR | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=root_fd,
            )
        except FileExistsError:
            fd = os.open(
                _LOCK_NAME,
                os.O_RDWR | os.O_NOFOLLOW,
                dir_fd=root_fd,
            )
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SampleExportError(_SAVE_ERROR)
            flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(fd, flags)
            return fd
        except Exception:
            os.close(fd)
            raise

    @staticmethod
    def _open_clips(root_fd: int) -> int:
        try:
            os.mkdir("clips", 0o755, dir_fd=root_fd)
        except FileExistsError:
            pass
        fd = os.open("clips", _DIR_FLAGS, dir_fd=root_fd)
        try:
            if not stat.S_ISDIR(os.fstat(fd).st_mode):
                raise SampleExportError("Sample clips folder escapes the dataset folder.")
            return fd
        except Exception:
            os.close(fd)
            raise

    @staticmethod
    def _open_metadata(root_fd: int, *, create: bool) -> tuple[int, bool]:
        try:
            fd = os.open("metadata.tsv", os.O_RDWR | os.O_NOFOLLOW, dir_fd=root_fd)
            existed = True
        except FileNotFoundError:
            if not create:
                raise
            fd = os.open(
                "metadata.tsv",
                os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o666,
                dir_fd=root_fd,
            )
            existed = False
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SampleExportError("Metadata file must be a regular file.")
            return fd, existed
        except Exception:
            os.close(fd)
            raise

    @staticmethod
    def _inspect_metadata(metadata: BinaryIO) -> tuple[int, int, tuple[int, int]]:
        identity = _identity(os.fstat(metadata.fileno()))
        metadata.seek(0, os.SEEK_END)
        size = metadata.tell()
        if size == 0:
            return size, 0, identity
        metadata.seek(0)
        if metadata.readline() != _HEADER:
            raise SampleExportError(_METADATA_ERROR)
        total = 0
        while True:
            line = metadata.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                raise SampleExportError(_METADATA_ERROR)
            try:
                decoded = line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise SampleExportError(_METADATA_ERROR) from exc
            if len(decoded[:-1].split("\t")) != 4:
                raise SampleExportError(_METADATA_ERROR)
            total += 1
        return size, total, identity

    @staticmethod
    def _validated_text(sentence: str, raw_prediction: str) -> str:
        normalized = " ".join(sentence.split())
        if not normalized or len(normalized) > 8_000:
            raise SampleExportError("Corrected transcript is required.", 422)
        if any(ord(character) < 32 for character in normalized):
            raise SampleExportError("Corrected transcript contains invalid control characters.", 422)
        if (
            not raw_prediction
            or len(raw_prediction) > 8_000
            or raw_prediction != " ".join(raw_prediction.split())
            or any(ord(character) < 32 for character in raw_prediction)
        ):
            raise SampleExportError("Raw prediction is invalid for this take.", 422)
        return normalized

    @staticmethod
    def _validate_result(result: SampleSave) -> None:
        if (
            not result.filename.endswith(".wav")
            or not result.filename[:-4].isdigit()
            or result.relative_path != f"clips/{result.filename}"
            or result._metadata_identity is None
            or result._wav_identity is None
            or result._row_digest is None
        ):
            raise SampleExportError(_SAVE_ERROR)

    @staticmethod
    def _remove_wav(clips_fd: int, result: SampleSave) -> None:
        try:
            info = os.stat(result.filename, dir_fd=clips_fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        if not stat.S_ISREG(info.st_mode) or _identity(info) != result._wav_identity:
            raise SampleExportError(_SAVE_ERROR)
        os.unlink(result.filename, dir_fd=clips_fd)

    @staticmethod
    def _unlink_new_metadata(root_fd: int, metadata: BinaryIO, result: SampleSave) -> None:
        if result._metadata_existed or result._original_size != 0:
            return
        if os.fstat(metadata.fileno()).st_size != 0:
            raise SampleExportError(_SAVE_ERROR)
        info = os.stat("metadata.tsv", dir_fd=root_fd, follow_symlinks=False)
        if _identity(info) != result._metadata_identity:
            raise SampleExportError(_SAVE_ERROR)
        os.unlink("metadata.tsv", dir_fd=root_fd)

    def _rollback_open(
        self,
        root_fd: int,
        clips_fd: int,
        metadata: BinaryIO,
        result: SampleSave,
        appended: bytes,
    ) -> None:
        if _identity(os.fstat(metadata.fileno())) != result._metadata_identity:
            raise SampleExportError(_SAVE_ERROR)
        metadata.flush()
        metadata.seek(0, os.SEEK_END)
        current_size = metadata.tell()
        expected_size = result._original_size + len(appended)
        if current_size < result._original_size or current_size > expected_size:
            raise SampleExportError(_SAVE_ERROR)
        metadata.seek(result._original_size)
        actual = metadata.read(current_size - result._original_size)
        if actual != appended[: len(actual)]:
            raise SampleExportError(_SAVE_ERROR)
        if current_size != result._original_size:
            metadata.seek(result._original_size)
            metadata.truncate()
            metadata.flush()
            os.fsync(metadata.fileno())
        self._unlink_new_metadata(root_fd, metadata, result)
        self._remove_wav(clips_fd, result)

    def _save_locked(
        self,
        root_fd: int,
        clips_fd: int,
        samples: np.ndarray,
        normalized: str,
        raw_prediction: str,
    ) -> SampleSave:
        metadata_fd, metadata_existed = self._open_metadata(root_fd, create=True)
        with os.fdopen(metadata_fd, "r+b") as metadata:
            original_size, existing_total, metadata_identity = self._inspect_metadata(metadata)
            duration_s = len(samples) / SAMPLE_RATE
            result: SampleSave | None = None
            wav_fd: int | None = None
            appended = b""
            try:
                next_num = 1
                for filename in os.listdir(clips_fd):
                    stem, suffix = os.path.splitext(filename)
                    if suffix == ".wav" and stem.isdigit():
                        next_num = max(next_num, int(stem) + 1)
                while True:
                    filename = f"{next_num:04d}.wav"
                    try:
                        wav_fd = os.open(
                            filename,
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o666,
                            dir_fd=clips_fd,
                        )
                    except FileExistsError:
                        next_num += 1
                        continue
                    wav_identity = _identity(os.fstat(wav_fd))
                    relative_path = f"clips/{filename}"
                    row = (
                        f"{relative_path}\t{normalized}\t{duration_s:.2f}\t{raw_prediction}\n"
                    ).encode("utf-8")
                    appended = (b"" if original_size else _HEADER) + row
                    result = SampleSave(
                        filename,
                        relative_path,
                        duration_s,
                        existing_total + 1,
                        metadata_existed,
                        original_size,
                        metadata_identity,
                        wav_identity,
                        hashlib.sha256(row).hexdigest(),
                    )
                    break

                fd_to_write = wav_fd
                wav_fd = None
                _write_wav_fd(fd_to_write, samples)

                metadata.seek(original_size)
                if metadata.write(appended) != len(appended):
                    raise OSError("Incomplete metadata write")
                metadata.flush()
                os.fsync(metadata.fileno())
                return result
            except Exception:
                if wav_fd is not None:
                    os.close(wav_fd)
                if result is not None:
                    self._rollback_open(root_fd, clips_fd, metadata, result, appended)
                raise

    # --- Windows implementation (no dir_fd / fcntl / O_NOFOLLOW) ---

    def _verify_win_root(self) -> Path:
        info = os.lstat(self.data_dir)
        if (
            _is_link_or_reparse(info)
            or not stat.S_ISDIR(info.st_mode)
            or _identity(info) != self._root_identity
        ):
            raise SampleExportError("Sample dataset folder is unavailable.")
        resolved = self.data_dir.resolve(strict=True)
        if resolved != self._root_resolved:
            raise SampleExportError("Sample dataset folder is unavailable.")
        return resolved

    def _verify_win_child(self, root: Path, name: str, *, expect_dir: bool) -> Path:
        child = root / name
        info = os.lstat(child)
        if _is_link_or_reparse(info):
            raise SampleExportError(_SAVE_ERROR)
        if expect_dir and not stat.S_ISDIR(info.st_mode):
            raise SampleExportError("Sample clips folder escapes the dataset folder.")
        if not expect_dir and not stat.S_ISREG(info.st_mode):
            raise SampleExportError("Metadata file must be a regular file.")
        if child.resolve(strict=True).parent != root:
            raise SampleExportError(_SAVE_ERROR)
        return child

    @contextmanager
    def _win_lock(self, root: Path, *, blocking: bool = True) -> Iterator[Path]:
        lock_path = root / _LOCK_NAME
        if lock_path.exists() or lock_path.is_symlink():
            info = os.lstat(lock_path)
            if _is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode):
                raise SampleExportError(_SAVE_ERROR)
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | _BINARY_FLAG, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise SampleExportError(_SAVE_ERROR)
            _lock_windows_fd(fd, timeout_s=10.0 if blocking else 0.0)
            try:
                yield root
            finally:
                _unlock_windows_fd(fd)
        finally:
            os.close(fd)

    def _open_win_clips(self, root: Path) -> Path:
        clips_dir = root / "clips"
        try:
            os.mkdir(clips_dir)
        except FileExistsError:
            pass
        return self._verify_win_child(root, "clips", expect_dir=True)

    def _open_win_metadata(self, root: Path, *, create: bool) -> tuple[int, bool]:
        metadata_path = root / "metadata.tsv"
        try:
            self._verify_win_child(root, "metadata.tsv", expect_dir=False)
            fd = os.open(str(metadata_path), os.O_RDWR | _BINARY_FLAG)
            existed = True
        except FileNotFoundError:
            if not create:
                raise
            fd = os.open(
                str(metadata_path),
                os.O_RDWR | os.O_CREAT | os.O_EXCL | _BINARY_FLAG,
                0o666,
            )
            existed = False
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SampleExportError("Metadata file must be a regular file.")
            return fd, existed
        except Exception:
            os.close(fd)
            raise

    @staticmethod
    def _remove_win_wav(clips_dir: Path, result: SampleSave) -> None:
        wav_path = clips_dir / result.filename
        try:
            info = os.lstat(wav_path)
        except FileNotFoundError:
            return
        if (
            _is_link_or_reparse(info)
            or not stat.S_ISREG(info.st_mode)
            or _identity(info) != result._wav_identity
        ):
            raise SampleExportError(_SAVE_ERROR)
        os.unlink(wav_path)

    @staticmethod
    def _unlink_win_new_metadata(root: Path, metadata: BinaryIO, result: SampleSave) -> None:
        if result._metadata_existed or result._original_size != 0:
            return
        if os.fstat(metadata.fileno()).st_size != 0:
            raise SampleExportError(_SAVE_ERROR)
        metadata_path = root / "metadata.tsv"
        info = os.lstat(metadata_path)
        if _is_link_or_reparse(info) or _identity(info) != result._metadata_identity:
            raise SampleExportError(_SAVE_ERROR)
        os.unlink(metadata_path)

    def _save_windows(
        self,
        samples: np.ndarray,
        normalized: str,
        raw_prediction: str,
    ) -> SampleSave:
        root = self._verify_win_root()
        with self._win_lock(root):
            clips_dir = self._open_win_clips(root)
            metadata_fd, metadata_existed = self._open_win_metadata(root, create=True)
            with os.fdopen(metadata_fd, "r+b") as metadata:
                original_size, existing_total, metadata_identity = self._inspect_metadata(
                    metadata
                )
                duration_s = len(samples) / SAMPLE_RATE
                result: SampleSave | None = None
                wav_fd: int | None = None
                appended = b""
                try:
                    next_num = 1
                    for filename in os.listdir(clips_dir):
                        stem, suffix = os.path.splitext(filename)
                        if suffix == ".wav" and stem.isdigit():
                            next_num = max(next_num, int(stem) + 1)
                    while True:
                        filename = f"{next_num:04d}.wav"
                        wav_path = clips_dir / filename
                        try:
                            wav_fd = os.open(
                                str(wav_path),
                                os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BINARY_FLAG,
                                0o666,
                            )
                        except FileExistsError:
                            next_num += 1
                            continue
                        wav_identity = _identity(os.fstat(wav_fd))
                        relative_path = f"clips/{filename}"
                        row = (
                            f"{relative_path}\t{normalized}\t{duration_s:.2f}\t{raw_prediction}\n"
                        ).encode("utf-8")
                        appended = (b"" if original_size else _HEADER) + row
                        result = SampleSave(
                            filename,
                            relative_path,
                            duration_s,
                            existing_total + 1,
                            metadata_existed,
                            original_size,
                            metadata_identity,
                            wav_identity,
                            hashlib.sha256(row).hexdigest(),
                        )
                        break

                    fd_to_write = wav_fd
                    wav_fd = None
                    _write_wav_fd(fd_to_write, samples)

                    metadata.seek(original_size)
                    if metadata.write(appended) != len(appended):
                        raise OSError("Incomplete metadata write")
                    metadata.flush()
                    os.fsync(metadata.fileno())
                    return result
                except Exception:
                    if wav_fd is not None:
                        os.close(wav_fd)
                    if result is not None:
                        if _identity(os.fstat(metadata.fileno())) == result._metadata_identity:
                            metadata.flush()
                            metadata.seek(0, os.SEEK_END)
                            current_size = metadata.tell()
                            expected_size = result._original_size + len(appended)
                            if result._original_size <= current_size <= expected_size:
                                metadata.seek(result._original_size)
                                actual = metadata.read(current_size - result._original_size)
                                if actual == appended[: len(actual)]:
                                    if current_size != result._original_size:
                                        metadata.seek(result._original_size)
                                        metadata.truncate()
                                        metadata.flush()
                                        os.fsync(metadata.fileno())
                                    metadata.close()
                                    self._unlink_win_new_metadata_by_path(root, result)
                        self._remove_win_wav(clips_dir, result)
                    raise

    @staticmethod
    def _unlink_win_new_metadata_by_path(root: Path, result: SampleSave) -> None:
        if result._metadata_existed or result._original_size != 0:
            return
        metadata_path = root / "metadata.tsv"
        try:
            info = os.lstat(metadata_path)
        except FileNotFoundError:
            return
        if (
            _is_link_or_reparse(info)
            or _identity(info) != result._metadata_identity
            or info.st_size != 0
        ):
            raise SampleExportError(_SAVE_ERROR)
        os.unlink(metadata_path)

    def _rollback_windows(self, result: SampleSave) -> None:
        root = self._verify_win_root()
        with self._win_lock(root):
            clips_dir = self._verify_win_child(root, "clips", expect_dir=True)
            metadata_fd, _ = self._open_win_metadata(root, create=False)
            removed_only_row = False
            with os.fdopen(metadata_fd, "r+b") as metadata:
                _, _, identity = self._inspect_metadata(metadata)
                if identity != result._metadata_identity:
                    raise SampleExportError(_SAVE_ERROR)
                metadata.seek(0)
                lines = metadata.readlines()
                matches = [
                    index
                    for index, line in enumerate(lines[1:], start=1)
                    if line.split(b"\t", 1)[0].decode("utf-8") == result.relative_path
                    and hashlib.sha256(line).hexdigest() == result._row_digest
                ]
                if len(matches) != 1:
                    raise SampleExportError(_SAVE_ERROR)
                index = matches[0]
                kept = lines[:index] + lines[index + 1 :]
                removed_only_row = result._original_size == 0 and len(kept) == 1
                if removed_only_row:
                    metadata.seek(0)
                    metadata.truncate()
                else:
                    metadata.seek(0)
                    metadata.writelines(kept)
                    metadata.truncate()
                metadata.flush()
                os.fsync(metadata.fileno())
            if removed_only_row:
                self._unlink_win_new_metadata_by_path(root, result)
            self._remove_win_wav(clips_dir, result)

    # --- Public API ---

    def save(
        self,
        audio: np.ndarray,
        sentence: str,
        raw_prediction: str,
    ) -> SampleSave:
        normalized = self._validated_text(sentence, raw_prediction)
        samples = np.asarray(audio, dtype=np.float32)
        if (
            samples.ndim != 1
            or not 0 < len(samples) <= MAX_SAMPLES
            or not np.isfinite(samples).all()
        ):
            raise SampleExportError("Recorded audio is invalid for this take.", 422)

        try:
            with self._lock:
                if os.name == "nt":
                    return self._save_windows(samples, normalized, raw_prediction)
                with _owned_fd(self._open_root()) as root_fd:
                    with _owned_fd(self._open_lock(root_fd)) as lock_fd:
                        try:
                            with _owned_fd(self._open_clips(root_fd)) as clips_fd:
                                return self._save_locked(
                                    root_fd,
                                    clips_fd,
                                    samples,
                                    normalized,
                                    raw_prediction,
                                )
                        finally:
                            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except SampleExportError:
            raise
        except Exception as exc:
            raise SampleExportError(_SAVE_ERROR) from exc

    def rollback(self, result: SampleSave) -> None:
        """Remove one committed row and WAV without disturbing later writers."""
        self._validate_result(result)
        try:
            with self._lock:
                if os.name == "nt":
                    self._rollback_windows(result)
                    return
                with _owned_fd(self._open_root()) as root_fd:
                    with _owned_fd(self._open_lock(root_fd)) as lock_fd:
                        try:
                            with _owned_fd(self._open_clips(root_fd)) as clips_fd:
                                metadata_fd, _ = self._open_metadata(root_fd, create=False)
                                with os.fdopen(metadata_fd, "r+b") as metadata:
                                    _, _, identity = self._inspect_metadata(metadata)
                                    if identity != result._metadata_identity:
                                        raise SampleExportError(_SAVE_ERROR)
                                    metadata.seek(0)
                                    lines = metadata.readlines()
                                    matches = [
                                        index
                                        for index, line in enumerate(lines[1:], start=1)
                                        if line.split(b"\t", 1)[0].decode("utf-8")
                                        == result.relative_path
                                        and hashlib.sha256(line).hexdigest()
                                        == result._row_digest
                                    ]
                                    if len(matches) != 1:
                                        raise SampleExportError(_SAVE_ERROR)
                                    index = matches[0]
                                    kept = lines[:index] + lines[index + 1 :]
                                    removed_only_row = result._original_size == 0 and len(kept) == 1
                                    if removed_only_row:
                                        metadata.seek(0)
                                        metadata.truncate()
                                    else:
                                        metadata.seek(0)
                                        metadata.writelines(kept)
                                        metadata.truncate()
                                    metadata.flush()
                                    os.fsync(metadata.fileno())
                                    if removed_only_row:
                                        self._unlink_new_metadata(root_fd, metadata, result)
                                    self._remove_wav(clips_fd, result)
                        finally:
                            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except SampleExportError:
            raise
        except Exception as exc:
            raise SampleExportError(_SAVE_ERROR) from exc

    @staticmethod
    def _verify_wav(clips_fd: int, result: SampleSave) -> None:
        info = os.stat(result.filename, dir_fd=clips_fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or _identity(info) != result._wav_identity:
            raise SampleExportError(_SAVE_ERROR)

    @staticmethod
    def _verify_win_wav(clips_dir: Path, result: SampleSave) -> None:
        info = os.lstat(clips_dir / result.filename)
        if (
            _is_link_or_reparse(info)
            or not stat.S_ISREG(info.st_mode)
            or _identity(info) != result._wav_identity
        ):
            raise SampleExportError(_SAVE_ERROR)

    @staticmethod
    def _write_all(fd: int, data: bytes) -> None:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]

    def _override_row(
        self, metadata: BinaryIO, result: SampleSave, sentence: str
    ) -> tuple[bytes | None, bytes, int, tuple[int, int], str]:
        """Validate the saved row and build the replacement file content.

        The row is matched by relative path and exact content digest rather
        than whole-file identity, so handles stay usable across the atomic
        metadata replacements that every override commit performs. The
        source digest of the file as read is returned so the commit can
        reject any external change made in the meantime.
        """
        _, total, identity = self._inspect_metadata(metadata)
        metadata.seek(0)
        lines = metadata.readlines()
        source_digest = hashlib.sha256(b"".join(lines)).hexdigest()
        matches = [
            index
            for index, line in enumerate(lines[1:], start=1)
            if line.split(b"\t", 1)[0].decode("utf-8") == result.relative_path
            and hashlib.sha256(line).hexdigest() == result._row_digest
        ]
        if len(matches) != 1:
            raise SampleExportError(_SAVE_ERROR)
        index = matches[0]
        columns = lines[index][:-1].decode("utf-8").split("\t")
        if len(columns) != 4:
            raise SampleExportError(_SAVE_ERROR)
        normalized = self._validated_text(sentence, columns[3])
        if normalized == columns[1]:
            return None, lines[index], total, identity, source_digest
        row = (f"{columns[0]}\t{normalized}\t{columns[2]}\t{columns[3]}\n").encode(
            "utf-8"
        )
        content = b"".join(lines[:index]) + row + b"".join(lines[index + 1 :])
        return content, row, total, identity, source_digest

    @staticmethod
    def _override_result(
        result: SampleSave,
        content: bytes | None,
        row: bytes,
        identity: tuple[int, int],
        total: int,
    ) -> SampleSave:
        return SampleSave(
            filename=result.filename,
            relative_path=result.relative_path,
            duration_s=result.duration_s,
            total=total,
            _metadata_existed=True,
            _original_size=len(content) if content is not None else result._original_size,
            _metadata_identity=identity,
            _wav_identity=result._wav_identity,
            _row_digest=hashlib.sha256(row).hexdigest(),
        )

    def _revalidate_metadata_posix(self, root_fd: int, source_digest: str) -> None:
        """Reject the commit when metadata.tsv changed after it was read."""
        metadata_fd, _ = self._open_metadata(root_fd, create=False)
        try:
            handle = os.fdopen(metadata_fd, "rb")
        except BaseException:
            os.close(metadata_fd)
            raise
        with handle:
            if hashlib.sha256(handle.read()).hexdigest() != source_digest:
                raise SampleExportError(_SAVE_ERROR)

    def _revalidate_metadata_windows(self, root: Path, source_digest: str) -> None:
        metadata_fd, _ = self._open_win_metadata(root, create=False)
        try:
            handle = os.fdopen(metadata_fd, "rb")
        except BaseException:
            os.close(metadata_fd)
            raise
        with handle:
            if hashlib.sha256(handle.read()).hexdigest() != source_digest:
                raise SampleExportError(_SAVE_ERROR)

    def _commit_override_posix(
        self, root_fd: int, content: bytes, source_digest: str
    ) -> tuple[int, int]:
        """Write a sibling temp file, close it, then atomically rename it in place."""
        name = f".metadata.tsv.{os.getpid()}.override"
        temp_fd = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=root_fd
        )
        try:
            try:
                self._write_all(temp_fd, content)
                os.fsync(temp_fd)
                identity = _identity(os.fstat(temp_fd))
            finally:
                # Close exactly once and never retry, so a descriptor number
                # reused by another thread can never be closed here.
                os.close(temp_fd)
        except BaseException:
            try:
                os.unlink(name, dir_fd=root_fd)
            except OSError:
                pass
            raise
        try:
            self._revalidate_metadata_posix(root_fd, source_digest)
            os.rename(name, "metadata.tsv", src_dir_fd=root_fd, dst_dir_fd=root_fd)
        except BaseException:
            try:
                os.unlink(name, dir_fd=root_fd)
            except OSError:
                pass
            raise
        return identity

    def _commit_override_windows(
        self, root: Path, content: bytes, source_digest: str
    ) -> tuple[int, int]:
        temp_path = root / f".metadata.tsv.{os.getpid()}.override"
        temp_fd = os.open(
            str(temp_path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BINARY_FLAG,
            0o600,
        )
        try:
            try:
                self._write_all(temp_fd, content)
                os.fsync(temp_fd)
                identity = _identity(os.fstat(temp_fd))
            finally:
                # Close exactly once and never retry, so a descriptor number
                # reused by another thread can never be closed here.
                os.close(temp_fd)
        except BaseException:
            try:
                os.unlink(str(temp_path))
            except OSError:
                pass
            raise
        try:
            self._revalidate_metadata_windows(root, source_digest)
            os.replace(str(temp_path), str(root / "metadata.tsv"))
        except BaseException:
            try:
                os.unlink(str(temp_path))
            except OSError:
                pass
            raise
        return identity

    def _override_windows(self, result: SampleSave, sentence: str) -> SampleSave:
        root = self._verify_win_root()
        # Non-blocking: a busy dataset must fail fast so the caller's state
        # lock is never held while waiting on another process.
        with self._win_lock(root, blocking=False):
            clips_dir = self._open_win_clips(root)
            self._verify_win_wav(clips_dir, result)
            metadata_fd, _ = self._open_win_metadata(root, create=False)
            with os.fdopen(metadata_fd, "r+b") as metadata:
                content, row, total, identity, source_digest = self._override_row(
                    metadata, result, sentence
                )
            if content is None:
                return self._override_result(result, None, row, identity, total)
            committed = self._commit_override_windows(root, content, source_digest)
            return self._override_result(result, content, row, committed, total)

    def override(self, result: SampleSave, sentence: str) -> SampleSave:
        """Update one committed row's corrected sentence, leaving its WAV intact."""
        self._validate_result(result)
        try:
            with self._lock:
                if os.name == "nt":
                    return self._override_windows(result, sentence)
                with _owned_fd(self._open_root()) as root_fd:
                    # Non-blocking: a busy dataset must fail fast so the
                    # caller's state lock is never held while waiting on
                    # another process.
                    with _owned_fd(self._open_lock(root_fd, blocking=False)) as lock_fd:
                        try:
                            with _owned_fd(self._open_clips(root_fd)) as clips_fd:
                                self._verify_wav(clips_fd, result)
                            metadata_fd, _ = self._open_metadata(
                                root_fd, create=False
                            )
                            with os.fdopen(metadata_fd, "r+b") as metadata:
                                content, row, total, identity, source_digest = (
                                    self._override_row(metadata, result, sentence)
                                )
                            if content is None:
                                return self._override_result(
                                    result, None, row, identity, total
                                )
                            committed = self._commit_override_posix(
                                root_fd, content, source_digest
                            )
                            return self._override_result(
                                result, content, row, committed, total
                            )
                        finally:
                            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except SampleExportError:
            raise
        except Exception as exc:
            raise SampleExportError(_SAVE_ERROR) from exc
