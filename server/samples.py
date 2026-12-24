"""Explicit local export of one take to the kurdish-asr sample dataset."""

from __future__ import annotations

import fcntl
import hashlib
import os
import stat
import threading
import wave
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np

from .core import MAX_SAMPLES, SAMPLE_RATE

_HEADER = b"path\tsentence\tduration_s\traw_prediction\n"
_LOCK_NAME = ".deng-save.lock"
_SAVE_ERROR = "Sample could not be saved. Check the dataset folder and try again."
_METADATA_ERROR = "Sample metadata is invalid. Repair metadata.tsv before saving."
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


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


class SampleExporter:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(os.path.abspath(os.fspath(Path(data_dir).expanduser())))
        try:
            info = os.lstat(self.data_dir)
        except OSError as exc:
            raise SampleExportError("Sample dataset folder is unavailable.") from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise SampleExportError("Sample dataset folder is unavailable.")
        self._root_identity = _identity(info)
        self._lock = threading.Lock()

    def _open_root(self) -> int:
        fd = os.open(self.data_dir, _DIR_FLAGS)
        try:
            opened = os.fstat(fd)
            current = os.lstat(self.data_dir)
            if (
                not stat.S_ISDIR(opened.st_mode)
                or stat.S_ISLNK(current.st_mode)
                or _identity(opened) != self._root_identity
                or _identity(current) != self._root_identity
            ):
                raise SampleExportError("Sample dataset folder is unavailable.")
            return fd
        except Exception:
            os.close(fd)
            raise

    @staticmethod
    def _open_lock(root_fd: int) -> int:
        fd = os.open(
            _LOCK_NAME,
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
            dir_fd=root_fd,
        )
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SampleExportError(_SAVE_ERROR)
            fcntl.flock(fd, fcntl.LOCK_EX)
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

                with os.fdopen(wav_fd, "wb") as raw_file:
                    wav_fd = None
                    with wave.open(raw_file, "wb") as wav:
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(SAMPLE_RATE)
                        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
                        wav.writeframes(pcm.tobytes())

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
