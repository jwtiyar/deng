"""Local audio and offline Whisper adapters."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from .core import MAX_SAMPLES, SAMPLE_RATE
from .provision import resource_dir


def _sounddevice():
    import sounddevice as sd

    return sd


def _bundled_tokenizer_path() -> Path:
    bundled = resource_dir() / "deng" / "assets" / "whisper-multilingual-tokenizer.json"
    if bundled.exists() or bundled.is_symlink():
        return bundled
    return Path(__file__).resolve().parent / "assets" / "whisper-multilingual-tokenizer.json"


class MicrophoneRecorder:
    def __init__(self) -> None:
        self._stream: Any = None
        self._chunks: list[np.ndarray] = []
        self._samples = 0
        self._on_level: Callable[[float], None] | None = None
        self._lock = threading.Lock()

    def _callback(self, indata, frames, time_info, status) -> None:
        del frames, time_info, status
        mono = np.asarray(indata[:, 0], dtype=np.float32)
        with self._lock:
            remaining = MAX_SAMPLES + 1 - self._samples
            if remaining > 0:
                chunk = mono[:remaining].copy()
                self._chunks.append(chunk)
                self._samples += len(chunk)
        rms = float(np.sqrt(np.mean(np.square(mono), dtype=np.float64)))
        if self._on_level is not None:
            self._on_level(min(1.0, rms * 8.0))

    def start(self, *, on_level: Callable[[float], None]) -> None:
        with self._lock:
            if self._stream is not None:
                raise RuntimeError("Recorder is already active")
            self._chunks = []
            self._samples = 0
            self._on_level = on_level
        sd = _sounddevice()
        sd.stop()
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> np.ndarray:
        stream = self._stream
        self._stream = None
        if stream is not None:
            stream.stop()
            stream.close()
        with self._lock:
            chunks = self._chunks
            self._chunks = []
            self._samples = 0
            self._on_level = None
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def play_audio(audio: np.ndarray, sample_rate: int) -> None:
    sd = _sounddevice()
    sd.stop()
    sd.play(audio, sample_rate)
    sd.wait()


def copy_text(text: str) -> bool:
    """Fallback no-op copier; the Qt UI injects a thread-safe clipboard copier."""
    del text
    return False


def load_whisper(checkpoint_path: Path) -> Any:
    # Set these before importing faster-whisper/tokenizers so no hub fallback is possible.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from faster_whisper import WhisperModel

    checkpoint_path = checkpoint_path.resolve(strict=True)
    tokenizer_file = checkpoint_path / "tokenizer.json"
    if tokenizer_file.is_symlink():
        raise RuntimeError("Checkpoint tokenizer.json must be a regular local file")
    tokenizer_asset = _bundled_tokenizer_path()
    with ExitStack() as stack:
        files = None
        if not tokenizer_file.is_file():
            if tokenizer_asset.is_symlink() or not tokenizer_asset.is_file():
                raise RuntimeError("Deng's bundled tokenizer is unavailable; reinstall Deng")
            # Older CT2 exports omitted tokenizer.json. Use the bundled tokenizer only
            # when its complete token-to-index mapping matches the checkpoint vocabulary.
            payload = tokenizer_asset.read_bytes()
            import tokenizers

            actual = tokenizers.Tokenizer.from_buffer(payload).get_vocab()
            try:
                expected = json.loads(
                    (checkpoint_path / "vocabulary.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError, TypeError) as exc:
                raise RuntimeError("Checkpoint vocabulary.json is unavailable or invalid") from exc
            if (
                not isinstance(expected, list)
                or len(expected) != len(actual)
                or any(
                    not isinstance(token, str) or actual.get(token) != index
                    for index, token in enumerate(expected)
                )
            ):
                raise RuntimeError(
                    "Checkpoint vocabulary does not match Deng's bundled tokenizer; "
                    "provide the checkpoint's tokenizer.json"
                )
            # faster-whisper forwards a non-empty files mapping to CTranslate2.
            # Supply the regular checkpoint files too, rather than triggering its
            # in-memory-only path with a tokenizer-only mapping.
            files = {
                filename: stack.enter_context((checkpoint_path / filename).open("rb"))
                for filename in ("config.json", "model.bin", "vocabulary.json")
            }
            files["tokenizer.json"] = payload

        cpu_threads = min(8, os.cpu_count() or 1)
        try:
            import ctranslate2

            has_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            has_cuda = False

        if has_cuda:
            try:
                return WhisperModel(
                    str(checkpoint_path),
                    device="cuda",
                    compute_type="int8_float16",
                    local_files_only=True,
                    files=files,
                )
            except Exception:
                for fh in (files or {}).values():
                    if hasattr(fh, "seek"):
                        fh.seek(0)

        return WhisperModel(
            str(checkpoint_path),
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            local_files_only=True,
            files=files,
        )
