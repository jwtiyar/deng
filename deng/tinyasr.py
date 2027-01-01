"""TinyASR (.tzf) inference adapter matching faster-whisper's transcribe() API."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .model_store import ModelStoreError, validate_tzf_file
from .provision import resource_dir


@dataclass(frozen=True)
class TinyAsrSegment:
    text: str


def find_tinyasr_cli() -> Path | None:
    """Locate tinyasr-cli from env, bundled resources, PATH, or ~/.local/bin."""
    env_bin = os.environ.get("DENG_TINYASR_CLI", "").strip()
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    for name in ("tinyasr-cli", "tinyasr-cli.exe"):
        bundled = resource_dir() / "bin" / name
        if bundled.is_file() and os.access(bundled, os.X_OK):
            return bundled
        found = shutil.which(name)
        if found:
            return Path(found)
        local = Path.home() / ".local" / "bin" / name
        if local.is_file() and os.access(local, os.X_OK):
            return local
    return None


DEFAULT_TZF_LANG = "ku-Sorani"
_TZF_HEADER_PREFIX_LIMIT = 64 * 1024


def _tzf7_lang_entries(data: bytes) -> dict[str, str]:
    """Parse lang.* text entries from a bounded TZF7 header prefix."""
    lang: dict[str, str] = {}
    if len(data) < 8 or data[:4] != b"TZF7":
        return lang
    offset = 4
    try:
        (cfg_count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        for _ in range(cfg_count):
            (key_len,) = struct.unpack_from("<H", data, offset)
            offset += 2 + key_len + 4  # key + int32 value
            if offset > len(data):
                return {}
        (text_count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        for _ in range(text_count):
            (key_len,) = struct.unpack_from("<H", data, offset)
            offset += 2
            if offset + key_len > len(data):
                return {}
            key = data[offset : offset + key_len].decode("utf-8")
            offset += key_len
            (val_len,) = struct.unpack_from("<H", data, offset)
            offset += 2
            if offset + val_len > len(data):
                return {}
            value = data[offset : offset + val_len].decode("utf-8")
            offset += val_len
            if key.startswith("lang."):
                lang[key] = value
    except (struct.error, UnicodeDecodeError):
        return {}
    return lang


def detect_tzf_lang(model_path: Path) -> str:
    """Detect the tinyasr-cli --lang value from a TZF7 model's text header.

    Falls back to "ku-Sorani" for non-TZF7, truncated, or malformed files.
    """
    try:
        with Path(model_path).open("rb") as fh:
            data = fh.read(_TZF_HEADER_PREFIX_LIMIT)
    except OSError:
        return DEFAULT_TZF_LANG
    lang = _tzf7_lang_entries(data)
    return lang.get("lang.1") or lang.get("lang.0") or DEFAULT_TZF_LANG


def find_silero_vad(model_path: Path) -> Path | None:
    """Locate silero_vad.onnx next to the model or inside bundled resources."""
    for candidate in (
        model_path.parent / "silero_vad.onnx",
        model_path.parent.parent / "silero_vad.onnx",
        resource_dir() / "bin" / "silero_vad.onnx",
    ):
        if candidate.is_file():
            return candidate
    return None


def extract_transcript_text(stdout: str) -> str:
    """Extract only the spoken transcript from tinyasr-cli stdout."""
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("text:"):
            return stripped[5:].strip()
    return stdout.strip()


def _write_pcm16_wav(path: Path, audio: np.ndarray, sample_rate: int = 16_000) -> None:
    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm16.tobytes())


class TinyAsrAdapter:
    """Wraps a TinyASR .tzf model behind core.transcribe_audio()'s interface."""

    def __init__(self, model_path: Path, cli_path: Path | None = None) -> None:
        self.model_path = validate_tzf_file(model_path)
        resolved_cli = cli_path if cli_path is not None else find_tinyasr_cli()
        if resolved_cli is None:
            raise ModelStoreError(
                "TinyASR runtime (tinyasr-cli) was not found. "
                "Install tinyasr-cli on PATH or set DENG_TINYASR_CLI."
            )
        self.cli_path = resolved_cli

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str = "fa",
        beam_size: int = 5,
        vad_filter: bool = True,
        condition_on_previous_text: bool = False,
        hotwords: str | None = None,
    ) -> tuple[list[TinyAsrSegment], dict[str, Any]]:
        del language, beam_size, vad_filter, condition_on_previous_text, hotwords
        fd, wav_name = tempfile.mkstemp(prefix="deng-tinyasr-", suffix=".wav")
        os.close(fd)
        wav_path = Path(wav_name)
        try:
            _write_pcm16_wav(wav_path, audio, sample_rate=16_000)
            cmd = [
                str(self.cli_path),
                "--model",
                str(self.model_path),
                "--lang",
                os.environ.get("DENG_TINYASR_LANG") or detect_tzf_lang(self.model_path),
            ]
            vad_path = find_silero_vad(self.model_path)
            if vad_path is not None:
                cmd.extend(["--vad", str(vad_path)])
            cmd.append(str(wav_path))
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
        finally:
            wav_path.unlink(missing_ok=True)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip().splitlines()
            msg = detail[-1] if detail else f"exit code {proc.returncode}"
            raise RuntimeError(f"tinyasr-cli failed: {msg}")
        text = extract_transcript_text(proc.stdout)
        return ([TinyAsrSegment(text=text)] if text else []), {"backend": "tinyasr"}
