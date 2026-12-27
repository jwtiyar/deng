"""transcribe.cpp GGUF inference adapter matching faster-whisper's transcribe() API."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .model_store import ModelStoreError, validate_gguf_file
from .provision import resource_dir


@dataclass(frozen=True)
class GgufSegment:
    text: str


def find_transcribe_cli() -> Path | None:
    """Locate transcribe-cli from env, bundled resources, PATH, or ~/.local/bin."""
    env_bin = os.environ.get("DENG_TRANSCRIBE_CLI", "").strip()
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    for name in ("transcribe-cli", "transcribe-cli.exe"):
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


def extract_transcript_text(stdout: str) -> str:
    """Extract only the spoken transcript from transcribe-cli stdout."""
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


class GgufWhisperAdapter:
    """Wraps a transcribe.cpp GGUF model behind core.transcribe_audio()'s interface."""

    def __init__(self, model_path: Path, cli_path: Path | None = None) -> None:
        self.model_path = validate_gguf_file(model_path)
        resolved_cli = cli_path if cli_path is not None else find_transcribe_cli()
        if resolved_cli is None:
            raise ModelStoreError(
                "GGUF runtime (transcribe-cli) was not found. "
                "Install transcribe-cli on PATH or set DENG_TRANSCRIBE_CLI."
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
    ) -> tuple[list[GgufSegment], dict[str, Any]]:
        del beam_size, vad_filter, condition_on_previous_text, hotwords
        fd, wav_name = tempfile.mkstemp(prefix="deng-gguf-", suffix=".wav")
        os.close(fd)
        wav_path = Path(wav_name)
        try:
            _write_pcm16_wav(wav_path, audio, sample_rate=16_000)
            proc = subprocess.run(
                [
                    str(self.cli_path),
                    "--model",
                    str(self.model_path),
                    "-l",
                    language,
                    "--timestamps",
                    "none",
                    str(wav_path),
                ],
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
            raise RuntimeError(f"transcribe-cli failed: {msg}")
        text = extract_transcript_text(proc.stdout)
        return ([GgufSegment(text=text)] if text else []), {"backend": "transcribe.cpp"}
