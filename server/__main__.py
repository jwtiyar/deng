"""Run Deng on HTTP loopback only."""

from __future__ import annotations

import argparse
import secrets
from dataclasses import replace
from pathlib import Path

import uvicorn

from .app import create_app
from .audio import MicrophoneRecorder, copy_text, load_whisper, play_audio
from .confirm import ZenityConfirmer
from .core import DengCore
from .provision import default_asr_root, is_frozen, resource_dir, user_data_dir
from .samples import SampleExporter, SampleExportError
from .security import SecuritySettings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deng standalone Sorani dictation")
    parser.add_argument("--model-dir", type=Path, help="Explicit CT2 checkpoint override")
    parser.add_argument("--asr-root", type=Path, help="ASR checkpoint root")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def build_app(
    model_dir: Path | None,
    asr_root: Path | None,
    port: int,
    progress=None,
):
    """Resolve the checkpoint and build the FastAPI app + core."""
    from .provision import ensure_checkpoint

    checkpoint, root = ensure_checkpoint(model_dir, asr_root, progress=progress)
    static_dir = resource_dir() / "dist"
    if not (static_dir / "index.html").is_file():
        raise SystemExit("Build the GUI first with: npm run build")
    # Frozen builds bundle the model read-only, so exports go in user data.
    sample_root = (user_data_dir() if is_frozen() else root) / "my_data"
    sample_root.mkdir(parents=True, exist_ok=True)
    sample_exporter = SampleExporter(sample_root)

    core = DengCore(
        model=None,
        model_name=checkpoint.name,
        recorder=MicrophoneRecorder(),
        player=play_audio,
        copier=copy_text,
    )
    core.start(lambda: load_whisper(checkpoint.path))
    settings = replace(
        SecuritySettings(),
        allowed_hosts=(
            f"127.0.0.1:{port}",
            f"localhost:{port}",
            "127.0.0.1:5173",
            "localhost:5173",
        ),
    )
    app = create_app(
        core,
        static_dir,
        settings=settings,
        session_secret=secrets.token_hex(32),
        confirmer=ZenityConfirmer(),
        sample_exporter=sample_exporter,
    )
    return app, core, checkpoint


def main() -> int:
    args = _parser().parse_args()
    if not 1024 <= args.port <= 65535:
        raise SystemExit("Port must be between 1024 and 65535")
    try:
        app, core, checkpoint = build_app(
            args.model_dir, args.asr_root or default_asr_root(), args.port
        )
    except (FileNotFoundError, SampleExportError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Deng: http://127.0.0.1:{args.port} · model: {checkpoint.name}", flush=True)
    try:
        uvicorn.run(
            app,
            host="127.0.0.1",
            port=args.port,
            access_log=False,
            log_level="warning",
        )
    finally:
        core.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
