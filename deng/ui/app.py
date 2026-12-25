"""CLI entrypoint and QApplication bootstrap for Deng."""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from ..provision import resource_dir, user_data_dir
from .controller import DengController
from .theme import build_stylesheet, load_fonts
from .window import DengWindow


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deng Sorani dictation")
    parser.add_argument("--model-dir", type=Path, help="Explicit CT2 checkpoint override")
    parser.add_argument("--asr-root", type=Path, help="ASR checkpoint root")
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    return parser


def _log_crash() -> None:
    try:
        log = user_data_dir() / "deng-crash.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
            traceback.print_exc(file=fh)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        app = QApplication.instance() or QApplication(sys.argv[:1])
        app.setApplicationName("Deng")
        app.setDesktopFileName("deng")

        icon_path = resource_dir() / "desktop" / "deng.png"
        if not icon_path.is_file():
            icon_path = Path(__file__).resolve().parents[2] / "desktop" / "deng.png"
        if icon_path.is_file():
            app.setWindowIcon(QIcon(str(icon_path)))

        fonts = load_fonts()
        app.setStyleSheet(build_stylesheet(fonts))

        controller = DengController()
        window = DengWindow(controller, fonts)

        if args.smoke_test:
            exit_code = [1]

            def on_status(status: dict) -> None:
                state = status.get("state")
                if state == "idle":
                    model = status.get("model") or ""
                    print(f"Deng ready: model={model}", flush=True)
                    exit_code[0] = 0
                    controller.shutdown()
                    app.exit(0)
                elif state == "error":
                    print(f"Deng error: {status.get('error') or 'unknown'}", file=sys.stderr, flush=True)
                    exit_code[0] = 1
                    controller.shutdown()
                    app.exit(1)

            def on_fail(message: str) -> None:
                print(f"Deng bootstrap failed: {message}", file=sys.stderr, flush=True)
                exit_code[0] = 1
                controller.shutdown()
                app.exit(1)

            controller.status_changed.connect(on_status)
            controller.bootstrap_failed.connect(on_fail)
            window.show()
            controller.start_bootstrap(args.model_dir, args.asr_root)
            app.exec()
            return exit_code[0]

        window.show()
        controller.start_bootstrap(args.model_dir, args.asr_root)
        return app.exec()
    except Exception:
        _log_crash()
        raise
