"""Deng desktop application: native window over the loopback server.

Usage:
    python desktop.py                 # native window (dev)
    Deng(.exe)                        # native window (packaged)
    Deng(.exe) --server               # headless loopback server
    Deng(.exe) --port 9000 --model-dir /path/to/ct2-ckb
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deng Sorani dictation")
    parser.add_argument("--model-dir", type=Path, help="Explicit CT2 checkpoint override")
    parser.add_argument("--asr-root", type=Path, help="ASR checkpoint root")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--server",
        action="store_true",
        help="Run the loopback server without opening a window",
    )
    return parser


def _log_crash() -> None:
    try:
        from server.provision import user_data_dir

        log = user_data_dir() / "deng-crash.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
            traceback.print_exc(file=fh)
    except Exception:
        pass


_LOADING_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Deng</title>
<style>
  body{margin:0;height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#141210;color:#F7F3EA;font-family:system-ui,sans-serif}
  h1{font-size:22px;font-weight:600;letter-spacing:.04em}
  #bar{width:280px;height:6px;border-radius:3px;background:#2a2624;margin-top:28px;overflow:hidden}
  #fill{height:100%;width:0;background:#E5484D;border-radius:3px;transition:width .2s}
  #msg{margin-top:14px;font-size:12px;color:#8d857c}
  #err{margin-top:14px;font-size:13px;color:#E5484D;max-width:420px;text-align:center;display:none;white-space:pre-wrap}
</style></head><body>
<h1>Deng</h1><div id="bar"><div id="fill"></div></div><div id="msg">Starting…</div><div id="err"></div>
<script>
function dengProgress(f,m){document.getElementById('fill').style.width=(f*100)+'%';document.getElementById('msg').textContent=m}
function dengReady(){document.getElementById('msg').textContent='Ready'}
function dengFail(m){document.getElementById('err').style.display='block';document.getElementById('err').textContent=m;document.getElementById('msg').textContent=''}
</script></body></html>"""


def _wait_ready(port: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/", timeout=1
            ) as response:
                if response.status < 500:
                    return True
        except Exception:
            pass
        time.sleep(0.1)
    return False


def _start_server(app, core, port: int):
    import uvicorn

    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, access_log=False, log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread


def _run_server(args: argparse.Namespace) -> int:
    import uvicorn

    from server.__main__ import build_app

    try:
        app, core, checkpoint = build_app(
            args.model_dir, args.asr_root, args.port
        )
    except Exception as exc:
        print(f"Deng: {exc}", file=sys.stderr, flush=True)
        return 1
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


def _run_gui(args: argparse.Namespace) -> int:
    import webview as wv

    port = args.port
    state: dict[str, object] = {}
    window = wv.create_window(
        "Deng",
        html=_LOADING_HTML,
        width=1180,
        height=780,
        min_size=(720, 540),
        text_select=True,
    )

    def progress(frac: float, message: str) -> None:
        try:
            window.evaluate_js(
                f"dengProgress({frac:.3f},{json.dumps(message)})"
            )
        except Exception:
            pass

    def bootstrap() -> None:
        try:
            from server.__main__ import build_app

            app, core, _checkpoint = build_app(
                args.model_dir, args.asr_root, port, progress=progress
            )
            server, _thread = _start_server(app, core, port)
            state["server"] = server
            state["core"] = core
            if _wait_ready(port):
                window.load_url(f"http://127.0.0.1:{port}/")
            else:
                window.evaluate_js(
                    "dengFail('Server did not become ready. Check deng-crash.log.')"
                )
        except Exception as exc:
            try:
                window.evaluate_js(
                    f"dengFail({json.dumps(f'{type(exc).__name__}: {exc}')})"
                )
            except Exception:
                pass

    threading.Thread(target=bootstrap, daemon=True).start()

    try:
        wv.start()
    finally:
        server = state.get("server")
        if server is not None:
            server.should_exit = True
        core = state.get("core")
        if core is not None:
            try:
                core.close()
            except Exception:
                pass
    return 0


def main() -> int:
    args = _parser().parse_args()
    if not 1024 <= args.port <= 65535:
        print("Port must be between 1024 and 65535", file=sys.stderr)
        return 2
    try:
        if args.server:
            return _run_server(args)
        return _run_gui(args)
    except Exception:
        _log_crash()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
