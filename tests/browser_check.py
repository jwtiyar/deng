"""Run the production GUI in Chromium against the isolated browser harness."""

import csv
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import wave

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "test-results"
RAW = "دەم ئەسر بڕۆ برا"
CORRECTED = "دەباشە بڕۆ برا"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_server(process, port):
    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError("Browser harness exited before becoming ready")
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            connection.request("GET", "/")
            response = connection.getresponse()
            cookie = response.getheader("Set-Cookie", "")
            response.read()
            if response.status == 200 and cookie:
                connection.request(
                    "GET",
                    "/api/state",
                    headers={"Cookie": cookie.split(";", 1)[0]},
                )
                state = connection.getresponse()
                payload = json.loads(state.read())
                if state.status == 200:
                    if payload.get("model") != "ct2-ckb-test":
                        raise RuntimeError(f"Port {port} serves a different Deng instance")
                    return
        except OSError:
            pass
        finally:
            connection.close()
        time.sleep(0.1)
    raise RuntimeError("Browser harness did not become ready")


def main():
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    RESULTS.mkdir(exist_ok=True)
    sample_data = RESULTS / "sample-data"
    shutil.rmtree(sample_data, ignore_errors=True)
    confirm_log = RESULTS / "native-confirmations.txt"
    confirm_log.unlink(missing_ok=True)
    report = {"checks": [], "consoleErrors": [], "externalRequests": [], "viewports": {}, "port": port}
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        DENG_TEST_DATA_DIR=str(sample_data),
        DENG_TEST_CONFIRM_LOG=str(confirm_log),
        DENG_TEST_PORT=str(port),
    )
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "tests" / "browser_harness.py")],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    browser = None
    try:
        wait_for_server(server, port)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path="/usr/bin/chromium",
                headless=True,
                args=["--no-sandbox"],
            )
            context = browser.new_context(
                base_url=base,
                viewport={"width": 1440, "height": 1000},
                permissions=["clipboard-read", "clipboard-write"],
            )
            page = context.new_page()
            page.on("console", lambda message: report["consoleErrors"].append(message.text) if message.type == "error" else None)
            page.on("pageerror", lambda error: report["consoleErrors"].append(str(error)))
            page.on(
                "request",
                lambda request: report["externalRequests"].append(request.url)
                if request.url.startswith(("http://", "https://")) and not request.url.startswith(base)
                else None,
            )

            def check(name):
                report["checks"].append(name)

            def metrics(name):
                report["viewports"][name] = page.evaluate(
                    "({width: innerWidth, scrollWidth: document.documentElement.scrollWidth, height: document.documentElement.scrollHeight})"
                )

            page.goto(base, wait_until="domcontentloaded")
            record = page.get_by_role("button", name="Record", exact=True)
            record.wait_for()
            expect(page.locator(".model-name")).to_have_text("ct2-ckb-test")
            page.screenshot(path=str(RESULTS / "deng-desktop-idle.png"), full_page=True)
            metrics("desktop-idle")
            check("desktop idle renders the selected model")

            record.click()
            stop = page.get_by_role("button", name="Stop", exact=True)
            stop.wait_for()
            page.screenshot(path=str(RESULTS / "deng-desktop-recording.png"), full_page=True)
            check("record starts the microphone state")

            stop.click()
            raw = page.locator(".pane.raw p")
            raw.wait_for()
            expect(raw).to_have_text(RAW)
            transcript = page.get_by_role("textbox", name="Corrected transcript")
            transcript.fill(CORRECTED)
            page.get_by_text("2 changes", exact=True).wait_for()
            page.screenshot(path=str(RESULTS / "deng-desktop-review.png"), full_page=True)
            metrics("desktop-review")
            check("stop transcribes and editing reports a two-word diff")

            polled = page.evaluate(
                "async () => await (await fetch('/api/state')).json()"
            )
            assert "raw_prediction" not in polled, polled
            expect(raw).to_have_text(RAW)
            expect(transcript).to_have_value(CORRECTED)
            check("routine polling omits transcript while the approved review stays visible")

            hotwords = page.get_by_role("switch", name="English dev hotwords")
            hotwords.click()
            expect(hotwords).to_have_attribute("aria-checked", "true")
            check("hotwords toggle reaches the inference core")

            page.get_by_role("button", name="Replay", exact=True).click()
            check("replay command completes")
            page.get_by_role("button", name="Copy", exact=True).click()
            expect(page.get_by_text("Corrected text copied", exact=True).first).to_be_visible()
            clipboard = page.evaluate("navigator.clipboard.readText()")
            assert clipboard == CORRECTED, (clipboard, CORRECTED)
            check("copy places the corrected transcript on the clipboard")

            page.get_by_role("button", name="Commands", exact=True).click()
            palette = page.get_by_role("dialog", name="Command palette")
            palette.wait_for()
            expect(palette.get_by_role("combobox", name="Search commands")).to_be_visible()
            page.screenshot(path=str(RESULTS / "deng-command-palette.png"), full_page=True)
            page.keyboard.press("Escape")
            expect(palette).to_be_hidden()
            check("command palette opens and closes accessibly")

            save = page.get_by_role("button", name="Save Sample", exact=True)
            save.wait_for()
            page.keyboard.press("Control+s")
            page.get_by_text("Saved 0001.wav", exact=False).first.wait_for()
            expect(save).to_be_disabled()
            expect(page.get_by_role("button", name="Replay", exact=True)).to_be_disabled()
            expect(page.get_by_role("button", name="Copy", exact=True)).to_be_enabled()
            with wave.open(str(sample_data / "clips" / "0001.wav"), "rb") as wav:
                assert wav.getnchannels() == 1
                assert wav.getsampwidth() == 2
                assert wav.getframerate() == 16000
                assert wav.getnframes() == 76800
            with (sample_data / "metadata.tsv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            assert len(rows) == 1, rows
            assert rows[0]["path"] == "clips/0001.wav"
            assert rows[0]["sentence"] == CORRECTED
            assert rows[0]["raw_prediction"] == RAW
            assert rows[0]["duration_s"] == "4.80"
            check("Save Sample writes WAV plus corrected and predicted text once")

            for width in (320, 375, 430, 728, 1100):
                page.set_viewport_size({"width": width, "height": 900})
                page.wait_for_timeout(100)
                metrics(f"review-{width}")
                assert report["viewports"][f"review-{width}"]["scrollWidth"] <= width + 1
            page.set_viewport_size({"width": 390, "height": 844})
            page.screenshot(path=str(RESULTS / "deng-mobile-review.png"), full_page=True)
            metrics("mobile-review")
            check("review has no horizontal overflow from 320px through desktop")

            page.get_by_role("button", name="Clear", exact=True).click()
            dialog = page.get_by_role("alertdialog")
            dialog.wait_for()
            dialog.get_by_role("button", name="Clear transcript").click()
            page.locator(".empty-proof").wait_for()
            page.screenshot(path=str(RESULTS / "deng-mobile-idle.png"), full_page=True)
            metrics("mobile-idle")
            check("clear uses one browser confirmation and returns to idle")

            native_actions = confirm_log.read_text(encoding="utf-8").splitlines()
            report["nativeConfirmations"] = native_actions
            assert native_actions == [
                "Start microphone recording",
                "Stop recording and reveal the transcript",
                "Save current WAV and both transcripts for fine-tuning",
            ], native_actions
            check("native prompts limited to record, stop, and save")

            assert not report["consoleErrors"], report["consoleErrors"]
            assert not report["externalRequests"], report["externalRequests"]
            check("no browser console errors or external requests")
            context.close()
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
        (RESULTS / "browser-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
