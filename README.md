# Deng — دەنگ

Deng is a **pure native cross-platform desktop application** (Linux, Windows, macOS) for offline Sorani Kurdish dictation. It is built with **Python + Qt 6 Widgets (`PySide6-Essentials`)** and calls **faster-whisper / CTranslate2** directly in-process — no browser, no WebView, no Chromium, no Electron, no Tauri, and no local HTTP server.

It reads the newest valid CTranslate2 checkpoint (`ct2-ckb*`) from the sibling `kurdish-asr` project (or the bundled/downloaded model in packaged builds). It never trains, fine-tunes, or runs LoRA.

**Daily dictation and fine-tuning export are separate actions.** **Copy** copies only the corrected text for daily use. **Save Sample** explicitly writes the current WAV, corrected `sentence`, and original `raw_prediction` to `my_data/` for a later fine-tuning run. Unsaved edits are never written to disk.

## What it does

- Native Qt 6 Take Sheet window with bundled Geist, Geist Mono, and Noto Naskh Arabic fonts for crisp Sorani RTL shaping on every OS.
- Record and stop 16 kHz mono microphone input via PortAudio (`sounddevice`).
- Replay the current clip directly in Python.
- Transcribe offline on CPU with `faster-whisper` (`int8`), with zero network or Hugging Face fallback.
- Compare the read-only raw prediction against an editable RTL correction with live word diff.
- Copy corrected text via the native Qt clipboard (Wayland, X11, Windows, macOS).
- Save Sample with exclusive WAV creation (`clips/0001.wav`) and four-column `metadata.tsv` export protected by cross-process locking (`fcntl` on POSIX, `msvcrt` on Windows) and exact-row rollback.
- Clear with a native confirmation dialog defaulting to Cancel, toggle English dev hotwords, and drive every action from the keyboard-accessible Command Palette (`Ctrl+K`).

```text
Qt 6 Widgets (DengWindow) ↔ DengController (signals + worker pool) ↔ DengCore ↔ faster-whisper / PortAudio
```

## Requirements

- Linux (with PortAudio, e.g. `libportaudio2`), Windows, or macOS.
- Python 3.12+ (3.14 tested locally) and `uv`.
- A working microphone for live recording.

## Setup and run

```bash
cd /home/jwty/My-projects-Vibe/deng
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m deng
```

For a runtime-only environment, install `requirements.txt` instead of `requirements-dev.txt`.

On Linux, `scripts/deng-desktop.sh` launches the native Qt app directly against `../kurdish-asr` so it always picks up the newest `ct2-ckb*` checkpoint. `desktop/deng.desktop` installs into `~/.local/share/applications/deng.desktop` with the icon in `desktop/deng.png`.

## Keyboard shortcuts

| Key | Action |
|---|---|
| `Ctrl+Shift+Space` | Record / stop |
| `Ctrl+Shift+P` | Replay the current clip |
| `Ctrl+Shift+C` | Copy corrected text |
| `Ctrl+S` | Save Sample (WAV + raw and corrected text) |
| `Ctrl+Shift+L` | Ask to clear the current take |
| `Ctrl+Shift+H` | Toggle English dev hotwords |
| `Ctrl+K` | Open the command palette |

## Checkpoint selection and offline loading

By default, source checkouts resolve checkpoints from:

```text
<parent of deng>/kurdish-asr
```

Deng inspects direct children starting with `ct2-ckb` containing regular, non-symlink `config.json`, `model.bin`, and `vocabulary.json`, selecting the newest `model.bin` mtime (tie-broken by name).

Override discovery when needed:

```bash
.venv/bin/python -m deng --asr-root /path/to/kurdish-asr
.venv/bin/python -m deng --model-dir /path/to/ct2-checkpoint
```

In packaged builds, model resolution order is: `--model-dir` → `DENG_ASR_ROOT` → bundled `models/` → per-user data dir (`~/.local/share/deng/models`, `%APPDATA%/deng/models`, `~/Library/Application Support/deng/models`). If missing, packaged builds download `deng-model-ct2-ckb.zip` from the `model-v3` GitHub release (`DENG_MODEL_URL` overrides the URL; `DENG_AUTO_MODEL=1` enables download in source runs).

**Offline tokenizer verification:** Deng sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and passes `local_files_only=True` to `faster-whisper`. Older CT2 exports without `tokenizer.json` use the bundled `deng/assets/whisper-multilingual-tokenizer.json` only after verifying its complete token-to-index mapping against the checkpoint's `vocabulary.json`.

**Privacy:** the active `ct2-ckb` checkpoint may contain personal voice data merged into its weights. Do not publish private checkpoints or clips.

Save Sample writes to `<asr-root>/my_data/` in source runs, and to `<user-data-dir>/my_data/` in frozen packaged builds (because bundled model dirs are read-only).

## Packaging and releases

`deng.spec` builds a lean onedir bundle containing only `PySide6-Essentials` (`QtCore`, `QtGui`, `QtWidgets`), bundled fonts, the offline tokenizer, `libportaudio.so.2` (on Linux), and the ML stack. `QtWebEngine`, `QtQml`, `QtQuick`, `QtPdf`, `pywebview`, and HTTP packages are explicitly excluded.

```bash
.venv/bin/pyinstaller deng.spec --noconfirm --distpath dist-pkg --workpath build
```

`.github/workflows/release.yml` runs the test suite on Linux, Windows, and macOS on every `v*` tag, then builds:

- `deng-linux-x64.AppImage`
- `deng-macos-arm64.zip` (`Deng.app` with `.icns` icon)
- `deng-windows-x64.zip`

## Verification

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
uv pip check --python .venv/bin/python
bash -n scripts/deng-desktop.sh scripts/package-model.sh
desktop-file-validate desktop/deng.desktop
```

## Project layout

```text
desktop.py          PyInstaller entrypoint
deng/
  __main__.py       `python -m deng` entrypoint
  models.py         read-only ct2-ckb* checkpoint discovery
  provision.py      model resolution, download fallback, per-OS data dirs
  core.py           thread-safe recording/transcription state and purge
  samples.py        cross-platform WAV + metadata.tsv exporter with rollback
  audio.py          PortAudio recorder/player and offline Whisper loader
  text.py           Sorani Unicode normalization and dev-term cleanup
  diff.py           word diff and clock/take formatting
  assets/           bundled offline Whisper tokenizer and SIL OFL fonts
  ui/
    app.py          QApplication setup, crash log, and --smoke-test flag
    controller.py   Qt signal bridge and single-worker executor
    window.py       native Take Sheet main window
    widgets.py      StatusLamp, TapeWidget, ToggleSwitch, buttons, equalizer
    dialogs.py      CommandPaletteDialog and ClearConfirmDialog
    theme.py        palette, font loader, and QSS stylesheet
    icons.py        2x HiDPI QPainter vector icons
tests/              core, audio, model, diff, provision, export, and Qt UI tests
```
