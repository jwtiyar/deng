# Deng

Deng is a cross-platform desktop application for offline Sorani Kurdish dictation on Linux, Windows, and macOS. It uses Python and Qt 6 Widgets (`PySide6-Essentials`) and runs `faster-whisper` with CTranslate2 in the same process. It uses no browser, WebView, Chromium, Electron, Tauri, or local HTTP server.

Deng loads the newest valid `ct2-ckb*` checkpoint from the sibling `kurdish-asr` directory, or from the bundled or downloaded model directory in packaged builds. It does not train, fine-tune, or run LoRA.

Daily dictation and dataset export are separate actions. Copy places the corrected text on the clipboard. Save Sample writes the current WAV, the corrected `sentence`, and the original `raw_prediction` to `my_data/` for later fine-tuning. Unsaved edits stay in memory.

## What it does

- Displays a Qt 6 Take Sheet window with bundled Geist, Geist Mono, and Noto Naskh Arabic fonts for Sorani RTL shaping on each OS.
- Records and stops 16 kHz mono microphone input with PortAudio (`sounddevice`).
- Replays the current clip in Python.
- Transcribes offline on CPU with `faster-whisper` (`int8`), with no network or Hugging Face fallback.
- Shows the read-only raw prediction beside an editable RTL correction with a live word diff.
- Copies corrected text to the native Qt clipboard on Wayland, X11, Windows, and macOS.
- Saves samples with exclusive WAV creation (`clips/0001.wav`) and four-column `metadata.tsv` rows guarded by cross-process locking (`fcntl` on POSIX, `msvcrt` on Windows) and exact-row rollback.
- Prompts before clearing with a confirmation dialog that defaults to Cancel, toggles English dev hotwords, and exposes every action in the command palette (`Ctrl+K`).

```text
Qt 6 Widgets (DengWindow) -> DengController (signals and worker pool) -> DengCore -> faster-whisper and PortAudio
```

## Requirements

- Linux with PortAudio (such as `libportaudio2`), Windows, or macOS.
- Python 3.12 or newer (3.14 tested locally) and `uv`.
- A working microphone for live recording.

## Setup and run

```bash
cd deng
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m deng
```

For a runtime-only environment, install `requirements.txt` instead of `requirements-dev.txt`.

On Linux, `scripts/deng-desktop.sh` launches the Qt app against `../kurdish-asr` so it loads the newest `ct2-ckb*` checkpoint. `desktop/deng.desktop` installs to `~/.local/share/applications/deng.desktop` with the icon at `desktop/deng.png` (update `Exec=` if launching from a source checkout).

## Keyboard shortcuts

| Key | Action |
|---|---|
| `Ctrl+Shift+Space` | Record or stop |
| `Ctrl+Shift+P` | Replay the current clip |
| `Ctrl+Shift+C` | Copy corrected text |
| `Ctrl+S` | Save Sample (WAV, raw text, and corrected text) |
| `Ctrl+Shift+L` | Ask to clear the current take |
| `Ctrl+Shift+H` | Toggle English dev hotwords |
| `Ctrl+K` | Open the command palette |

## Models

The in-app **Models** dialog lists every offline model with one-click download, unpacking, and switching. Descriptions are backed by a held-out WER/CER evaluation (tables and methodology: [Hugging Face `jwtiyar/tinyasr-ckb`](https://huggingface.co/jwtiyar/tinyasr-ckb)).

| Model | Size | Best for |
|---|---|---|
| Whisper Small CKB (`ct2-ckb`) | ~215 MB | Best accuracy on short read speech; slower on CPU. Degrades on long recordings — prefer a TinyASR model for long audio. |
| TinyASR ku (Telegram, baseline) | ~37 MB | Fastest. Best TinyASR for read speech & rare words; can drop short greetings. |
| TinyASR ckb-short (fine-tuned) | ~37 MB | Fastest. Best for very short greetings; some drift on read speech & rare words. |
| TinyASR ku-blend-0.85 (soup) | ~37 MB | Fastest. Best all-rounder for dictation & long audio (lowest WER on 4-minute streams); small read-speech cost. |

Standalone downloads (identical files, no app required):

- `ckb-short.tzf.gz` and `ku-blend-0.85.tzf.gz` — [GitHub release `models-tinyasr-v1`](https://github.com/jwtiyar/deng/releases/tag/models-tinyasr-v1) and [Hugging Face `jwtiyar/tinyasr-ckb`](https://huggingface.co/jwtiyar/tinyasr-ckb)
- `ku.tzf.gz` (unmodified baseline) — [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)
- Whisper Small CKB checkpoint (`deng-model-ct2-ckb.zip`) — [GitHub release `model-v3`](https://github.com/jwtiyar/deng/releases/tag/model-v3)

## Checkpoint selection and offline loading

By default, source checkouts look for checkpoints in:

```text
<parent of deng>/kurdish-asr
```

Deng checks direct children whose names start with `ct2-ckb` and that contain regular, non-symlink `config.json`, `model.bin`, and `vocabulary.json` files. It picks the newest `model.bin` modification time and breaks ties by name.

You can override discovery with these flags:

```bash
.venv/bin/python -m deng --asr-root /path/to/kurdish-asr
.venv/bin/python -m deng --model-dir /path/to/ct2-checkpoint
```

In packaged builds, model resolution checks `--model-dir`, then `DENG_ASR_ROOT`, then bundled `models/`, and then the per-user data directory (`~/.local/share/deng/models`, `%APPDATA%/deng/models`, or `~/Library/Application Support/deng/models`). If no model is found, packaged builds download `deng-model-ct2-ckb.zip` from the `model-v3` GitHub release. `DENG_MODEL_URL` overrides the download URL, and `DENG_AUTO_MODEL=1` enables downloads in source runs.

Deng sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and passes `local_files_only=True` to `faster-whisper`. Older CTranslate2 exports without `tokenizer.json` use the bundled `deng/assets/whisper-multilingual-tokenizer.json` after verifying that its token-to-index map matches the checkpoint's `vocabulary.json`.

The active `ct2-ckb` checkpoint may contain personal voice data merged into its weights. Do not publish private checkpoints or clips.

Save Sample writes to `<asr-root>/my_data/` in source runs and to `<user-data-dir>/my_data/` in frozen packaged builds because bundled model directories are read-only.

## Packaging and releases

`deng.spec` builds an onedir bundle with `PySide6-Essentials` (`QtCore`, `QtGui`, `QtWidgets`), bundled fonts, the offline tokenizer, `libportaudio.so.2` on Linux, and the inference dependencies. It excludes `QtWebEngine`, `QtQml`, `QtQuick`, `QtPdf`, `pywebview`, and HTTP packages.

```bash
.venv/bin/pyinstaller deng.spec --noconfirm --distpath dist-pkg --workpath build
```

`.github/workflows/release.yml` runs the test suite on Linux, Windows, and macOS for each `v*` tag and builds:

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
  core.py           thread-safe recording and transcription state
  samples.py        cross-platform WAV and metadata.tsv exporter with rollback
  audio.py          PortAudio recorder and player and offline Whisper loader
  text.py           Sorani Unicode normalization and dev-term cleanup
  diff.py           word diff and clock/take formatting
  assets/           bundled offline Whisper tokenizer and SIL OFL fonts
  ui/
    app.py          QApplication setup, crash log, and --smoke-test flag
    controller.py   Qt signal bridge and single-worker executor
    window.py       Take Sheet main window
    widgets.py      StatusLamp, TapeWidget, ToggleSwitch, buttons, equalizer
    dialogs.py      CommandPaletteDialog and ClearConfirmDialog
    theme.py        palette, font loader, and QSS stylesheet
    icons.py        2x HiDPI QPainter vector icons
tests/              core, audio, model, diff, provision, export, and Qt UI tests
```

## License

Code in this repository is licensed under [MIT](LICENSE), copyright 2026 Jutyar Ali Nariman. Bundled fonts keep their SIL Open Font License notices.

## Third-Party Licenses & Credits

Full license texts and modification notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (also shipped inside release bundles).

- **[dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)** (`tinyasr-cli` runtime) — Apache License 2.0
- **[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)** (`ku.tzf`, plus modified derivatives `ckb-short.tzf` and `ku-blend-0.85.tzf`) — Apache License 2.0. Upstream models were trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (CC BY 3.0).
- **[Silero VAD](https://github.com/snakers4/silero-vad)** (`silero_vad.onnx`) — MIT License
- **Whisper Small CKB** (`ct2-ckb`) — fine-tuned CTranslate2 conversion of OpenAI Whisper Small (MIT License)

Inclusion of these components does not imply endorsement by any upstream author or organization.
