# Deng — دەنگ

Deng is a standalone, local-only Sorani dictation GUI. It reads the newest valid CTranslate2 checkpoint from the separate `kurdish-asr` project. It does not train, fine-tune, or run LoRA.

**Daily dictation and fine-tuning export are separate actions.** **Copy** copies only the corrected text for daily use. **Save Sample** explicitly writes the current WAV, corrected `sentence`, and original `raw_prediction` to `kurdish-asr/my_data/` for a later fine-tuning run. Unsaved review text is never written to the dataset.

## What it does

- Record and stop 16 kHz mono microphone input.
- Replay the current clip inside Python.
- Transcribe on CPU with faster-whisper int8, entirely offline.
- Compare the raw prediction with an editable correction.
- Copy corrected text for daily dictation, or explicitly Save Sample with WAV + both texts for fine-tuning.
- Clear with confirmation and toggle English dev hotwords.
- Open a keyboard-accessible command palette.
- Expose a deny-by-default local agent bridge with transcript redaction.

```text
Browser GUI ↔ HTTP on 127.0.0.1 ↔ FastAPI / DengCore ↔ faster-whisper
                    ↔ native Zenity approval for sensitive actions
```

Audio bytes never cross the HTTP API; Save Sample writes the WAV inside Python. Raw transcript text is returned only in the approved stop response. Save Sample first sends only the take ID for native approval; a short-lived, single-use approval header is validated before a second request sends both texts over loopback solely for the local metadata row. Routine status responses contain status, durations, and numeric level peaks only.

## Requirements

- Linux with a working microphone and PortAudio.
- Zenity at `/usr/bin/zenity` for native sensitive-action confirmation. If it is unavailable, times out, or is cancelled, the requested action fails closed.
- Node.js 24 or newer; npm 11.20 is pinned in `package.json`.
- Python 3.14 (the tested version) and `uv`.
- Chromium at `/usr/bin/chromium` only for the optional browser check.

## Setup and run

```bash
cd /home/jwty/My-projects-Vibe/deng
npm ci
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
npm start
```

Open <http://127.0.0.1:8765>. `npm start` builds the production GUI and then starts the loopback server. The model loads in the background.

For a desktop launcher, `scripts/deng-desktop.sh` starts the same loopback server when needed, opens the GUI in the default browser, and restarts the server if a newer `ct2-ckb*` checkpoint appears. `desktop/deng.desktop` is the installed entry point; it uses the icon in `desktop/deng.png`.

For a production-only Python environment, install `requirements.txt` instead of `requirements-dev.txt`. There is intentionally no Vite dev-server script: the application uses the built GUI and the loopback session issued by FastAPI.

## Desktop app and packaging

`desktop.py` opens Deng in a native PyWebView window (WebView2 on Windows, bundled QtWebEngine on Linux and macOS) instead of a browser tab. It starts the same loopback server in-process, shows a progress screen while an ASR model downloads on first run, then loads the GUI.

```bash
pip install -r requirements-desktop.txt   # pywebview + PySide6 + pyinstaller
python desktop.py --port 8765             # native window
python desktop.py --server                # headless loopback server
```

Frozen builds are produced by `deng.spec` (`pyinstaller deng.spec`). The bundle ships `dist/`, the server package data, and optionally `models/ct2-ckb*`; model resolution order is `--model-dir`, `DENG_ASR_ROOT`, bundled `models/`, then the per-user data dir (`~/.local/share/deng/models`, `%APPDATA%/deng/models`, `~/Library/Application Support/deng/models`). When no checkpoint exists, packaged builds download `deng-model-ct2-ckb.zip` from the `model-v3` GitHub release (`DENG_MODEL_URL` overrides the URL; `DENG_AUTO_MODEL=1` enables the same fallback for source runs).

`.github/workflows/release.yml` builds a Windows zip, a macOS `.app` zip, and a Linux AppImage on `v*` tags. Publish the model once with `scripts/package-model.sh` and `gh release upload model-v3 <zip>`; CI bundles it into installers when the asset exists and the app falls back to first-run download otherwise.

## Checkpoint selection and offline loading

By default, Deng resolves this path relative to the project, rather than hardcoding a username:

```text
<parent of deng>/kurdish-asr
```

In the current layout that is `/home/jwty/My-projects-Vibe/kurdish-asr`.

Deng examines direct children whose names start with `ct2-ckb`. A valid checkpoint contains regular, non-symlink files:

- `config.json`
- `model.bin`
- `vocabulary.json`

Symlinked checkpoint directories and file escapes are rejected. Deng selects the newest `model.bin` modification time, using the checkpoint name as the tie-breaker. It reads the checkpoint in place; it does not copy or publish model weights.

Override discovery when needed:

```bash
npm run build
.venv/bin/python -m server --asr-root /absolute/path/to/kurdish-asr
.venv/bin/python -m server --model-dir /absolute/path/to/ct2-checkpoint
.venv/bin/python -m server --port 8766
```

`--model-dir` is a trusted local CLI override, not an HTTP parameter. There is no client-supplied model or file route. The server always binds to `127.0.0.1`; there is no non-loopback host option.

Save Sample writes only to `<asr-root>/my_data/` (by default `/home/jwty/My-projects-Vibe/kurdish-asr/my_data`). `--asr-root` changes both checkpoint discovery and this export directory; `--model-dir` does not. Packaged builds write to `<user-data-dir>/my_data/` instead because the bundled model directory is read-only. Clients cannot supply a destination path.

### No Hugging Face fallback

Deng sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, and passes `local_files_only=True` to faster-whisper. A checkpoint's own regular `tokenizer.json` is preferred; a symlinked tokenizer is rejected.

Older CT2 exports omitted `tokenizer.json`, which makes faster-whisper try `Tokenizer.from_pretrained("openai/whisper-tiny")`. Deng instead supplies `server/assets/whisper-multilingual-tokenizer.json` directly. Before using it, Deng verifies the complete token-to-index mapping against the checkpoint's `vocabulary.json`. The current checkpoint and bundled tokenizer both contain exactly 51,865 matching tokens. A mismatch fails locally with an instruction to provide the checkpoint's own tokenizer; Deng never silently substitutes an incompatible tokenizer or accesses the network.

**Privacy:** the active `ct2-ckb` checkpoint may contain personal voice data merged into its weights. Do not publish it or the source project's private clips.

## Using the GUI

| Key | Action |
|---|---|
| `Ctrl+Shift+Space` | Record / stop |
| `Ctrl+Shift+P` | Replay the current clip |
| `Ctrl+Shift+C` | Copy the corrected text for daily use |
| `Ctrl+S` | Save WAV + corrected and predicted texts for fine-tuning |
| `Ctrl+Shift+L` | Ask to clear the current take |
| `Ctrl+Shift+H` | Toggle English dev hotwords |
| `Ctrl+K` or `Cmd+K` | Open the command palette |

Browsers and operating systems reserve some key combinations. If a shortcut does not reach the page, use the visible button instead.

### Native approval and transcript lifetime

- **Record** opens a native Deng dialog for microphone start. **Stop** opens a second dialog for stopping and revealing the transcript. This prevents a direct HTTP client or in-page agent from cutting off a take or reading its result without explicit approval.
- **Save Sample** requires native approval and approves a raw-free intent first; only the follow-up commit contains either transcript. **Replay**, **hotword changes**, and **logout** do not use native confirmation. **Clear** uses only its accessible browser dialog. These secondary routes still require session, origin, CSRF, and rate-limit checks, plus core action tokens where applicable.
- For Record, Stop, and Save Sample, cancelling, dismissing, timing out, or lacking a working desktop dialog returns `403` and does not execute the action. Dialogs default to Cancel and only one native dialog may be open at a time.
- Every approval is bound to a server-side action token containing the exact core state, private generation, and take ID. If another action or a purge changes that state while the dialog is open, the request fails with `409` and does not execute the stale approval. Transcript consumption and Save Sample are bound to the original take as well. Save Sample returns a 30-second, single-use header token bound to that action token and session; invalid or expired tokens are rejected before the commit body is read. The live action token is revalidated before reading, and subsequent mutations invalidate outstanding approvals.
- Save Sample chooses the next numeric WAV without overwriting, writes mono 16 kHz 16-bit PCM, and appends `path`, normalized corrected `sentence`, two-decimal `duration_s`, and original `raw_prediction`. A hash check prevents substitution of the predicted text. Duplicate saves and replay after save are disabled; Copy remains available.
- Export validates the existing header, UTF-8 four-column rows, and final newline before creating a WAV. The configured root's device/inode is pinned on every open. Descriptor-relative no-follow opens and an interprocess lock protect numbering, append, and rollback across Deng processes. Metadata failure rolls back the new WAV and row; full-row hashes let rollback remove exactly one row in any order while preserving other writers' rows. A purge during export invalidates the take, rolls back its export, and returns `409` without waiting for the export to finish.
- Stop waits up to 60 seconds for transcription. The raw transcript is returned only in that approved stop response, then erased from server-side text state. Routine `GET /api/state` polling and replay/hotword responses omit `raw_prediction`; the browser preserves the already approved review locally. If transcription exceeds the timeout, any late unconsumed text remains unreachable through every API route until a purge, clear, or new take.
- Audio remains in Python for replay until a new take, successful Save Sample, clear, session replacement, logout, expiry, or shutdown. Logout, idle/absolute expiry, and session eviction purge transcript and audio state. A purge during transcription invalidates the late result so it cannot repopulate private state. Microphone, playback, model, and clipboard calls never hold the core state lock. Purge erases private state immediately; pending recorder cancellation is serialized with fresh starts so an old stream cannot be orphaned and stale cancellation cannot stop a new stream.
- Corrections are browser-local unless you explicitly choose Save Sample, which stores the corrected `sentence` in `metadata.tsv`. Reloading discards unsaved corrections. Deng is designed for one person and one active tab, not a multi-user deployment.

Clips shorter than 0.3 seconds are rejected, and recording is bounded to 30 seconds. Whisper has no Sorani language token, so inference uses `language="fa"`, beam size 5, VAD, and no previous-text conditioning.

A successful raw transcription is copied by Python when the system clipboard is available. **Copy** uses the browser clipboard for the current corrected text and is the daily-dictation action. If clipboard permission is denied, select and copy the text manually. **Save Sample** is the separate fine-tuning action: it stores the WAV and both text fields locally; Deng never starts training itself.

## Security and trust boundaries

Deng is designed for one person on one machine, not for a network deployment.

### HTTP and sessions

- Only `127.0.0.1` and `localhost` Host values on explicit loopback ports are accepted; other Host values receive `421`.
- Mutations require an exact same-HTTP-origin `Origin` and `X-Deng-Client: deng-web`. These public headers are CSRF controls, not a substitute for native user authorization.
- Index/session issuance rejects a mismatched `Origin` and `Sec-Fetch-Site` values other than `none` or `same-origin` before consuming the issuance rate-limit bucket. Normal direct browser navigation remains allowed.
- There is no permissive CORS configuration.
- `deng_session` is a signed, random server-side session identifier in an HttpOnly, `SameSite=Strict`, path-scoped cookie.
- Sessions have a 30-minute idle timeout, 12-hour absolute timeout, a 128-session bound, and explicit revocation through `DELETE /api/session`.
- Tampered, duplicate, expired, and revoked cookies are rejected. A random session secret is generated at startup, so restarting invalidates old sessions.
- Session issuance and sensitive actions have sliding-window rate limits.

**HTTP-loopback exception:** Secure cookies and HSTS are intentionally not enabled because the application uses plain HTTP on loopback. Do not expose Deng through a reverse proxy, tunnel, packet forwarder, or non-loopback bind. External deployment would require a new TLS and cookie review; it is not supported by this configuration.

### Request and response boundaries

- JSON bodies are limited to 16 KiB and validated with strict, extra-forbidding schemas. Save Sample approval accepts only `take_id`; its commit accepts only `take_id`, `sentence`, and `raw_prediction`, with the single-use token in `X-Deng-Save-Approval`. Both requests have session, origin, CSRF, rate-limit, and action-token checks, and native confirmation precedes issuance of the commit token.
- Sample export uses a fixed server-configured dataset root, never a client path. It rejects symlinked or replaced roots, clips, lock, and metadata destinations; verifies the raw-prediction hash; creates WAVs exclusively without overwriting; and rolls back partial or purged exports. Voice and transcripts are personal data collected only after explicit Save Sample approval; retention and deletion are managed in `my_data`.
- Only a regular, non-symlink `dist/index.html` and a real `dist/assets` directory directly inside `dist` are served. An index/assets-root symlink or escape is rejected at startup; static lookup also rejects file symlinks that escape the assets root. Source files, checkpoints, arbitrary paths, shell commands, SQL, and `eval` are not exposed.
- CSP uses a fresh nonce per index response, `default-src 'self'`, `object-src 'none'`, and `frame-ancestors 'none'`.
- Responses include `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, COOP/CORP, and a restrictive Permissions-Policy.
- Browser microphone, camera, and geolocation permissions are disabled; microphone capture belongs to Python.
- Errors are sanitized. Access logs are disabled, and the application does not log session tokens, audio, or transcript content.
- Model loading is offline and uses no telemetry or third-party runtime requests. The GUI makes no external requests.

### Native confirmation boundary

Microphone start, Stop/transcript reveal, and Save Sample approval call a server-side `Confirmer`. Production uses `ZenityConfirmer`, which invokes the fixed system executable with an argument list, no shell, a display/session environment allowlist, a 30-second timeout, and fail-closed error handling. Credentials, loader overrides such as `LD_PRELOAD`/`LD_AUDIT`, and agent-harness variables are not passed to the dialog process. Tests inject explicit fake confirmers; the default confirmer denies every action.

This blocks silent microphone, transcript-delivery, and sample-export requests from direct local HTTP clients and credentialed in-page agents. Replay, hotword changes, clear, and logout intentionally rely on their loopback session/origin/CSRF/rate-limit checks instead of native prompts; Clear also retains its browser dialog. Agent-driven actions still require browser confirmation. A same-user process that can automate the desktop, read process memory, or attach a debugger is outside this threat model.

### Agent bridge

`window.dengAgent` supports local `snapshot()`, `query()`, and `act()` inspection.

- Unmarked actions are denied.
- Microphone, replay, clipboard, Save Sample, hotword, clear, and transcript-edit actions are marked and require the person's browser confirmation when driven by an agent. Record/Stop and Save Sample additionally require native confirmation; other server-backed actions use only browser/agent confirmation.
- Transcript values use `data-agent-secret` and read as `[redacted]`; decorative waveform content is hidden.
- WebMCP and third-party agent registration are not enabled by default.

Redaction is not a defense against malicious same-origin script or browser developer tools. The primary API boundaries are loopback session/origin checks, native confirmation for microphone/transcript/export actions, and transcript-free status polling; CSP, same-origin-only assets, and absence of third-party script reduce script injection risk.

## Verification

```bash
npm test
npm run typecheck
npm run test:python
npm run build
npm run test:browser
npm audit
```

The Python suite includes regressions for direct-API confirmation bypass, one-time transcript delivery, logout/idle/absolute-expiry purges, in-flight transcription invalidation, consent races, active audio callbacks, blocking playback/recording purges, purge→immediate-restart cancellation, cold-cache offline loading, tokenizer mismatch, assets symlinks, cross-site quota consumption, and Save Sample format/numbering/rollback/raw-hash/duplicate/denial behavior. Save regressions also cover raw-free approval ordering, single-use, expired, and stale-action approvals, logout during commit, malformed metadata, symlinked or replaced roots, concurrent exporters, and forward/reverse rollback that preserves other rows. Prompt-policy regressions prove that Replay, Hotwords, Clear, and Logout skip the native confirmer while Record/Stop and Save Sample retain it. The frontend suite covers stale poll/command ordering and Clear's single browser dialog.

The browser check starts an isolated FastAPI server on a dynamically allocated loopback port and verifies the fake model identity before driving Chromium, so it cannot attach to a running real Deng instance. It uses synthetic audio, a fake model, and an explicit fake confirmer. It exercises record/stop/review/edit/replay/copy/clear, hotwords, the command palette, Save Sample, redacted routine polling, console errors, external requests, and widths from 320px through desktop. The browser check also asserts that native prompts are limited to Record, Stop, and Save Sample, while Clear uses one browser dialog. The save check writes and reads back an isolated WAV and four-column metadata row under ignored `test-results/sample-data/`; it never touches the real dataset. Reports and screenshots are written to ignored `test-results/`. Real microphone hardware and a real native dialog are not exercised by this headless harness.

Additional gates used for this project:

- Real inference with the automatically selected `ct2-ckb` checkpoint using an empty Hugging Face cache, offline flags, blocked network calls, and tokenizer/hub fallbacks forced to fail. The verified run produced text and created zero cache entries.
- React Doctor full project-source scan.
- `betterleaks dir .` and `betterleaks git .` from the project root. The Git scan is empty until the first commit; the directory scan covers the current working tree.
- Python dependency consistency via `uv pip check` and a dry-run of the pinned requirements.

## Project layout

```text
desktop.py     native window entry (PyWebView) and --server headless mode
server/
  models.py    read-only checkpoint discovery
  provision.py model lookup, first-run download, per-OS data dirs
  core.py      recording/transcription state, take authorization, and purge
  samples.py   explicit WAV + four-column metadata export with rollback
  audio.py     microphone, replay, clipboard, offline Whisper adapter
  confirm.py   fail-closed native user confirmation
  security.py  sessions, removal callbacks, and rate limits
  app.py       strict loopback API and static GUI serving
  assets/      vocabulary-checked offline Whisper tokenizer
src/
  components/  transport, tape, review, dialogs, screens
  hooks/       status and correction controller
  lib/         API, diff, formatting, view state, i18n
tests/         Python security/core tests and isolated Chromium check
```
