"""Qt signal controller bridging DengCore and SampleExporter with the GUI thread."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication

from ..audio import MicrophoneRecorder, load_whisper, play_audio
from ..core import CoreError, DengCore
from ..gguf import GgufWhisperAdapter
from ..tinyasr import TinyAsrAdapter
from ..model_store import (
    ModelEntry,
    delete_managed_model,
    import_ct2_dir,
    import_ct2_zip,
    import_gguf_file,
    list_models,
    load_active_model,
    save_active_model,
)
from ..provision import (
    ModelPreset,
    download_model,
    download_tzf_model,
    ensure_checkpoint,
    preset_dest_path,
    sample_data_dir,
    user_data_dir,
    user_models_dir,
)
from ..samples import SampleExporter, SampleExportError
from ..settings import (
    AppSettings,
    effective_sample_dir,
    load_settings,
    save_settings,
    validate_sample_dir,
)


def _load_model_entry(entry: ModelEntry) -> Any:
    if entry.format == "tinyasr":
        return TinyAsrAdapter(entry.path)
    if entry.format == "gguf":
        return GgufWhisperAdapter(entry.path)
    return load_whisper(entry.path)


class DengController(QObject):
    """Thread-safe controller that keeps all blocking work off the Qt GUI thread."""

    bootstrap_progress = Signal(float, str)
    bootstrap_failed = Signal(str)
    status_changed = Signal(dict)
    transcript_ready = Signal(int, str)
    feedback_changed = Signal(str)
    error_occurred = Signal(str)
    pending_changed = Signal(str)
    copy_requested = Signal(str)

    _bootstrap_ready = Signal(object, object, str)
    _action_finished = Signal(str, bool, str, str)

    def __init__(
        self,
        *,
        core: DengCore | None = None,
        exporter: SampleExporter | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.core: DengCore | None = core
        self.exporter: SampleExporter | None = exporter
        self._model_dir: Path | None = None
        self._asr_root: Path | None = None
        self._active_model: ModelEntry | None = None
        self._pending = ""
        self._last_take_id = -1
        self._shutting_down = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="deng-action")

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self.poll)

        self.copy_requested.connect(self._apply_clipboard, Qt.ConnectionType.QueuedConnection)
        self._bootstrap_ready.connect(self._on_bootstrap_ready, Qt.ConnectionType.QueuedConnection)
        self._action_finished.connect(self._on_action_finished, Qt.ConnectionType.QueuedConnection)

        if self.core is not None:
            self.poll()

    def _apply_clipboard(self, text: str) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)

    def _thread_safe_copy(self, text: str) -> bool:
        if QGuiApplication.instance() is None:
            return False
        self.copy_requested.emit(text)
        return True

    def start_bootstrap(
        self,
        model_dir: Path | None = None,
        asr_root: Path | None = None,
    ) -> None:
        self._model_dir = model_dir
        self._asr_root = asr_root
        self._shutting_down = False
        self.bootstrap_progress.emit(0.0, "Locating Sorani ASR model…")

        def run() -> None:
            try:
                saved_entry = None if model_dir is not None else load_active_model(user_data_dir())
                if saved_entry is not None:
                    entry = saved_entry
                    root = asr_root or saved_entry.path.parent
                else:
                    checkpoint, root = ensure_checkpoint(
                        model_dir,
                        asr_root,
                        progress=lambda frac, msg: self.bootstrap_progress.emit(frac, msg),
                    )
                    entry = ModelEntry(
                        name=checkpoint.name,
                        format="ct2",
                        path=checkpoint.path,
                        size_bytes=0,
                        managed=False,
                    )
                if self._shutting_down:
                    return
                self._active_model = entry
                if self._asr_root is None:
                    self._asr_root = root
                settings = load_settings(user_data_dir())
                default_export = sample_data_dir(root)
                export_dir = effective_sample_dir(settings, default_export)
                export_dir.mkdir(parents=True, exist_ok=True)
                exporter = SampleExporter(export_dir)
                core = DengCore(
                    model=None,
                    model_name=entry.name,
                    recorder=MicrophoneRecorder(),
                    player=play_audio,
                    copier=self._thread_safe_copy,
                )
                core.start(lambda: _load_model_entry(entry))
                if self._shutting_down:
                    core.close()
                    return
                self._bootstrap_ready.emit(core, exporter, entry.name)
            except Exception as exc:
                if not self._shutting_down:
                    self.bootstrap_failed.emit(f"{type(exc).__name__}: {exc}")

        threading.Thread(target=run, name="deng-bootstrap", daemon=True).start()

    def retry_bootstrap(self) -> None:
        self.start_bootstrap(self._model_dir, self._asr_root)

    def _on_bootstrap_ready(self, core: DengCore, exporter: SampleExporter, model_name: str) -> None:
        if self._shutting_down:
            core.close()
            return
        self.core = core
        self.exporter = exporter
        self.bootstrap_progress.emit(1.0, f"Loading model · {model_name}")
        self.poll()

    def _sync_timer(self, state: str) -> None:
        if self._shutting_down or self.core is None:
            self._poll_timer.stop()
            return
        if state == "recording":
            interval = 50
        elif state in ("loading", "transcribing"):
            interval = 120
        else:
            self._poll_timer.stop()
            return
        if not self._poll_timer.isActive() or self._poll_timer.interval() != interval:
            self._poll_timer.start(interval)

    def poll(self) -> None:
        core = self.core
        if core is None or self._shutting_down:
            self._poll_timer.stop()
            return
        status = core.status()
        take_id = int(status.get("take_id") or 0)
        if status.get("state") == "review" and take_id != self._last_take_id:
            try:
                consumed = core.consume_transcript()
            except CoreError:
                consumed = status
            raw = str(consumed.get("raw_prediction") or "")
            if raw:
                self._last_take_id = int(consumed.get("take_id") or take_id)
                self.transcript_ready.emit(self._last_take_id, raw)
                status = {**consumed, "raw_prediction": ""}
            else:
                status = consumed
        self.status_changed.emit(status)
        self._sync_timer(str(status.get("state") or "idle"))

    def _run_action(self, name: str, fn) -> None:
        if self.core is None or self._pending or self._shutting_down:
            return
        self._pending = name
        self.pending_changed.emit(name)
        self.error_occurred.emit("")

        def task() -> None:
            try:
                feedback = fn() or ""
                self._action_finished.emit(name, True, "", feedback)
            except (CoreError, SampleExportError) as exc:
                self._action_finished.emit(name, False, exc.message, "")
            except Exception as exc:
                self._action_finished.emit(name, False, str(exc), "")

        self._executor.submit(task)

    def _on_action_finished(self, name: str, ok: bool, error: str, feedback: str) -> None:
        del name
        self._pending = ""
        self.pending_changed.emit("")
        if not ok and error:
            self.error_occurred.emit(error)
        elif feedback:
            self.feedback_changed.emit(feedback)
        self.poll()

    def toggle_record(self) -> None:
        core = self.core
        if core is None:
            return
        self._run_action("record", lambda: self._do_toggle_record(core))

    @staticmethod
    def _do_toggle_record(core: DengCore) -> str:
        token = core.action_token()
        core.toggle_record(token)
        return ""

    def replay(self) -> None:
        core = self.core
        if core is None:
            return
        self._run_action("replay", lambda: self._do_replay(core))

    @staticmethod
    def _do_replay(core: DengCore) -> str:
        token = core.action_token()
        core.replay(token)
        return ""

    def save_sample(self, sentence: str, raw_prediction: str) -> None:
        core = self.core
        exporter = self.exporter
        if core is None or exporter is None:
            return
        self._run_action(
            "save",
            lambda: self._do_save(core, exporter, sentence, raw_prediction),
        )

    @staticmethod
    def _do_save(
        core: DengCore,
        exporter: SampleExporter,
        sentence: str,
        raw_prediction: str,
    ) -> str:
        token = core.action_token()
        result = core.save_sample(token, sentence, raw_prediction, exporter)
        return str(result.get("notice") or "Sample saved")

    def clear(self) -> None:
        core = self.core
        if core is None:
            return
        self._run_action("clear", lambda: self._do_clear(core))

    def _do_clear(self, core: DengCore) -> str:
        token = core.action_token()
        core.clear(token)
        return "Ready"

    def set_hotwords(self, enabled: bool) -> None:
        core = self.core
        if core is None:
            return
        self._run_action("hotwords", lambda: self._do_hotwords(core, enabled))

    @staticmethod
    def _do_hotwords(core: DengCore, enabled: bool) -> str:
        token = core.action_token()
        core.set_hotwords(bool(enabled), token)
        return "English dev hotwords enabled" if enabled else "Pure Sorani mode"

    def list_available_models(self) -> tuple[list[ModelEntry], Path | None]:
        active_path = self._active_model.path if self._active_model is not None else None
        return list_models(user_models_dir(), self._asr_root), active_path

    def models_paths(self) -> tuple[Path, Path | None]:
        """Managed models dir and workspace ASR root used for catalog checks."""
        return user_models_dir(), self._asr_root

    def download_preset(self, preset: ModelPreset, progress=None, should_cancel=None) -> ModelEntry:
        """Download and install a catalog preset. Safe to call on a worker thread."""
        models_dir = user_models_dir()
        if preset.format == "ct2":
            checkpoint = download_model(
                models_dir, url=preset.url, progress=progress, should_cancel=should_cancel
            )
            return ModelEntry(
                name=checkpoint.name,
                format="ct2",
                path=checkpoint.path,
                size_bytes=0,
                managed=False,
            )
        dest = preset_dest_path(preset, models_dir)
        download_tzf_model(preset.url, dest, progress=progress, should_cancel=should_cancel)
        return ModelEntry(
            name=dest.stem,
            format="tinyasr",
            path=dest,
            size_bytes=dest.stat().st_size,
            managed=False,
        )

    def import_ct2_folder(self, src: Path) -> ModelEntry:
        return import_ct2_dir(src, user_models_dir())

    def import_ct2_archive(self, src: Path) -> ModelEntry:
        return import_ct2_zip(src, user_models_dir())

    def import_gguf(self, src: Path) -> ModelEntry:
        return import_gguf_file(src, user_models_dir())

    def delete_model(self, entry: ModelEntry) -> None:
        active_path = self._active_model.path if self._active_model is not None else None
        delete_managed_model(entry, user_models_dir(), active_path=active_path)

    def switch_model(self, entry: ModelEntry) -> None:
        core = self.core
        if core is None:
            raise RuntimeError("Deng is not ready yet.")
        self._active_model = entry
        save_active_model(user_data_dir(), entry)
        core.model_name = entry.name
        core.start(lambda: _load_model_entry(entry))
        self.poll()

    def copy_text(self, text: str) -> None:
        if not text.strip():
            return
        clipboard = QGuiApplication.clipboard()
        if clipboard is None:
            self.error_occurred.emit("Clipboard unavailable. Select the text and copy it manually.")
            return
        clipboard.setText(text)
        self.error_occurred.emit("")
        self.feedback_changed.emit("Corrected text copied")

    def sample_dir_paths(self) -> tuple[Path, Path]:
        default_dir = sample_data_dir(self._asr_root or user_data_dir())
        if self.exporter is not None:
            return self.exporter.data_dir, default_dir
        settings = load_settings(user_data_dir())
        current_dir = Path(settings.sample_dir) if settings.sample_dir else default_dir
        return current_dir, default_dir

    def set_sample_dir(self, path: Path) -> Path:
        validated = validate_sample_dir(path)
        exporter = SampleExporter(validated)
        save_settings(user_data_dir(), AppSettings(sample_dir=str(validated), share_samples_opt_in=False))
        self.exporter = exporter
        self.feedback_changed.emit(f"Sample folder updated: {validated}")
        return validated

    def reset_sample_dir(self) -> Path:
        default_dir = validate_sample_dir(sample_data_dir(self._asr_root or user_data_dir()))
        exporter = SampleExporter(default_dir)
        save_settings(user_data_dir(), AppSettings(sample_dir=None, share_samples_opt_in=False))
        self.exporter = exporter
        self.feedback_changed.emit(f"Sample folder reset: {default_dir}")
        return default_dir

    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        self._poll_timer.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self.core is not None:
            try:
                self.core.close()
            except Exception:
                pass
