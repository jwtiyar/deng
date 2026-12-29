"""Thread-safe recording, transcription, and explicit sample-export state."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model_store import ModelStoreError
from .text import clean_transcript

SAMPLE_RATE = 16_000
MIN_SAMPLES = 4_800
MAX_SAMPLES = SAMPLE_RATE * 30
DEFAULT_HOTWORDS = "prompt API commit model chat code file script"
_ACTION_CHANGED = "The action changed before confirmation completed. Try again."
_MICROPHONE_ERROR = "Microphone error. Check your input and try again."
_TRANSCRIPTION_ERROR = "Transcription failed. Check the model and try again."


@dataclass(frozen=True)
class CoreActionToken:
    generation: int
    state: str
    take_id: int


class CoreError(Exception):
    """A safe, actionable error that may be returned by the local API."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def transcribe_audio(model: Any, audio: np.ndarray, hotwords: str | None = None):
    kwargs = {
        "language": "fa",  # Whisper has no Sorani token; fa is the closest tokenizer.
        "beam_size": 5,
        "vad_filter": True,
        "condition_on_previous_text": False,
    }
    if hotwords:
        kwargs["hotwords"] = hotwords
    segments, info = model.transcribe(audio, **kwargs)
    text = " ".join(segment.text for segment in segments)
    return clean_transcript(text), info


class DengCore:
    def __init__(
        self,
        *,
        model: Any,
        model_name: str,
        recorder: Any,
        player: Callable[[np.ndarray, int], Any],
        copier: Callable[[str], Any],
        clock: Callable[[], float] = time.monotonic,
    ):
        self.model = model
        self.model_name = model_name
        self.recorder = recorder
        self.player = player
        self.copier = copier
        self.clock = clock
        self._state = "idle" if model is not None else "loading"
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._action_lock = threading.RLock()
        self._device_lock = threading.Lock()
        self._private_generation = 0
        self._transcription_generation: int | None = None
        self._recorder_cancel_generation: int | None = None
        self._started_at = 0.0
        self._level = 0.0
        self._hotwords = False
        self._raw_prediction = ""
        self._raw_digest = ""
        self._saved = False
        self._saved_path: str | None = None
        self._saved_sentence: str = ""
        self._last_save_result: Any = None
        self._sample_count: int | None = None
        self._take_id = 0
        self._duration_s: float | None = None
        self._cpu_seconds: float | None = None
        self._copied = False
        self._notice = "Ready" if model is not None else "Loading model…"
        self._error = ""
        self._last_audio: np.ndarray | None = None

    def _status_locked(self) -> dict[str, Any]:
        elapsed = max(0.0, self.clock() - self._started_at) if self._state == "recording" else 0.0
        return {
            "state": self._state,
            "model": self.model_name,
            "elapsed_s": round(elapsed, 1),
            "level": round(self._level, 3),
            "hotwords": self._hotwords,
            "raw_prediction": self._raw_prediction,
            "saved": self._saved,
            "saved_path": self._saved_path,
            "saved_sentence": self._saved_sentence,
            "sample_count": self._sample_count,
            "take_id": self._take_id,
            "duration_s": self._duration_s,
            "cpu_seconds": self._cpu_seconds,
            "copied": self._copied,
            "notice": self._notice,
            "error": self._error,
        }

    def _clear_private_locked(self) -> None:
        self._level = 0.0
        self._raw_prediction = ""
        self._raw_digest = ""
        self._saved = False
        self._saved_path = None
        self._saved_sentence = ""
        self._last_save_result = None
        self._sample_count = None
        self._duration_s = None
        self._cpu_seconds = None
        self._copied = False
        self._last_audio = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()

    def action_token(self) -> CoreActionToken:
        """Bind a native approval to one exact core state and private generation."""
        with self._action_lock, self._lock:
            return CoreActionToken(
                generation=self._private_generation,
                state=self._state,
                take_id=self._take_id,
            )

    def _require_action_token_locked(self, token: CoreActionToken | None) -> None:
        if token is None:
            return
        if (
            token.generation != self._private_generation
            or token.state != self._state
            or token.take_id != self._take_id
        ):
            raise CoreError(409, _ACTION_CHANGED)

    def _on_level(self, value: float) -> None:
        with self._lock:
            if self._state == "recording":
                self._level = min(1.0, max(0.0, float(value)))

    def start(self, loader: Callable[[], Any]) -> None:
        with self._action_lock, self._condition:
            self._private_generation += 1
            self._clear_private_locked()
            self._state = "loading"
            self._error = ""
            self._notice = "Loading model…"
            self._condition.notify_all()

        def load() -> None:
            try:
                model = loader()
            except ModelStoreError as exc:
                with self._condition:
                    self.model = None
                    self._state = "error"
                    self._notice = "Model unavailable"
                    self._error = exc.message
                    self._condition.notify_all()
                return
            except Exception:
                with self._condition:
                    self.model = None
                    self._state = "error"
                    self._notice = "Model unavailable"
                    self._error = "Model could not be loaded. Check the checkpoint and restart Deng."
                    self._condition.notify_all()
                return
            with self._condition:
                self.model = model
                self._state = "idle"
                self._notice = "Ready"
                self._error = ""
                self._condition.notify_all()

        threading.Thread(target=load, name="deng-model-load", daemon=True).start()

    def toggle_record(
        self,
        token: CoreActionToken | None = None,
    ) -> dict[str, Any]:
        with self._action_lock:
            # Validate and choose the branch atomically, then release the state
            # lock before any microphone call. Purges remain possible and are
            # detected by the generation checks after device calls.
            with self._condition:
                self._require_action_token_locked(token)
                if self._state == "transcribing":
                    raise CoreError(409, "Transcription is already running.")
                if self._state == "loading" or self.model is None:
                    raise CoreError(409, "The model is not ready yet.")
                stopping = self._state == "recording"
                if stopping:
                    self._state = "transcribing"
                    self._notice = "Transcribing…"
                    self._transcription_generation = None
                    generation = self._private_generation
                else:
                    self._private_generation += 1
                    generation = self._private_generation
                    self._state = "recording"
                    self._started_at = self.clock()
                    self._clear_private_locked()
                    self._transcription_generation = None
                    self._error = ""
                    self._notice = "Listening…"
            if stopping:
                return self._stop_recording(generation)
            return self._start_recording(generation)

    def _start_recording(self, generation: int) -> dict[str, Any]:
        with self._device_lock:
            try:
                with self._lock:
                    pending_cancel = self._recorder_cancel_generation
                    self._recorder_cancel_generation = None
                if pending_cancel is not None:
                    # A fresh start may win the device race with asynchronous
                    # cancellation. It must stop the old stream before starting.
                    self.recorder.stop()
                self.recorder.start(on_level=self._on_level)
            except Exception as exc:
                with self._condition:
                    current = (
                        generation == self._private_generation
                        and self._state == "recording"
                    )
                    if current:
                        self._state = "error"
                        self._notice = "Microphone unavailable"
                        self._error = _MICROPHONE_ERROR
                        self._condition.notify_all()
                try:
                    self.recorder.stop()
                except Exception:
                    pass
                if current:
                    raise CoreError(400, _MICROPHONE_ERROR) from exc
                raise CoreError(409, _ACTION_CHANGED) from exc

            with self._condition:
                if (
                    generation == self._private_generation
                    and self._state == "recording"
                ):
                    return self._status_locked()
            try:
                self.recorder.stop()
            except Exception:
                pass
            raise CoreError(409, _ACTION_CHANGED)

    def _stop_recording(self, generation: int) -> dict[str, Any]:
        with self._device_lock:
            try:
                audio = np.asarray(self.recorder.stop(), dtype=np.float32).reshape(-1)
            except Exception as exc:
                with self._condition:
                    current = (
                        generation == self._private_generation
                        and self._state == "transcribing"
                        and self._transcription_generation is None
                    )
                    if current:
                        self._state = "error"
                        self._notice = "Microphone unavailable"
                        self._error = _MICROPHONE_ERROR
                        self._last_audio = None
                        self._condition.notify_all()
                if current:
                    raise CoreError(400, _MICROPHONE_ERROR) from exc
                raise CoreError(409, _ACTION_CHANGED) from exc

            # Device calls are finished. Only short state transitions and thread
            # creation happen while holding the condition lock.
            with self._condition:
                if (
                    generation != self._private_generation
                    or self._state != "transcribing"
                    or self._transcription_generation is not None
                ):
                    raise CoreError(409, _ACTION_CHANGED)
                if len(audio) < MIN_SAMPLES:
                    self._state = "idle"
                    self._clear_private_locked()
                    self._notice = "Too short — record at least 0.3 seconds."
                    self._condition.notify_all()
                    return self._status_locked()
                if len(audio) > MAX_SAMPLES:
                    self._state = "idle"
                    self._clear_private_locked()
                    self._notice = "Recording exceeded 30 seconds. Try a shorter phrase."
                    self._condition.notify_all()
                    return self._status_locked()

                self._last_audio = audio.copy()
                hotwords = self._hotwords
                self._transcription_generation = generation
                response = self._status_locked()
                thread = threading.Thread(
                    target=self._transcribe,
                    args=(audio, hotwords, generation),
                    name="deng-transcription",
                    daemon=True,
                )
                try:
                    thread.start()
                except Exception as exc:
                    self._transcription_generation = None
                    self._last_audio = None
                    self._state = "error"
                    self._notice = "Transcription failed"
                    self._error = _TRANSCRIPTION_ERROR
                    self._condition.notify_all()
                    raise CoreError(500, "Transcription could not be started. Try again.") from exc
                return response

    def _discard_transcription_locked(self, generation: int) -> None:
        if (
            self._state == "transcribing"
            and self._transcription_generation == generation
        ):
            self._state = "idle" if self.model is not None else "error"
            self._level = 0.0
            self._notice = "Transcription discarded."
            self._error = ""

    def _transcribe(self, audio: np.ndarray, hotwords_enabled: bool, generation: int) -> None:
        cpu_started = time.process_time()
        try:
            try:
                text, _ = transcribe_audio(
                    self.model,
                    audio,
                    DEFAULT_HOTWORDS if hotwords_enabled else None,
                )
            except Exception:
                with self._condition:
                    if (
                        generation == self._private_generation
                        and self._state == "transcribing"
                    ):
                        self._state = "error"
                        self._level = 0.0
                        self._last_audio = None
                        self._notice = "Transcription failed"
                        self._error = _TRANSCRIPTION_ERROR
                    else:
                        self._discard_transcription_locked(generation)
                    self._condition.notify_all()
                return

            with self._condition:
                if (
                    generation != self._private_generation
                    or self._state != "transcribing"
                ):
                    self._discard_transcription_locked(generation)
                    self._condition.notify_all()
                    return
                self._cpu_seconds = round(time.process_time() - cpu_started, 3)
                self._level = 0.0
                if not text:
                    self._state = "idle"
                    self._notice = "No speech detected. Try again."
                    self._raw_prediction = ""
                    self._raw_digest = ""
                    self._last_audio = None
                    self._condition.notify_all()
                    return

            # Clipboard and model work never hold the state or device lock.
            try:
                copy_result = self.copier(text)
                copied = copy_result is not False
            except Exception:
                copied = False

            with self._condition:
                if (
                    generation != self._private_generation
                    or self._state != "transcribing"
                ):
                    self._discard_transcription_locked(generation)
                    self._condition.notify_all()
                    return
                self._take_id += 1
                self._raw_prediction = text
                self._raw_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                self._duration_s = round(len(audio) / SAMPLE_RATE, 3)
                self._copied = copied
                self._state = "review"
                self._notice = (
                    "Copied to clipboard" if copied else "Transcript ready to review"
                )
                self._error = ""
                self._condition.notify_all()
        finally:
            with self._condition:
                if self._transcription_generation == generation:
                    self._transcription_generation = None
                    self._condition.notify_all()

    def wait_for_transcription(
        self,
        timeout_s: float,
        token: CoreActionToken | None = None,
    ) -> dict[str, Any]:
        with self._condition:
            generation = token.generation if token is not None else self._private_generation
            if generation != self._private_generation:
                raise CoreError(409, _ACTION_CHANGED)
            if self._state == "transcribing":
                completed = self._condition.wait_for(
                    lambda: (
                        self._state != "transcribing"
                        or generation != self._private_generation
                    ),
                    timeout=timeout_s,
                )
                if not completed:
                    raise CoreError(
                        504,
                        "Transcription is taking longer than expected. Try a shorter clip.",
                    )
            if generation != self._private_generation:
                raise CoreError(409, _ACTION_CHANGED)
            return self._status_locked()

    def consume_transcript(
        self,
        token: CoreActionToken | None = None,
    ) -> dict[str, Any]:
        """Return the approved take's review snapshot once, then erase its text."""
        with self._action_lock, self._lock:
            if token is not None and (
                token.generation != self._private_generation
                or self._state != "review"
                or self._take_id != token.take_id + 1
            ):
                raise CoreError(409, _ACTION_CHANGED)
            result = self._status_locked()
            self._raw_prediction = ""
            return result

    def save_sample(
        self,
        token: CoreActionToken | None,
        sentence: str,
        raw_prediction: str,
        exporter: Any,
    ) -> dict[str, Any]:
        """Export one authorized take, or update its saved sentence on re-save."""
        normalized = " ".join(sentence.split())
        with self._action_lock:
            with self._condition:
                if token is None:
                    raise CoreError(403, "Native confirmation is required before saving.")
                self._require_action_token_locked(token)
                if self._state != "review":
                    raise CoreError(409, "Record a clip before saving.")
                if not self._saved and self._last_audio is None:
                    raise CoreError(409, "Record a clip before saving.")
                if self._saved and self._last_save_result is None:
                    raise CoreError(409, "This take is already saved.")
                if not normalized or len(normalized) > 8_000:
                    raise CoreError(422, "Corrected transcript is required.")
                digest = hashlib.sha256(raw_prediction.encode("utf-8")).hexdigest()
                if not self._raw_digest or not hmac.compare_digest(digest, self._raw_digest):
                    raise CoreError(422, "Raw prediction does not match this take.")
                generation = self._private_generation
                take_id = self._take_id
                previously_saved = self._saved
                previous_result = self._last_save_result
                audio = None if previously_saved else self._last_audio.copy()

            # The action lock prevents a new take during export. Purge remains
            # immediate and invalidates the generation without holding this lock.
            if previously_saved:
                # Coordinate the commit with generation validation: the
                # condition lock holds off a purge for the short metadata
                # rewrite, and a stale generation is rejected before anything
                # is written, so a correction can never land after a purge.
                with self._condition:
                    current = (
                        generation == self._private_generation
                        and take_id == self._take_id
                        and self._state == "review"
                    )
                    if not current:
                        raise CoreError(409, _ACTION_CHANGED)
                    result = exporter.override(previous_result, normalized)
                    self._saved = True
                    self._saved_path = result.relative_path
                    self._sample_count = result.total
                    self._saved_sentence = normalized
                    self._last_save_result = result
                    self._notice = f"Updated {result.filename} · {result.total} total"
                    self._error = ""
                    self._condition.notify_all()
                    return self._status_locked()

            result = exporter.save(audio, normalized, raw_prediction)
            notice = f"Saved {result.filename} · {result.total} total"

            with self._condition:
                current = (
                    generation == self._private_generation
                    and take_id == self._take_id
                    and self._state == "review"
                )
                if current:
                    self._saved = True
                    self._saved_path = result.relative_path
                    self._sample_count = result.total
                    self._saved_sentence = normalized
                    self._last_save_result = result
                    self._last_audio = None
                    self._notice = notice
                    self._error = ""
                    self._condition.notify_all()
                    status = self._status_locked()
            if not current:
                try:
                    exporter.rollback(result)
                except Exception as exc:
                    raise CoreError(
                        409,
                        "Save was cancelled, but cleanup failed. Check the dataset folder.",
                    ) from exc
                raise CoreError(409, _ACTION_CHANGED)
            return status

    def replay(self, token: CoreActionToken | None = None) -> dict[str, Any]:
        with self._action_lock:
            with self._condition:
                self._require_action_token_locked(token)
                if self._state != "review" or self._last_audio is None:
                    raise CoreError(409, "Record a clip before replaying.")
                generation = self._private_generation
                audio = self._last_audio
                self._notice = "Playing last clip…"

            with self._device_lock:
                try:
                    self.player(audio, SAMPLE_RATE)
                except Exception as exc:
                    with self._condition:
                        current = (
                            generation == self._private_generation
                            and self._state == "review"
                        )
                    if current:
                        raise CoreError(
                            400,
                            "Playback error. Check your audio output and try again.",
                        ) from exc
                    raise CoreError(409, _ACTION_CHANGED) from exc

            with self._condition:
                if generation != self._private_generation or self._state != "review":
                    raise CoreError(409, _ACTION_CHANGED)
                return self._status_locked()

    def clear(self, token: CoreActionToken | None = None) -> dict[str, Any]:
        with self._action_lock, self._condition:
            self._require_action_token_locked(token)
            if self._state in {"recording", "transcribing", "loading"}:
                raise CoreError(409, "Wait for the current action to finish before clearing.")
            self._private_generation += 1
            self._state = "idle" if self.model is not None else "error"
            self._clear_private_locked()
            self._notice = "Ready" if self.model is not None else "Model unavailable"
            self._error = "" if self.model is not None else self._error
            self._condition.notify_all()
            return self._status_locked()

    def _cancel_recorder(self, generation: int) -> None:
        with self._device_lock:
            with self._lock:
                if self._recorder_cancel_generation != generation:
                    return
                self._recorder_cancel_generation = None
            # A fresh start clears this marker before starting its own stream,
            # so a matching cancellation always refers to the old stream.
            try:
                self.recorder.stop()
            except Exception:
                pass

    def purge_private(self) -> dict[str, Any]:
        """Erase private state immediately; cancel devices outside the state lock."""
        with self._condition:
            recording = self._state == "recording"
            stopping = (
                self._state == "transcribing"
                and self._transcription_generation is None
            )
            transcribing = self._state == "transcribing" and not stopping
            self._private_generation += 1
            cancel_generation = self._private_generation
            if recording or stopping:
                self._recorder_cancel_generation = cancel_generation
            self._clear_private_locked()
            if recording or stopping or self._state in {"idle", "review", "error"}:
                self._state = "idle" if self.model is not None else "error"
                self._notice = "Ready" if self.model is not None else "Model unavailable"
                self._error = "" if self.model is not None else self._error
            elif transcribing:
                self._notice = "Discarding private transcription…"
                self._error = ""
            self._condition.notify_all()

        if recording or stopping:
            threading.Thread(
                target=self._cancel_recorder,
                args=(cancel_generation,),
                name="deng-recorder-cancel",
                daemon=True,
            ).start()
        return self.status()

    def set_hotwords(
        self,
        enabled: bool,
        token: CoreActionToken | None = None,
    ) -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise CoreError(422, "Hotwords enabled must be a boolean.")
        with self._action_lock, self._lock:
            self._require_action_token_locked(token)
            if self._state in {"recording", "transcribing", "loading"}:
                raise CoreError(409, "Hotwords cannot change during the current action.")
            self._hotwords = enabled
            return self._status_locked()

    def close(self) -> None:
        with self._action_lock:
            with self._condition:
                self._private_generation += 1
                self._state = "idle" if self.model is not None else "error"
                self._clear_private_locked()
                self._recorder_cancel_generation = None
                self._condition.notify_all()
            # Stop unconditionally: error paths may also have a partially active
            # stream. Device cancellation never holds the state lock.
            with self._device_lock:
                try:
                    self.recorder.stop()
                except Exception:
                    pass
