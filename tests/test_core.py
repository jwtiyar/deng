import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from server.core import CoreError, DengCore, transcribe_audio


class FakeModel:
    def __init__(self, texts=None, gate=None):
        self.texts = texts if texts is not None else [" ئەی پی ئای و کۆمیت بکە "]
        self.gate = gate
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        if self.gate is not None:
            self.gate.wait(timeout=2)
        return [SimpleNamespace(text=text) for text in self.texts], None


class FakeRecorder:
    def __init__(self, audio, error=None, level=None):
        self.audio = audio
        self.error = error
        self.level = level
        self.started = False

    def start(self, on_level=None):
        if self.error:
            raise self.error
        self.started = True
        if on_level is not None and self.level is not None:
            on_level(self.level)

    def stop(self):
        self.started = False
        return self.audio


def wait_for(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class CoreTests(unittest.TestCase):
    def make_core(self, model=None, audio=None, recorder=None, clock=None):
        self.played = []
        self.copied = []
        now = clock or (lambda: 100.0)
        core = DengCore(
            model=model if model is not None else FakeModel(),
            model_name="ct2-ckb-test",
            recorder=recorder or FakeRecorder(np.zeros(16000 * 4, dtype=np.float32) if audio is None else audio),
            player=lambda audio, rate: self.played.append((audio, rate)),
            copier=lambda text: self.copied.append(text),
            clock=now,
        )
        return core

    def test_transcribe_uses_inference_settings_and_cleanup(self):
        model = FakeModel()
        audio = np.zeros(16000, dtype=np.float32)

        text, _ = transcribe_audio(model, audio, hotwords="API commit")

        self.assertEqual(text, "API و commit بکە")
        _, kwargs = model.calls[0]
        self.assertEqual(kwargs["language"], "fa")
        self.assertEqual(kwargs["beam_size"], 5)
        self.assertTrue(kwargs["vad_filter"])
        self.assertFalse(kwargs["condition_on_previous_text"])
        self.assertEqual(kwargs["hotwords"], "API commit")

    def test_record_review_replay_and_clear(self):
        times = iter([100.0, 104.8])
        core = self.make_core(clock=lambda: next(times, 104.8))

        self.assertEqual(core.toggle_record()["state"], "recording")
        self.assertEqual(core.toggle_record()["state"], "transcribing")
        self.assertTrue(wait_for(lambda: core.status()["state"] == "review"))

        status = core.status()
        self.assertEqual(status["raw_prediction"], "API و commit بکە")
        self.assertEqual(status["duration_s"], 4.0)
        self.assertEqual(status["take_id"], 1)
        self.assertTrue(status["copied"])
        self.assertEqual(self.copied, ["API و commit بکە"])

        core.replay()
        self.assertEqual(len(self.played), 1)
        self.assertEqual(self.played[0][1], 16000)

        self.assertEqual(core.clear()["state"], "idle")
        self.assertEqual(core.status()["raw_prediction"], "")

    def test_level_is_exposed_without_audio_leaving_core(self):
        core = self.make_core(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), level=0.5))
        core.toggle_record()
        status = core.status()
        self.assertEqual(status["level"], 0.5)
        self.assertNotIn("audio", status)

    def test_too_short_clip_never_reaches_model(self):
        model = FakeModel()
        core = self.make_core(model=model, audio=np.zeros(100, dtype=np.float32))
        core.toggle_record()
        status = core.toggle_record()
        self.assertEqual(status["state"], "idle")
        self.assertIn("Too short", status["notice"])
        self.assertEqual(model.calls, [])

    def test_no_speech_returns_to_idle(self):
        core = self.make_core(model=FakeModel(texts=[]))
        core.toggle_record()
        core.toggle_record()
        self.assertTrue(wait_for(lambda: core.status()["state"] == "idle"))
        self.assertIn("No speech", core.status()["notice"])

    def test_busy_state_rejects_competing_actions(self):
        gate = threading.Event()
        core = self.make_core(model=FakeModel(gate=gate))
        core.toggle_record()
        core.toggle_record()
        self.assertTrue(wait_for(lambda: core.status()["state"] == "transcribing"))

        for action in (core.toggle_record, core.clear, lambda: core.set_hotwords(True)):
            with self.assertRaises(CoreError):
                action()

        gate.set()
        self.assertTrue(wait_for(lambda: core.status()["state"] == "review"))

    def test_microphone_error_is_actionable_without_internal_details(self):
        core = self.make_core(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), error=RuntimeError("secret device detail")))
        with self.assertRaises(CoreError) as caught:
            core.toggle_record()
        self.assertNotIn("secret device detail", str(caught.exception))
        self.assertIn("Microphone", str(caught.exception))
        self.assertEqual(core.status()["state"], "error")

    def test_model_loading_success_and_failure(self):
        core = self.make_core()
        core.model = None
        core._state = "loading"
        core.start(lambda: FakeModel())
        self.assertTrue(wait_for(lambda: core.status()["state"] == "idle"))

        failed = self.make_core()
        failed.model = None
        failed._state = "loading"
        def fail_load():
            raise RuntimeError("secret load detail")
        failed.start(fail_load)
        self.assertTrue(wait_for(lambda: failed.status()["state"] == "error"))
        self.assertNotIn("secret load detail", failed.status()["error"])
        with self.assertRaises(CoreError):
            failed.toggle_record()

    def test_wait_for_transcription_and_consume_transcript_once(self):
        core = self.make_core()
        core.toggle_record()
        self.assertEqual(core.toggle_record()["state"], "transcribing")

        result = core.wait_for_transcription(timeout_s=2)
        self.assertEqual(result["state"], "review")
        consumed = core.consume_transcript()
        self.assertEqual(consumed["raw_prediction"], "API و commit بکە")
        self.assertEqual(core.status()["raw_prediction"], "")
        self.assertEqual(core.consume_transcript()["raw_prediction"], "")

    def test_purge_during_transcription_invalidates_late_result(self):
        gate = threading.Event()
        core = self.make_core(model=FakeModel(gate=gate))
        core.toggle_record()
        core.toggle_record()
        self.assertTrue(wait_for(lambda: core.status()["state"] == "transcribing"))

        core.purge_private()
        self.assertEqual(core.status()["raw_prediction"], "")
        gate.set()

        self.assertTrue(wait_for(lambda: core.status()["state"] == "idle"))
        self.assertEqual(core.status()["raw_prediction"], "")
        with self.assertRaises(CoreError):
            core.replay()

    def test_transcript_token_rejects_purge_before_consume(self):
        core = self.make_core()
        core.toggle_record()
        token = core.action_token()
        core.toggle_record(token)
        self.assertEqual(core.wait_for_transcription(2, token)["state"], "review")

        core.purge_private()
        with self.assertRaises(CoreError) as caught:
            core.consume_transcript(token)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(core.status()["raw_prediction"], "")

    def test_wait_token_rejects_purge_without_waiting_for_model(self):
        gate = threading.Event()
        core = self.make_core(model=FakeModel(gate=gate))
        core.toggle_record()
        token = core.action_token()
        core.toggle_record(token)
        self.assertTrue(wait_for(lambda: core.status()["state"] == "transcribing"))

        core.purge_private()
        with self.assertRaises(CoreError) as caught:
            core.wait_for_transcription(2, token)
        self.assertEqual(caught.exception.status_code, 409)
        gate.set()
        self.assertTrue(wait_for(lambda: core.status()["state"] == "idle"))

    def test_stale_token_rejects_replay_hotwords_and_clear(self):
        core = self.make_core()
        core.toggle_record()
        core.toggle_record()
        self.assertTrue(wait_for(lambda: core.status()["state"] == "review"))
        core.consume_transcript()
        token = core.action_token()
        core.clear()

        for action in (
            lambda: core.replay(token),
            lambda: core.set_hotwords(True, token),
            lambda: core.clear(token),
        ):
            with self.subTest(action=action):
                with self.assertRaises(CoreError) as caught:
                    action()
                self.assertEqual(caught.exception.status_code, 409)

    def test_new_recording_immediately_forgets_previous_audio(self):
        core = self.make_core()
        core.toggle_record()
        core.toggle_record()
        self.assertTrue(wait_for(lambda: core.status()["state"] == "review"))
        core.consume_transcript()

        core.toggle_record()
        with self.assertRaises(CoreError):
            core.replay()
        core.close()


if __name__ == "__main__":
    unittest.main()
