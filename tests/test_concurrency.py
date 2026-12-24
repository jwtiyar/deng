import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from server.core import CoreError, DengCore


class FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return [SimpleNamespace(text=" concurrency transcript ")], None


class ImmediateRecorder:
    def start(self, *, on_level):
        del on_level

    def stop(self):
        return np.zeros(16_000 * 4, dtype=np.float32)


class CallbackRecorder(ImmediateRecorder):
    def __init__(self):
        self.on_level = None
        self.callback_entered = threading.Event()
        self.callback_finished = threading.Event()
        self.stop_started = threading.Event()

    def start(self, *, on_level):
        self.on_level = on_level

    def run_callback(self):
        self.callback_entered.set()
        self.stop_started.wait(timeout=1)
        self.on_level(0.5)
        self.callback_finished.set()

    def stop(self):
        self.stop_started.set()
        self.callback_finished.wait(timeout=2)
        return np.zeros(16_000 * 4, dtype=np.float32)


class BlockingPlayer:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, audio, rate):
        del audio, rate
        self.entered.set()
        self.release.wait(timeout=2)


class GuardRecorder(ImmediateRecorder):
    def __init__(self):
        self.active = False
        self.start_calls = 0
        self.stop_calls = 0

    def start(self, *, on_level):
        del on_level
        if self.active:
            raise RuntimeError("Recorder is already active")
        self.active = True
        self.start_calls += 1

    def stop(self):
        self.stop_calls += 1
        self.active = False
        return np.zeros(16_000 * 4, dtype=np.float32)


class BlockingStopRecorder(ImmediateRecorder):
    def __init__(self):
        self.stop_entered = threading.Event()
        self.release = threading.Event()

    def stop(self):
        self.stop_entered.set()
        self.release.wait(timeout=2)
        return np.zeros(16_000 * 4, dtype=np.float32)


class ConcurrencyTests(unittest.TestCase):
    def make_core(self, recorder=None, player=None):
        self.model = FakeModel()
        self.copied = []
        core = DengCore(
            model=self.model,
            model_name="ct2-ckb-test",
            recorder=recorder or ImmediateRecorder(),
            player=player or (lambda audio, rate: None),
            copier=lambda text: self.copied.append(text),
        )
        self.addCleanup(core.close)
        return core

    def wait_for_review(self, core):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if core.status()["state"] == "review":
                return
            time.sleep(0.01)
        self.fail("transcription did not reach review")

    def test_tokenated_stop_does_not_deadlock_with_audio_callback(self):
        recorder = CallbackRecorder()
        core = self.make_core(recorder=recorder)
        core.toggle_record()
        token = core.action_token()
        errors = []

        callback = threading.Thread(target=recorder.run_callback, daemon=True)
        stop = threading.Thread(
            target=lambda: self.capture_error(errors, core.toggle_record, token),
            daemon=True,
        )
        callback.start()
        self.assertTrue(recorder.callback_entered.wait(timeout=1))
        stop.start()
        self.assertTrue(recorder.stop_started.wait(timeout=1))

        self.assertTrue(
            recorder.callback_finished.wait(timeout=0.3),
            "audio callback and recorder.stop deadlocked on the core state lock",
        )
        stop.join(timeout=2)
        callback.join(timeout=1)
        self.assertFalse(stop.is_alive())
        self.assertEqual(errors, [])

    def test_purge_is_immediate_during_blocking_replay(self):
        player = BlockingPlayer()
        core = self.make_core(player=player)
        core.toggle_record()
        core.toggle_record()
        self.wait_for_review(core)
        token = core.action_token()
        replay_errors = []
        replay = threading.Thread(
            target=lambda: self.capture_error(replay_errors, core.replay, token),
            daemon=True,
        )
        replay.start()
        self.assertTrue(player.entered.wait(timeout=1))
        purge = threading.Thread(target=core.purge_private, daemon=True)

        try:
            purge.start()
            purge.join(timeout=0.2)
            self.assertFalse(purge.is_alive(), "purge waited for audio playback")
            self.assertEqual(core.status()["raw_prediction"], "")
        finally:
            player.release.set()
            replay.join(timeout=2)
            purge.join(timeout=2)

        self.assertEqual(len(replay_errors), 1)
        self.assertEqual(replay_errors[0].status_code, 409)

    def test_purge_is_immediate_during_blocking_recorder_stop(self):
        recorder = BlockingStopRecorder()
        core = self.make_core(recorder=recorder)
        core.toggle_record()
        token = core.action_token()
        stop_errors = []
        stop = threading.Thread(
            target=lambda: self.capture_error(stop_errors, core.toggle_record, token),
            daemon=True,
        )
        stop.start()
        self.assertTrue(recorder.stop_entered.wait(timeout=1))
        purge = threading.Thread(target=core.purge_private, daemon=True)

        try:
            purge.start()
            purge.join(timeout=0.2)
            self.assertFalse(purge.is_alive(), "purge waited for recorder.stop")
            self.assertEqual(core.status()["state"], "idle")
        finally:
            recorder.release.set()
            stop.join(timeout=2)
            purge.join(timeout=2)

        self.assertEqual(len(stop_errors), 1)
        self.assertEqual(stop_errors[0].status_code, 409)
        self.assertEqual(self.model.calls, [])

    def test_purge_then_immediate_restart_cannot_orphan_old_recorder(self):
        recorder = GuardRecorder()
        core = self.make_core(recorder=recorder)
        core.toggle_record()
        self.assertTrue(recorder.active)

        original_cancel = core._cancel_recorder
        cancel_started = threading.Event()
        release_cancel = threading.Event()

        def delayed_cancel(generation):
            cancel_started.set()
            release_cancel.wait(timeout=2)
            original_cancel(generation)

        core._cancel_recorder = delayed_cancel
        core.purge_private()
        self.assertTrue(cancel_started.wait(timeout=1))

        try:
            started = core.toggle_record()
            self.assertEqual(started["state"], "recording")
            self.assertEqual(recorder.start_calls, 2)
            self.assertTrue(recorder.active)
        finally:
            release_cancel.set()

        time.sleep(0.05)
        self.assertTrue(recorder.active, "stale cancellation stopped the new stream")
        core.close()
        self.assertFalse(recorder.active)

    @staticmethod
    def capture_error(errors, function, *args):
        try:
            function(*args)
        except Exception as exc:
            errors.append(exc)


if __name__ == "__main__":
    unittest.main()
