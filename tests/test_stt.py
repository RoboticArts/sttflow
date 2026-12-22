from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
import unittest
from unittest.mock import Mock, patch

import numpy as np

import sttflow as stt
from sttflow.config import DEFAULT_CONFIG, ListeningConfig, load_config
from sttflow.stt_controller import STTController


def pcm(value, samples=512):
    return np.full(samples, value, dtype="<i2").tobytes()


class FakeAudioCapture:
    def __init__(self):
        self.frames = Queue()
        self.open = False
        self.closed = 0

    @contextmanager
    def capture(self, cancelled):
        self.open = True

        def read(samples, deadline):
            while not cancelled() and (deadline is None or monotonic() < deadline):
                try:
                    frame = self.frames.get(timeout=0.005)
                except Empty:
                    continue
                assert len(frame) == samples * 2
                return frame
            return b""

        try:
            yield read
        finally:
            self.open = False
            self.closed += 1


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = STTController()
        self.audio_capture = FakeAudioCapture()
        self.transcriber = Mock()
        self.transcriber.transcribe.side_effect = self.transcribe
        self.wakeword = Mock(frame_samples=1280)
        self.wakeword.detects.side_effect = lambda frame: frame[:2] == b"\x02\x00"
        self.vad = Mock(frame_samples=512)
        self.vad.detects.side_effect = lambda frame: frame[:2] == b"\x01\x00"
        config = load_config()
        self.config = replace(
            config,
            vad=replace(config.vad, pre_recording_duration=0.016, silence_duration=0.06),
            listening=ListeningConfig(speech_timeout=0.1, max_speech_duration=1.0),
        )
        self.loader = self.replace("load_config", side_effect=lambda path: self.config)
        self.create = self.replace("create_transcriber", return_value=self.transcriber)
        self.replace("AudioCapture", return_value=self.audio_capture)
        self.vad_factory = self.replace("SpeechDetector", return_value=self.vad)
        self.wakeword_factory = self.replace("WakeWordDetector", return_value=self.wakeword)
        self.addCleanup(self.controller.close)

    def replace(self, name, **kwargs):
        patcher = patch("sttflow.stt_controller." + name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def transcribe(self, audio):
        self.assertFalse(self.audio_capture.open)
        return "hello"

    def send(self, *frames):
        for frame in frames:
            self.audio_capture.frames.put(frame)

    def without_wakeword(self):
        self.config = replace(self.config, wakeword=replace(self.config.wakeword, enabled=False))

    def assert_result(self, operation, text):
        self.assertIsNone(operation.wait_for_completion(2))
        self.assertEqual(operation.result(), text)

    def test_public_lifecycle_and_retry(self):
        with patch.object(stt, "_controller", self.controller):
            stt.close()
            with self.assertRaisesRegex(RuntimeError, "initialize"):
                stt.listen()
            stt.initialize()
            self.loader.assert_called_with(DEFAULT_CONFIG)
            stt.initialize()
            self.create.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "another configuration"):
                stt.initialize(Path("different.yaml"))
            operation = stt.listen()
            self.assertIsInstance(operation, stt.Operator)
            stt.close()
            self.assertTrue(operation.is_cancellation_requested())
            self.assert_result(operation, "")
            stt.close()
            self.transcriber.close.assert_called_once()
            stt.initialize()
            self.assertEqual(self.create.call_count, 2)

    def test_initialization_failure_closes_transcriber_and_can_retry(self):
        self.vad_factory.side_effect = [RuntimeError("invalid VAD model"), self.vad]
        with self.assertRaisesRegex(RuntimeError, "invalid VAD"):
            self.controller.initialize()
        self.transcriber.close.assert_called_once()
        self.wakeword_factory.assert_not_called()
        self.controller.initialize()

    def test_wakeword_then_speech_excludes_wake_audio(self):
        self.controller.initialize()
        self.send(pcm(99, 1280), pcm(2, 1280), pcm(4), pcm(1), pcm(7), pcm(8))
        feedback = Mock()
        operation = self.controller.listen(on_feedback=feedback)
        self.assert_result(operation, "hello")
        self.transcriber.transcribe.assert_called_once_with(pcm(4, 256) + pcm(1))
        self.assertEqual(self.wakeword.detects.call_count, 2)
        self.assertEqual([call.args[0]["stage"] for call in feedback.call_args_list], [
            "waiting_for_wakeword", "waiting_for_speech", "recording", "transcribing",
        ])
        self.assertEqual(self.audio_capture.closed, 1)

    def test_direct_voice_resets_vad_each_time(self):
        self.without_wakeword()
        self.controller.initialize()
        for _ in range(2):
            self.send(pcm(1), pcm(0), pcm(1), pcm(0), pcm(0))
            self.assert_result(self.controller.listen(), "hello")
        self.wakeword_factory.assert_not_called()
        self.vad.reset.assert_called()
        self.assertEqual(self.vad.reset.call_count, 2)
        self.assertEqual(self.audio_capture.closed, 2)
        self.assertEqual(self.transcriber.transcribe.call_args.args[0], pcm(1) + pcm(0) + pcm(1))

    def test_timeout_and_duration_limit(self):
        self.without_wakeword()
        self.config = replace(self.config, listening=ListeningConfig(0.03, 0.05))
        self.controller.initialize()
        self.assert_result(self.controller.listen(), "")
        self.transcriber.transcribe.assert_not_called()
        self.send(pcm(1), pcm(1))
        self.assert_result(self.controller.listen(), "hello")
        self.transcriber.transcribe.assert_called_once_with(pcm(1, 800))

    def test_speech_timeout_starts_after_wakeword(self):
        self.config = replace(self.config, listening=ListeningConfig(0.02, 1))
        self.controller.initialize()
        operation = self.controller.listen()
        with self.assertRaises(TimeoutError):
            operation.wait_for_completion(0.05)
        self.send(pcm(2, 1280))
        self.assert_result(operation, "")
        self.transcriber.transcribe.assert_not_called()

    def test_cancellation_during_capture_stages(self):
        self.controller.initialize()
        for stage, frames in (
            ("waiting_for_wakeword", ()),
            ("waiting_for_speech", (pcm(2, 1280),)),
            ("recording", (pcm(2, 1280), pcm(1))),
            ("transcribing", (pcm(2, 1280), pcm(1), pcm(0), pcm(0))),
        ):
            with self.subTest(stage=stage):
                reached = Event()
                release = Event()

                def feedback(payload):
                    if payload["stage"] == stage:
                        reached.set()
                        release.wait(2)

                self.send(*frames)
                operation = self.controller.listen(on_feedback=feedback)
                try:
                    self.assertTrue(reached.wait(2))
                    with self.assertRaisesRegex(RuntimeError, "already active"):
                        self.controller.listen()
                    operation.cancel()
                    self.assertIsNone(operation.result())
                    with self.assertRaises(TimeoutError):
                        operation.wait_for_completion(0)
                finally:
                    release.set()
                self.assert_result(operation, "")
        self.transcriber.transcribe.assert_not_called()
        self.assertEqual(self.audio_capture.closed, 4)

    def test_cancel_during_inference_and_concurrent_close(self):
        self.without_wakeword()
        self.controller.initialize()
        entered = Event()
        release = Event()

        def transcribe(audio):
            entered.set()
            release.wait(2)
            return "discard this text"

        self.transcriber.transcribe.side_effect = transcribe
        self.send(pcm(1), pcm(0), pcm(0))
        operation = self.controller.listen()
        self.assertTrue(entered.wait(2))
        cancelled = Event()
        original_cancel = operation.cancel

        def cancel():
            original_cancel()
            cancelled.set()

        threads = [Thread(target=self.controller.close) for _ in range(2)]
        with patch.object(operation, "cancel", side_effect=cancel):
            for thread in threads:
                thread.start()
            try:
                self.assertTrue(cancelled.wait(2))
                self.assertIsNone(operation.result())
                self.transcriber.close.assert_not_called()
                with self.assertRaises(RuntimeError):
                    self.controller.initialize()
            finally:
                release.set()
                for thread in threads:
                    thread.join(2)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assert_result(operation, "")
        self.transcriber.close.assert_called_once()

    def test_callbacks_and_recovery_after_transcription_error(self):
        self.without_wakeword()
        self.controller.initialize()
        self.transcriber.transcribe.side_effect = [RuntimeError("offline"), "retry succeeded"]
        notified = Event()
        callback = Mock(side_effect=lambda text: notified.set())
        with self.assertLogs("sttflow.stt_controller", level="ERROR") as logs:
            operation = self.controller.listen()
            operation.on_result(callback)
            self.send(pcm(1), pcm(0), pcm(0))
            self.assert_result(operation, "")
        self.assertIn("offline", "\n".join(logs.output))
        self.assertTrue(notified.wait(2))
        callback.assert_called_once_with("")
        late = Mock()
        operation.on_result(late)
        late.assert_called_once_with("")
        self.send(pcm(1), pcm(0), pcm(0))
        self.assert_result(self.controller.listen(), "retry succeeded")

    def test_result_callback_can_start_another_operation(self):
        self.without_wakeword()
        self.controller.initialize()
        result = Queue()
        operation = self.controller.listen()

        def start_again(text):
            result.put(self.controller.listen())

        operation.on_result(start_again)
        self.send(pcm(1), pcm(0), pcm(0), pcm(1), pcm(0), pcm(0))
        self.assert_result(operation, "hello")
        self.assert_result(result.get(timeout=2), "hello")


if __name__ == "__main__":
    unittest.main()
