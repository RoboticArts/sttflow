"""Coordinate STT resources and run one listening operation at a time."""

from collections import deque
from collections.abc import Callable
import logging
from math import ceil
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
from time import monotonic
from typing import Any

from .audio_capture import AudioCapture, ReadFrame
from .config import DEFAULT_CONFIG, SAMPLE_RATE, load_config
from .operator import Operator
from .speech_detector import SpeechDetector
from .transcriber import create_transcriber
from .wake_word_detector import WakeWordDetector


_LOG = logging.getLogger(__name__)
FeedbackCallback = Callable[[dict[str, Any]], None]


class STTController:
    def __init__(self) -> None:
        self._lock = Lock()
        self._config = None
        self._config_path = None
        self._transcriber = None
        self._audio_capture = None
        self._speech_detector = None
        self._wake_word_detector = None
        self._worker: Thread | None = None
        self._active: Operator[str] | None = None
        self._close_done: Event | None = None

    def initialize(self, config_path: str | Path | None = None) -> None:
        path = Path(config_path).expanduser().resolve() if config_path is not None else DEFAULT_CONFIG
        with self._lock:
            if self._close_done is not None:
                raise RuntimeError("STT is closing")
            if self._config is not None:
                if path == self._config_path and load_config(path) == self._config:
                    return
                raise RuntimeError("STT is already initialized with another configuration; close it first")

            config = load_config(path)
            audio_capture = AudioCapture(config.audio)
            transcriber = create_transcriber(config)
            try:
                speech_detector = SpeechDetector(config.vad, config.cache_dir / "silero")
                wake_word_detector = (
                    WakeWordDetector(config.wakeword, config.cache_dir / config.wakeword.backend)
                    if config.wakeword.enabled else None
                )
            except BaseException:
                transcriber.close()
                raise

            self._config_path = path
            self._config = config
            self._audio_capture = audio_capture
            self._transcriber = transcriber
            self._speech_detector = speech_detector
            self._wake_word_detector = wake_word_detector

    def listen(self, *, on_feedback: FeedbackCallback | None = None) -> Operator[str]:
        with self._lock:
            if self._config is None or self._close_done is not None:
                raise RuntimeError("STT is not accepting listen requests; initialize it first")
            if self._active is not None:
                raise RuntimeError("A listening operation is already active")
            operation = Operator[str](default_feedback=False)
            if on_feedback is not None:
                operation.on_feedback(on_feedback)
            worker = Thread(target=self._run, args=(operation,), name="stt-worker", daemon=True)
            self._active = operation
            self._worker = worker
            try:
                worker.start()
            except BaseException:
                self._active = self._worker = None
                raise
            return operation

    def _run(self, operation: Operator[str]) -> None:
        cancelled = operation.is_cancellation_requested
        text = ""
        try:
            if not cancelled():
                audio = self._capture(operation)
                if audio and not cancelled():
                    operation.emit_feedback({"stage": "transcribing"})
                    if not cancelled():
                        text = self._transcriber.transcribe(audio)
        except Exception:
            _LOG.exception("Listening operation failed")
        finally:
            with self._lock:
                self._active = self._worker = None
                # Publish before accepting a new operation. Run user callbacks
                # outside the worker so they can close or listen again.
                operation._set_result("" if cancelled() else text, notify_async=True)

    def _capture(self, operation: Operator[str]) -> bytes:
        wake_word_detector = self._wake_word_detector
        self._speech_detector.reset()
        if wake_word_detector is not None:
            wake_word_detector.reset()
        cancelled = operation.is_cancellation_requested
        if cancelled():
            return b""
        with self._audio_capture.capture(cancelled) as read:
            if wake_word_detector is not None:
                operation.emit_feedback({"stage": "waiting_for_wakeword"})
                while frame := read(wake_word_detector.frame_samples, None):
                    if wake_word_detector.detects(frame):
                        break
                else:
                    return b""
            if cancelled():
                return b""
            operation.emit_feedback({"stage": "waiting_for_speech"})
            return self._record_speech(read, operation)

    def _record_speech(self, read: ReadFrame, operation: Operator[str]) -> bytes:
        config = self._config
        speech_detector = self._speech_detector
        frame_samples = speech_detector.frame_samples
        pre_samples = round(config.vad.pre_recording_duration * SAMPLE_RATE)
        silence_samples = ceil(config.vad.silence_duration * SAMPLE_RATE)
        max_samples = max(1, round(config.listening.max_speech_duration * SAMPLE_RATE))
        pre_roll = deque(maxlen=ceil(pre_samples / frame_samples))
        deadline = monotonic() + config.listening.speech_timeout

        while frame := read(frame_samples, deadline):
            if speech_detector.detects(frame):
                break
            pre_roll.append(frame)
        else:
            return b""

        deadline = monotonic() + config.listening.max_speech_duration
        operation.emit_feedback({"stage": "recording"})
        audio = bytearray(frame[:max_samples * 2])
        quiet_samples = 0
        while len(audio) < max_samples * 2 and (frame := read(frame_samples, deadline)):
            active = speech_detector.detects(frame)
            remaining_bytes = max_samples * 2 - len(audio)
            frame = frame[:remaining_bytes]
            audio.extend(frame)
            quiet_samples = 0 if active else quiet_samples + len(frame) // 2
            if quiet_samples >= silence_samples:
                del audio[-quiet_samples * 2:]
                break
        prefix = b"".join(pre_roll)[-pre_samples * 2:] if pre_samples else b""
        return prefix + audio

    def close(self) -> None:
        with self._lock:
            worker = self._worker
            if current_thread() is worker:
                raise RuntimeError("Call close() outside the listening worker's feedback callback")
            if self._config is None:
                return
            close_done = self._close_done
            if close_done is None:
                self._close_done = Event()
                if self._active is not None:
                    self._active.cancel()

        if close_done is not None:
            close_done.wait()
            return

        try:
            if worker is not None:
                worker.join()
        except BaseException:
            # Keep the transcriber available to the worker if the join is interrupted.
            with self._lock:
                self._close_done.set()
                self._close_done = None
            raise

        with self._lock:
            try:
                self._transcriber.close()
            finally:
                self._transcriber = self._audio_capture = None
                self._speech_detector = self._wake_word_detector = None
                self._config = self._config_path = None
                self._close_done.set()
                self._close_done = None
