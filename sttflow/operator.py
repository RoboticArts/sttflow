"""Generic asynchronous operation handle."""

from __future__ import annotations

from collections.abc import Callable
import logging
from threading import Event, Lock, Thread
import time
from typing import Any, Generic, TypeVar, cast


_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")


class Operator(Generic[_T]):
    def __init__(
        self,
        *,
        default_feedback: bool = True,
        cancel_callback: Callable[[Operator[_T]], None] | None = None,
    ) -> None:
        self._created = time.monotonic()
        self._default_feedback = default_feedback
        self._lock = Lock()
        self._done = Event()
        self._cancel_requested = Event()
        self._cancel_callback = cancel_callback
        self._result: _T | None = None
        self._feedback_callbacks: list[Callable[[dict[str, Any]], None]] = []
        self._result_callbacks: list[Callable[[_T], None]] = []
        self._feedback_thread: Thread | None = None
        self._feedback_in_progress = False
        self._result_ready = False

    def result(self) -> _T | None:
        """Return the stored result without waiting for completion."""
        with self._lock:
            return self._result

    def wait_for_completion(self, timeout: float | None = None) -> None:
        """Wait for the executor to provide a result, optionally raising on timeout."""
        if not self._done.wait(timeout):
            raise TimeoutError("Operation has not completed")

    def on_feedback(self, callback: Callable[[dict[str, Any]], None]) -> None:
        if not callable(callback):
            raise TypeError("feedback callback must be callable")
        with self._lock:
            if self._done.is_set():
                return
            self._feedback_callbacks.append(callback)
            if self._default_feedback and self._feedback_thread is None:
                self._feedback_thread = Thread(
                    target=self._feedback_loop, name="operator-feedback", daemon=True
                )
                self._feedback_thread.start()

    def on_result(self, callback: Callable[[_T], None]) -> None:
        if not callable(callback):
            raise TypeError("result callback must be callable")
        with self._lock:
            if not self._result_ready:
                self._result_callbacks.append(callback)
                return
            result = cast(_T, self._result)
        self._invoke(callback, result)

    def cancel(self) -> None:
        """Request cancellation and let the executor decide when it completes."""
        with self._lock:
            if self._done.is_set() or self._cancel_requested.is_set():
                return
            self._cancel_requested.set()
            callback = self._cancel_callback
        if callback is not None:
            callback(self)

    def is_cancellation_requested(self) -> bool:
        return self._cancel_requested.is_set()

    def _set_result(self, result: _T, *, notify_async: bool = False) -> None:
        """Store the executor's final result and notify waiting callers."""
        with self._lock:
            if self._done.is_set():
                return
            self._result = result
            self._cancel_callback = None
            self._done.set()
            callbacks = self._take_result_callbacks_locked()
        if notify_async and callbacks:
            Thread(
                target=self._notify_result,
                args=(callbacks,),
                name="operator-result",
                daemon=True,
            ).start()
        else:
            self._notify_result(callbacks)

    def _take_result_callbacks_locked(self) -> list[Callable[[_T], None]]:
        # Completion may occur inside a feedback callback. Defer notification
        # until it returns, without joining the feedback thread or holding a lock.
        if not self._done.is_set() or self._feedback_in_progress or self._result_ready:
            return []
        self._result_ready = True
        self._feedback_callbacks.clear()
        callbacks = self._result_callbacks
        self._result_callbacks = []
        return callbacks

    def _notify_result(self, callbacks: list[Callable[[_T], None]]) -> None:
        if not callbacks:
            return
        result = cast(_T, self.result())
        for callback in callbacks:
            self._invoke(callback, result)

    def _feedback_loop(self) -> None:
        while not self._done.wait(0.5):
            self.emit_feedback({"elapsed_time": time.monotonic() - self._created})

    def emit_feedback(self, payload: dict[str, Any]) -> None:
        """Publish custom feedback when default_feedback is disabled."""
        with self._lock:
            if self._done.is_set() or self._feedback_in_progress:
                return
            self._feedback_in_progress = True
            callbacks = list(self._feedback_callbacks)
        try:
            for callback in callbacks:
                if self._done.is_set():
                    break
                self._invoke(callback, payload)
        finally:
            with self._lock:
                self._feedback_in_progress = False
                result_callbacks = self._take_result_callbacks_locked()
            self._notify_result(result_callbacks)

    @staticmethod
    def _invoke(callback: Callable[[Any], None], payload: Any) -> None:
        try:
            callback(payload)
        except Exception:
            _LOG.exception("Operation callback failed")
