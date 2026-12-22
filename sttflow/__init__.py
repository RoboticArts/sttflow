"""Speech recognition with wake word detection and cancellable listening."""

from pathlib import Path

from .operator import Operator
from .stt_controller import FeedbackCallback, STTController

__all__ = ["initialize", "listen", "close", "Operator"]

_controller = STTController()


def initialize(config_path: str | Path | None = None) -> None:
    _controller.initialize(config_path)


def listen(*, on_feedback: FeedbackCallback | None = None) -> Operator[str]:
    return _controller.listen(on_feedback=on_feedback)


def close() -> None:
    _controller.close()
