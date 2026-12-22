"""Speech activity detection with Silero and ONNX Runtime."""

from pathlib import Path

import numpy as np

from ._model_utils import download_model, require_model
from .config import SAMPLE_RATE, VADConfig


_MODEL_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/v6.2/"
    "src/silero_vad/data/silero_vad.onnx"
)


class SpeechDetector:
    frame_samples = 512
    _context_samples = 64

    def __init__(self, config: VADConfig, cache_dir: Path):
        import onnxruntime as ort

        model = (
            require_model(config.model) if isinstance(config.model, Path)
            else download_model(_MODEL_URL, cache_dir / "silero_vad_v6.2.onnx")
        )
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"],
        )
        self._threshold = config.threshold
        self._sample_rate = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_samples), dtype=np.float32)

    def detects(self, frame: bytes) -> bool:
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768
        if samples.size != self.frame_samples:
            raise ValueError(f"Silero requires {self.frame_samples} samples per frame")
        audio = np.concatenate((self._context, samples.reshape(1, -1)), axis=1)
        probability, self._state = self._session.run(None, {
            "input": audio, "state": self._state, "sr": self._sample_rate,
        })
        self._context = audio[:, -self._context_samples:]
        return probability.item() >= self._threshold
