"""Wake word detection over 80 ms PCM frames."""

from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from ._model_utils import download_model, require_model
from .config import WakeWordConfig


_HEY_NANO_URL = (
    "https://huggingface.co/0xrushi/nanowakeword-models/resolve/"
    "a1fc6cd9c9a88ca5f9740a5d0bb87f371246337d/hey_nano/hey_nano_cnn_v1.onnx"
)


class WakeWordDetector:
    frame_samples = 1280

    def __init__(self, config: WakeWordConfig, cache_dir: Path):
        self._threshold = config.threshold
        if config.backend == "nanowakeword":
            from nanowakeword import NanoInterpreter

            path = self._custom_model(config.model, cache_dir)
            if path is None:
                if self._model_name(config.model) != "hey_nano":
                    raise ValueError("NanoWakeWord model must be hey_nano, an ONNX path or an HTTP(S) URL")
                path = cache_dir / "hey_nano_cnn_v1.onnx"
                download_model(_HEY_NANO_URL + ".data", path.with_suffix(".onnx.data"))
                download_model(_HEY_NANO_URL, path)
            self._model = NanoInterpreter.load_model(str(path))
            predict = self._model.predict
            self._score = lambda audio: predict(audio).score
        else:
            self._model = self._load_openwakeword(config.model, cache_dir)
            predict = self._model.predict
            self._score = lambda audio: max(predict(audio).values(), default=0.0)

    @staticmethod
    def _custom_model(model, cache_dir):
        if isinstance(model, Path):
            return require_model(model)
        if urlsplit(model).scheme in ("https", "http"):
            url_key = sha256(model.encode()).hexdigest()
            return download_model(model, cache_dir / "custom" / url_key / "wakeword.onnx")
        return None

    @staticmethod
    def _model_name(name):
        return name.lower().replace(" ", "_").replace("-", "_")

    def _load_openwakeword(self, model, cache_dir):
        try:
            from openwakeword import FEATURE_MODELS, MODELS, Model
        except ImportError as error:
            raise RuntimeError('Install STTFlow with the "openwakeword" extra') from error

        path = self._custom_model(model, cache_dir)
        if path is None:
            name = self._model_name(model)
            if name not in MODELS:
                raise ValueError(f"Unknown wake word {model!r}. Available models: {', '.join(MODELS)}")
            path = self._official_model(MODELS[name], cache_dir)

        return Model(
            wakeword_models=[str(path)],
            inference_framework="onnx",
            melspec_model_path=str(self._official_model(FEATURE_MODELS["melspectrogram"], cache_dir)),
            embedding_model_path=str(self._official_model(FEATURE_MODELS["embedding"], cache_dir)),
        )

    @staticmethod
    def _official_model(model, cache_dir):
        url = model["download_url"].replace(".tflite", ".onnx")
        return download_model(url, cache_dir / url.rsplit("/", 1)[-1])

    def reset(self) -> None:
        self._model.reset()

    def detects(self, frame: bytes) -> bool:
        return self._score(np.frombuffer(frame, dtype="<i2")) >= self._threshold
