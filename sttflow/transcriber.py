"""Transcribers for mono 16 kHz signed 16-bit PCM."""

from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import re
import wave

import numpy as np

from ._model_utils import has_model, require_model
from .config import Config, SAMPLE_RATE, _number, _section, _string


def _language(settings, engine, pattern):
    language = settings.get("language", "en")
    if language is None:
        return None
    if not isinstance(language, str) or not re.fullmatch(pattern, language):
        raise ValueError(f"engine.{engine}.language must be a language code or null")
    return language


@dataclass(frozen=True)
class FasterWhisperConfig:
    model: str | Path
    device: str
    compute_type: str
    language: str | None
    beam_size: int

    @classmethod
    def load(cls, settings, directory):
        prefix = "engine.faster_whisper"
        model = _string(settings.get("model", "tiny.en"), f"{prefix}.model")
        directory_candidate = directory / Path(model).expanduser()
        if model.startswith(("/", "./", "../", "~")) or directory_candidate.is_dir():
            model = directory_candidate.resolve()
        device = _string(settings.get("device", "cpu"), f"{prefix}.device")
        if device not in ("cpu", "cuda", "auto"):
            raise ValueError(f"{prefix}.device must be cpu, cuda or auto")
        compute_type = _string(settings.get("compute_type", "int8"), f"{prefix}.compute_type")
        if compute_type not in (
            "default", "auto", "int8", "int8_float32", "int8_float16", "int8_bfloat16",
            "int16", "float32", "float16", "bfloat16",
        ):
            raise ValueError(f"Unsupported {prefix}.compute_type: {compute_type}")
        beam_size = settings.get("beam_size", 5)
        if type(beam_size) is not int or beam_size < 1:
            raise ValueError(f"{prefix}.beam_size must be a positive integer")
        return cls(model, device, compute_type, _language(settings, "faster_whisper", r"[a-z]{2,3}"), beam_size)


@dataclass(frozen=True)
class OpenAIConfig:
    model: str
    language: str | None
    timeout: float

    @classmethod
    def load(cls, settings):
        return cls(
            _string(settings.get("model", "gpt-transcribe"), "engine.openai.model"),
            _language(settings, "openai", r"[a-z]{2}"),
            _number(settings.get("timeout", 15.0), "engine.openai.timeout", positive=True),
        )


def load_engine_config(settings, directory):
    engine = settings.get("type", "faster_whisper")
    if engine == "faster_whisper":
        return FasterWhisperConfig.load(_section(settings, engine), directory)
    if engine == "openai":
        return OpenAIConfig.load(_section(settings, engine))
    raise ValueError(f"Unsupported engine.type: {engine!r}")


def create_transcriber(config: Config) -> "FasterWhisperTranscriber | OpenAITranscriber":
    if isinstance(config.engine, FasterWhisperConfig):
        return FasterWhisperTranscriber(config.engine, config.cache_dir / "faster_whisper")
    return OpenAITranscriber(config.engine)


class FasterWhisperTranscriber:
    def __init__(self, config: FasterWhisperConfig, cache_dir: Path):
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError("Install STTFlow with its Faster Whisper dependency") from error

        model_dir = self._ensure_model(config.model, cache_dir)
        self._model = WhisperModel(
            str(model_dir), device=config.device, compute_type=config.compute_type,
            local_files_only=True,
        )
        self._config = config

    @staticmethod
    def _ensure_model(model: str | Path, cache_dir: Path) -> Path:
        required = ("model.bin", "config.json", "tokenizer.json")
        if isinstance(model, Path):
            folder = model
        else:
            from faster_whisper.utils import download_model
            from huggingface_hub.errors import LocalEntryNotFoundError

            try:
                folder = Path(download_model(model, cache_dir=str(cache_dir), local_files_only=True))
            except LocalEntryNotFoundError:
                folder = None
            if folder is None or any(not has_model(folder / name) for name in required):
                folder = Path(download_model(model, cache_dir=str(cache_dir)))
        for name in required:
            require_model(folder / name)
        return folder

    def transcribe(self, audio: bytes) -> str:
        samples = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768
        segments, _ = self._model.transcribe(
            samples, language=self._config.language, beam_size=self._config.beam_size,
        )
        return "".join(segment.text for segment in segments).strip()

    def close(self) -> None:
        self._model = None


class OpenAITranscriber:
    def __init__(self, config: OpenAIConfig):
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError('Install STTFlow with the "openai" extra') from error

        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY to use the OpenAI transcription engine")
        self._client = OpenAI(api_key=api_key, timeout=config.timeout, max_retries=0)
        self._config = config

    def transcribe(self, audio: bytes) -> str:
        with BytesIO() as data:
            with wave.open(data, "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                wav.writeframes(audio)
            payload = data.getvalue()
        if len(payload) > 25_000_000:
            raise ValueError("OpenAI transcription accepts WAV files up to 25 MB")
        options = {}
        if self._config.language is not None:
            options["language"] = self._config.language
        response = self._client.audio.transcriptions.create(
            file=("speech.wav", payload, "audio/wav"), model=self._config.model, **options,
        )
        return response.text.strip()

    def close(self) -> None:
        self._client.close()
