"""Load and validate the local STT configuration."""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import yaml

if TYPE_CHECKING:
    from .transcriber import FasterWhisperConfig, OpenAIConfig


DEFAULT_CONFIG = Path(__file__).resolve().with_name("config.yaml")
SAMPLE_RATE = 16000


def default_models_dir() -> Path:
    cache_home = os.environ.get("XDG_CACHE_HOME")
    cache = Path(cache_home) if cache_home else Path.home() / ".cache"
    if not cache.is_absolute():
        cache = Path.home() / ".cache"
    return cache / "sttflow" / "models"


@dataclass(frozen=True)
class AudioConfig:
    device: int | str | None = None
    sample_rate: int = SAMPLE_RATE
    channels: int = 1


@dataclass(frozen=True)
class WakeWordConfig:
    enabled: bool = True
    model: str | Path = "hey_nano"
    threshold: float = 0.5
    backend: str = "nanowakeword"


@dataclass(frozen=True)
class VADConfig:
    model: str | Path = "silero"
    threshold: float = 0.5
    silence_duration: float = 0.6
    pre_recording_duration: float = 0.3


@dataclass(frozen=True)
class ListeningConfig:
    speech_timeout: float = 5.0
    max_speech_duration: float = 30.0


@dataclass(frozen=True)
class Config:
    engine: "FasterWhisperConfig | OpenAIConfig"
    wakeword: WakeWordConfig = WakeWordConfig()
    vad: VADConfig = VADConfig()
    audio: AudioConfig = AudioConfig()
    listening: ListeningConfig = ListeningConfig()
    cache_dir: Path = field(default_factory=default_models_dir)


def _section(data, name):
    section = data.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"{name} must be a mapping")
    return section


def _string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _number(value, name, *, positive=False, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be between 0 and {maximum}" if maximum is not None
                         else f"{name} must be nonnegative")
    return float(value)


def _onnx_path(value, directory, name):
    path = Path(value).expanduser()
    if path.suffix.lower() != ".onnx":
        raise ValueError(f"{name} must point to an ONNX file")
    return (directory / path).resolve()


def _wakeword(settings, directory):
    enabled = settings.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("wakeword.enabled must be a boolean")
    # Existing YAML files with an explicit model used OpenWakeWord.
    backend = settings.get("backend", "openwakeword" if "model" in settings else "nanowakeword")
    if backend not in ("nanowakeword", "openwakeword"):
        raise ValueError("wakeword.backend must be nanowakeword or openwakeword")
    default_model = "hey_nano" if backend == "nanowakeword" else "hey_jarvis"
    model = _string(settings.get("model", default_model), "wakeword.model")
    url = urlsplit(model)
    if url.scheme:
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("wakeword.model URL must use HTTP or HTTPS")
    elif Path(model).name != model or Path(model).suffix or model.startswith(("~", ".")):
        model = _onnx_path(model, directory, "wakeword.model")
    return WakeWordConfig(
        enabled, model,
        _number(settings.get("threshold", 0.5), "wakeword.threshold", positive=True, maximum=1),
        backend,
    )


def _vad(settings, directory):
    model = _string(settings.get("model", "silero"), "vad.model")
    if model != "silero":
        model = _onnx_path(model, directory, "vad.model")
    return VADConfig(
        model,
        _number(settings.get("threshold", 0.5), "vad.threshold", positive=True, maximum=1),
        _number(settings.get("silence_duration", 0.6), "vad.silence_duration", positive=True),
        _number(settings.get("pre_recording_duration", 0.3), "vad.pre_recording_duration"),
    )


def _audio(settings):
    device = settings.get("device")
    if isinstance(device, str):
        device = _string(device, "audio.device")
    elif device is not None and (type(device) is not int or device < 0):
        raise ValueError("audio.device must be null, a nonnegative index or a device name")
    rate = settings.get("sample_rate", SAMPLE_RATE)
    channels = settings.get("channels", 1)
    if type(rate) is not int or rate != SAMPLE_RATE:
        raise ValueError(f"audio.sample_rate must be {SAMPLE_RATE}")
    if type(channels) is not int or channels != 1:
        raise ValueError("audio.channels must be 1")
    return AudioConfig(device, rate, channels)


def load_config(path: str | Path | None = None) -> Config:
    from .transcriber import load_engine_config

    path = Path(path).expanduser().resolve() if path is not None else DEFAULT_CONFIG
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("configuration must be a mapping")
        listening = _section(data, "listening")
        return Config(
            engine=load_engine_config(_section(data, "engine"), path.parent),
            wakeword=_wakeword(_section(data, "wakeword"), path.parent),
            vad=_vad(_section(data, "vad"), path.parent),
            audio=_audio(_section(data, "audio")),
            listening=ListeningConfig(
                _number(listening.get("speech_timeout", 5.0), "listening.speech_timeout", positive=True),
                _number(listening.get("max_speech_duration", 30.0),
                        "listening.max_speech_duration", positive=True),
            ),
        )
    except (OSError, ValueError, OverflowError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid STT configuration {path}: {error}") from error
