from dataclasses import replace
from importlib.resources import files
from io import BytesIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from sttflow._model_utils import download_model
from sttflow.audio_capture import AudioCapture
from sttflow.config import AudioConfig, VADConfig, WakeWordConfig, default_models_dir, load_config
from sttflow.speech_detector import SpeechDetector
from sttflow.transcriber import FasterWhisperConfig, OpenAIConfig, create_transcriber
from sttflow.wake_word_detector import WakeWordDetector


class DirectoryTestCase(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)


class ConfigTests(DirectoryTestCase):
    def load(self, settings):
        file = self.root / "stt.yaml"
        file.write_text(settings, encoding="utf-8")
        return load_config(file)

    def test_packaged_defaults(self):
        self.assertTrue(files("sttflow").joinpath("config.yaml").is_file())
        config = load_config()
        self.assertEqual(config, self.load("{}"))
        self.assertIsInstance(config.engine, FasterWhisperConfig)
        self.assertEqual(config.engine.model, "tiny.en")
        self.assertTrue(config.wakeword.enabled)
        self.assertEqual((config.wakeword.backend, config.wakeword.model), ("nanowakeword", "hey_nano"))

    def test_wakeword_backend_defaults_and_legacy_model(self):
        explicit = self.load("wakeword: {backend: openwakeword}").wakeword
        self.assertEqual(explicit.model, "hey_jarvis")
        legacy = self.load("wakeword: {model: hey_jarvis}").wakeword
        self.assertEqual(legacy, explicit)

    def test_only_selected_engine_settings_are_validated(self):
        config = self.load("""\
engine:
  type: openai
  faster_whisper: ignored
  openai: {model: whisper-1, language: null, timeout: 2}
wakeword: {enabled: false, model: my-word.onnx}
vad: {model: models/silero.onnx}
audio: {device: "USB microphone"}
""")
        self.assertEqual(config.engine, OpenAIConfig("whisper-1", None, 2))
        self.assertFalse(config.wakeword.enabled)
        self.assertEqual(config.wakeword.model, self.root / "my-word.onnx")
        self.assertEqual(config.vad.model, self.root / "models/silero.onnx")
        self.assertEqual(config.audio.device, "USB microphone")
        config = self.load("engine: {faster_whisper: {model: ./models/tiny}, openai: ignored}")
        self.assertEqual(config.engine.model, self.root / "models/tiny")
        config = self.load("engine: {faster_whisper: {model: Systran/faster-whisper-tiny}}")
        self.assertEqual(config.engine.model, "Systran/faster-whisper-tiny")

    def test_invalid_settings(self):
        for yaml, field in (
            ("[]", "mapping"),
            ("engine: {type: invalid}", "engine.type"),
            ("engine: {faster_whisper: {beam_size: true}}", "beam_size"),
            ("engine: {faster_whisper: {compute_type: bad}}", "compute_type"),
            ("engine: {faster_whisper: {device: 9}}", "device"),
            ("engine: {type: openai, openai: {timeout: .nan}}", "timeout"),
            ("engine: {type: openai, openai: {language: eng}}", "language"),
            ("wakeword: {enabled: 0}", "enabled"),
            ("wakeword: {backend: invalid}", "backend"),
            ("wakeword: {model: ftp://example.com/model.onnx}", "URL"),
            ("wakeword: {threshold: 0}", "threshold"),
            ("vad: {threshold: 1.1}", "threshold"),
            ("vad: {silence_duration: 0}", "silence_duration"),
            ("vad: {pre_recording_duration: -1}", "pre_recording_duration"),
            ("audio: {device: -1}", "device"),
            ("audio: {sample_rate: 48000}", "sample_rate"),
            ("audio: {channels: 2}", "channels"),
            ("listening: {speech_timeout: .inf}", "speech_timeout"),
            ("listening: {max_speech_duration: -1}", "max_speech_duration"),
        ):
            with self.subTest(settings=yaml), self.assertRaisesRegex(ValueError, field):
                self.load(yaml)

    def test_xdg_cache_location(self):
        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root)}):
            self.assertEqual(default_models_dir(), self.root / "sttflow/models")
        with patch.dict(os.environ, {"XDG_CACHE_HOME": "relative"}):
            self.assertEqual(default_models_dir(), Path.home() / ".cache/sttflow/models")


class ModelTests(DirectoryTestCase):
    def response(self, data, size):
        response = BytesIO(data)
        response.headers = {"Content-Length": str(size)}
        return response

    def test_atomic_download_reuses_cache_and_recovers_from_short_read(self):
        path = self.root / "models/model.onnx"
        path.parent.mkdir()
        path.touch()
        with patch("sttflow._model_utils.urlopen") as fetch:
            fetch.side_effect = [self.response(b"m", 5), self.response(b"model", 5)]
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                download_model("https://example.com/model.onnx", path)
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(path.read_bytes(), b"")
            self.assertEqual(download_model("https://example.com/model.onnx", path), path)
            self.assertEqual(download_model("https://example.com/model.onnx", path), path)
            self.assertEqual(path.read_bytes(), b"model")
            self.assertEqual(fetch.call_count, 2)

    def test_official_local_and_url_wakewords(self):
        create = Mock()
        backend = SimpleNamespace(
            Model=create,
            MODELS={"hey_jarvis": {"download_url": "https://example.com/jarvis.tflite"}},
            FEATURE_MODELS={
                "melspectrogram": {"download_url": "https://example.com/mel.tflite"},
                "embedding": {"download_url": "https://example.com/embedding.tflite"},
            },
        )
        local = self.root / "custom.onnx"
        local.write_bytes(b"onnx")
        with patch.dict(sys.modules, {"openwakeword": backend}), patch(
            "sttflow.wake_word_detector.download_model", side_effect=lambda url, path: path,
        ) as download:
            config = WakeWordConfig(backend="openwakeword", model="Hey Jarvis")
            detector = WakeWordDetector(config, self.root)
            download.assert_any_call("https://example.com/jarvis.onnx", self.root / "jarvis.onnx")
            self.assertEqual(download.call_count, 3)
            self.assertEqual(create.call_args.kwargs["inference_framework"], "onnx")
            create.return_value.predict.return_value = {"wakeword": 0.6}
            self.assertTrue(detector.detects(bytes(2560)))
            self.assertEqual(create.return_value.predict.call_args.args[0].dtype, np.int16)
            detector.reset()
            create.return_value.reset.assert_called_once()

            download.reset_mock()
            WakeWordDetector(replace(config, model=local), self.root)
            self.assertEqual(create.call_args.kwargs["wakeword_models"], [str(local)])
            self.assertEqual(download.call_count, 2)

            url = "https://example.com/custom.onnx?version=1"
            download.reset_mock()
            WakeWordDetector(replace(config, model=url), self.root)
            remote_url, remote_path = download.call_args_list[0].args
            self.assertEqual(remote_url, url)
            self.assertEqual(remote_path.relative_to(self.root).parts[0], "custom")
            self.assertEqual(remote_path.suffix, ".onnx")
            self.assertEqual(download.call_count, 3)

    def test_nanowakeword_default_download_and_inference(self):
        load = Mock()
        model = load.return_value
        model.predict.side_effect = [SimpleNamespace(score=0.3), SimpleNamespace(score=0.7)]
        backend = SimpleNamespace(NanoInterpreter=SimpleNamespace(load_model=load))
        with patch.dict(sys.modules, {"nanowakeword": backend, "openwakeword": None}), patch(
            "sttflow.wake_word_detector.download_model", side_effect=lambda url, path: path,
        ) as download:
            detector = WakeWordDetector(WakeWordConfig(), self.root)
        path = self.root / "hey_nano_cnn_v1.onnx"
        self.assertEqual([call.args[1] for call in download.call_args_list], [
            path.with_suffix(".onnx.data"), path,
        ])
        load.assert_called_once_with(str(path))
        detector.reset()
        model.reset.assert_called_once()
        self.assertFalse(detector.detects(bytes(2560)))
        self.assertTrue(detector.detects(bytes(2560)))
        self.assertEqual(model.predict.call_args.args[0].dtype, np.int16)

    def test_silero_pcm_context_state_and_reset(self):
        path = self.root / "silero.onnx"
        path.write_bytes(b"onnx")
        backend = Mock()
        state = np.ones((2, 1, 128), dtype=np.float32)
        session = backend.InferenceSession.return_value
        session.run.return_value = (np.array([[0.7]], dtype=np.float32), state)
        with patch.dict(sys.modules, {"onnxruntime": backend}), patch("sttflow.speech_detector.download_model") as fetch:
            detector = SpeechDetector(VADConfig(model=path), self.root)
        fetch.assert_not_called()
        self.assertTrue(detector.detects(np.full(512, 16384, dtype="<i2").tobytes()))
        inputs = session.run.call_args.args[1]
        self.assertEqual(inputs["sr"].item(), 16000)
        self.assertEqual(inputs["input"].shape, (1, 576))
        np.testing.assert_array_equal(inputs["input"][0, :64], 0)
        np.testing.assert_array_equal(inputs["input"][0, 64:], 0.5)
        np.testing.assert_array_equal(inputs["state"], 0)
        detector.detects(bytes(1024))
        inputs = session.run.call_args.args[1]
        self.assertIs(inputs["state"], state)
        np.testing.assert_array_equal(inputs["input"][0, :64], 0.5)
        detector.reset()
        detector.detects(bytes(1024))
        inputs = session.run.call_args.args[1]
        np.testing.assert_array_equal(inputs["state"], 0)
        np.testing.assert_array_equal(inputs["input"], 0)


class TranscriberTests(DirectoryTestCase):
    def create_model_files(self):
        for name in ("config.json", "model.bin", "tokenizer.json"):
            (self.root / name).write_bytes(b"model")

    def test_faster_whisper_download_cache_and_pcm(self):
        class CacheMiss(Exception):
            pass

        model_type = Mock()
        model_type.return_value.transcribe.return_value = (
            iter([SimpleNamespace(text=" hello"), SimpleNamespace(text=" world ")]), None,
        )
        fetch = Mock(side_effect=[CacheMiss(), str(self.root), str(self.root)])
        modules = {
            "faster_whisper": SimpleNamespace(WhisperModel=model_type),
            "faster_whisper.utils": SimpleNamespace(download_model=fetch),
            "huggingface_hub.errors": SimpleNamespace(LocalEntryNotFoundError=CacheMiss),
            "openai": None,
        }
        config = replace(load_config(), cache_dir=self.root)
        self.create_model_files()
        with patch.dict(sys.modules, modules):
            engine = create_transcriber(config)
            self.assertEqual(engine.transcribe(b"\x00\x80\x00\x40"), "hello world")
            call = model_type.return_value.transcribe.call_args
            self.assertEqual(call.args[0].dtype, np.float32)
            np.testing.assert_array_equal(call.args[0], [-1, 0.5])
            self.assertEqual(call.kwargs, {"language": "en", "beam_size": 5})
            engine.close()
            create_transcriber(config).close()
            local = replace(config, engine=replace(config.engine, model=self.root))
            create_transcriber(local).close()

        self.assertEqual(fetch.call_count, 3)
        self.assertTrue(fetch.call_args_list[0].kwargs["local_files_only"])
        self.assertNotIn("local_files_only", fetch.call_args_list[1].kwargs)
        self.assertTrue(fetch.call_args_list[2].kwargs["local_files_only"])
        model_type.assert_called_with(str(self.root), device="cpu", compute_type="int8", local_files_only=True)

    def test_openai_wav_timeout_requires_key_and_closes(self):
        client = Mock()
        api = client.return_value.audio.transcriptions
        api.create.return_value = SimpleNamespace(text=" cloud text ")
        config = replace(load_config(), engine=OpenAIConfig("gpt-transcribe", None, 3))
        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=client), "faster_whisper": None}):
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                    create_transcriber(config)
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
                engine = create_transcriber(config)
                self.assertEqual(engine.transcribe(b"\x01\x00\x02\x00"), "cloud text")
                engine.close()
        client.assert_called_once_with(api_key="test-key", timeout=3, max_retries=0)
        api_options = api.create.call_args.kwargs
        self.assertEqual(api_options["model"], "gpt-transcribe")
        self.assertNotIn("language", api_options)
        filename, data, mime = api_options["file"]
        self.assertEqual((filename, mime), ("speech.wav", "audio/wav"))
        with wave.open(BytesIO(data), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
            self.assertEqual(wav.readframes(2), b"\x01\x00\x02\x00")
        client.return_value.close.assert_called_once()


class AudioCaptureTests(unittest.TestCase):
    def setUp(self):
        self.backend = Mock(CallbackAbort=RuntimeError)
        self.stream = self.backend.RawInputStream.return_value
        self.stop = Event()
        with patch.dict(sys.modules, {"sounddevice": self.backend}):
            self.recorder = AudioCapture(AudioConfig(device="USB microphone"))

    def callback(self, block, overflow=False):
        callback = self.backend.RawInputStream.call_args.kwargs["callback"]
        callback(block, 256, None, SimpleNamespace(input_overflow=overflow))

    def test_frame_assembly_input_params_and_cancellation(self):
        self.backend.check_input_settings.assert_called_once_with(
            device="USB microphone", samplerate=16000, channels=1, dtype="int16",
        )
        with self.recorder.capture(self.stop.is_set) as read:
            self.callback(b"a" * 512)
            self.callback(b"b" * 512)
            self.assertEqual(read(512, None), b"a" * 512 + b"b" * 512)
            for value in range(5):
                self.callback(bytes([value]) * 512)
            self.assertEqual(read(1280, None), b"".join(bytes([value]) * 512 for value in range(5)))
            self.assertEqual(read(512, monotonic()), b"")
            self.stop.set()
            self.assertEqual(read(512, None), b"")
        self.stream.abort.assert_called_once()
        self.stream.close.assert_called_once()

    def test_releases_stream_after_overflow(self):
        with self.assertRaisesRegex(RuntimeError, "input overflow"):
            with self.recorder.capture(self.stop.is_set) as read:
                with self.assertRaises(self.backend.CallbackAbort):
                    self.callback(bytes(512), overflow=True)
                read(512, None)
        self.stream.abort.assert_called_once()
        self.stream.close.assert_called_once()

    def test_releases_stream_when_start_fails(self):
        self.stream.start.side_effect = RuntimeError("no microphone")
        with self.assertRaisesRegex(RuntimeError, "no microphone"):
            with self.recorder.capture(self.stop.is_set):
                self.fail("Stream should fail to start")
        self.stream.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
