![Python](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)

# STTFlow

A Python library for speech recognition, with wake word detection, voice
activity detection, cancellation and callbacks. NanoWakeWord is the default wake word detector and Faster Whisper is the default
transcription engine.

## Installation

Requires Python 3.12 or later. Install the system dependencies on Ubuntu.

```bash
sudo apt update
sudo apt install -y git python3-venv libportaudio2
```

Create a workspace and activate a shared Python virtual environment:

```bash
mkdir -p ~/workspace
cd ~/workspace
python3 -m venv .venv
source .venv/bin/activate
```

Clone and install STTFlow from the workspace directory.

```bash
git clone https://github.com/RoboticArts/sttflow.git
python -m pip install ./sttflow
```

The workspace will look like this.

```text
workspace/
├── .venv/
└── sttflow/
```

For development, use an editable installation instead:

```bash
python -m pip install -e ./sttflow
```

**Optional backends**

STTFlow supports separate backends for transcription and wake word detection. 

| Component | Backend | Extra |
|---|---|---|
| Transcription | Faster Whisper | Included |
| Transcription | OpenAI | `openai` |
| Wake word | NanoWakeWord | Included |
| Wake word | OpenWakeWord | `openwakeword` |

Example:

```bash
python -m pip install "./sttflow[openai,openwakeword]"
```

Select them in your YAML configuration. OpenAI requires `OPENAI_API_KEY`.

## Quick Start

Run the listening example.

```bash
cd sttflow
python examples/listen.py
```

Say “Hey Nano”, then speak when the example prints “Speak now.” It prints one
transcription and exits. If the wait for speech times out, it exits without a
transcription. Press Ctrl+C to quit while waiting.

The first run downloads the default models. Subsequent runs with the default
configuration work offline once the models are cached.

## Examples

Run these examples from the `sttflow/` checkout.

```bash
python examples/listen.py
python examples/cancel.py
python examples/callbacks.py
```

## Python API

### Synchronous

```python
import sttflow as stt

stt.initialize()
try:
    operation = stt.listen()
    operation.wait_for_completion()
    print(operation.result())
finally:
    stt.close()
```

### Asynchronous and cancellation

After `stt.initialize()`, pass the feedback callback to `listen()` so it can
receive the first stage.

```python
operation = stt.listen(on_feedback=lambda feedback: print(feedback["stage"]))
operation.on_result(lambda text: print(text))

operation.cancel()
operation.wait_for_completion()
```

`listen()` starts one background operation and returns an `Operator[str]`.
A second call while that operation is active raises `RuntimeError`.

| Method | Description |
|---|---|
| `wait_for_completion(timeout=None)` | Wait for the operation. An expired wait raises `TimeoutError`. |
| `result()` | Return `None` while pending, a transcript on success, or `""` on cancellation, speech timeout, execution error or an empty transcription. |
| `on_feedback(callback)` | Receive future stage changes as dictionaries with a `stage` key. Pass the callback to `listen(on_feedback=...)` to receive the first stage reliably. |
| `on_result(callback)` | Receive the final string once. Registration after completion also delivers the result. |
| `cancel()` | Request cooperative cancellation. |

The stages are `waiting_for_wakeword` when enabled, `waiting_for_speech`,
`recording` and `transcribing`. Keep feedback callbacks short because they run
in the listening worker. Call `close()` from the application or a result
callback. It cancels active listening, waits for the worker and releases
resources. A synchronous transcription already in progress finishes its
current call before cancellation completes. Execution errors are logged.

## Configuration

The packaged `sttflow/config.yaml` contains the default settings:

```yaml
engine:
  type: faster_whisper

  faster_whisper:
    model: tiny.en
    device: cpu
    compute_type: int8
    language: en
    beam_size: 5

  openai:
    model: gpt-transcribe
    language: en
    timeout: 15.0

wakeword:
  enabled: true
  backend: nanowakeword
  model: hey_nano
  threshold: 0.5

vad:
  model: silero
  threshold: 0.5
  silence_duration: 0.6
  pre_recording_duration: 0.3

audio:
  device: null
  sample_rate: 16000
  channels: 1

listening:
  speech_timeout: 5.0
  max_speech_duration: 30.0
```

Set `audio.device` to an input device index or name, or leave it null for the
system default. Run `python -m sounddevice` to list audio devices. For automatic
language detection with Faster Whisper, use a multilingual model and set
`engine.faster_whisper.language` to `null`.

Set `wakeword.enabled: false` to start listening for speech immediately.
Set `engine.type` to `openai` to use OpenAI for transcription.

To use OpenWakeWord with “Hey Jarvis”, set these options in your YAML.

```yaml
wakeword:
  backend: openwakeword
  model: hey_jarvis
```

Existing YAML files that specify a model without a backend select OpenWakeWord.
For a custom wake word, set `wakeword.backend` and point `wakeword.model` to a
compatible local ONNX file or an HTTP(S) URL to a self-contained ONNX file.

### Models

STTFlow caches downloaded models under `~/.cache/sttflow/models/` or
`$XDG_CACHE_HOME/sttflow/models/` when set to an absolute path. Faster Whisper
caches its models in `faster_whisper/` when selected. Wake word ONNX models are
cached in `nanowakeword/` or `openwakeword/`, depending on the backend. The
default [Hey Nano model](https://huggingface.co/0xrushi/nanowakeword-models)
also has an `.onnx.data` file.

To customize settings, copy the packaged YAML to a location of your choice
and pass that path to `initialize()`.

```python
stt.initialize("/path/to/config.yaml")
```

Relative model paths are resolved against that YAML. Call `stt.close()`
before changing configuration.

## Architecture

```mermaid
flowchart TD
    A(Application) --> N(["stt.listen()"]) --> C
    E --> O([Operator returned at start]) --> A
    M(Microphone) --> R

    subgraph sttflow
        Q(["config.yaml"]) --> D("<b>config.py</b><br/>Load and validate settings")
        D -.-> C
        C -->|Create operation| E("<b>operator.py</b><br/>Sync / async control")
        R("<b>audio_capture.py</b><br/>Audio capture") --> F([PCM frames])
        F --> C("<b>stt_controller.py</b><br/>Coordinate listening and transcription")
        C <-->|Optional wake word check| W("<b>wake_word_detector.py</b><br/>Wake word detection")
        C <-->|Speech check| V("<b>speech_detector.py</b><br/>Speech detection")
        C --> H([Captured PCM])
        H --> G("<b>transcriber.py</b><br/>Speech transcription")
        G --> T([Text]) --> C
        C -->|Publish stages and final result| E
    end

    classDef file fill:#e3f2fd,stroke:#bcd3e6,color:#17466b
    classDef data fill:#f1f8fd,stroke:#d2e3f0,color:#17466b
    classDef external fill:#f2f2f2,stroke:#d0d0d0,color:#333
    class C,D,E,G,R,V,W file
    class F,H,N,O,Q,T data
    class A,M external
    style sttflow fill:#f5f5f5,stroke:#ddd,color:#333
    linkStyle default stroke:#94a3b8,stroke-width:1.2px
```

`STTController` returns an `Operator` when listening starts. `AudioCapture`
supplies microphone PCM frames. `WakeWordDetector` checks for the activation
phrase when enabled, and `SpeechDetector` tells the controller which frames
contain speech. The controller sends the recorded phrase to the transcriber
and publishes the stages and final text through the operator. The detectors
and transcriber share `_model_utils.py` for model download or local file checks.

## Tests

Run the suite from the STTFlow directory with the environment activated.

```bash
python -m unittest discover -s tests -v
```

The tests use simulated audio streams, model files and transcribers.
They run without a microphone, model weights, an API key or internet access.

## AI Transparency

STTFlow was developed using an AI-assisted workflow with OpenAI Codex.

The author defined the requirements and software architecture, directed the implementation, and validated the resulting software.

OpenAI Codex generated the initial source code and automated tests.

## License

This project is licensed under the [MIT License](LICENSE).
