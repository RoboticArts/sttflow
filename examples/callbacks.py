"""Receive listening stages and the final transcript through callbacks."""

from pathlib import Path
from threading import Event

import sttflow as stt


def main():
    completed = Event()

    def on_result(text):
        print(f"Result: {text!r}")
        completed.set()

    # Use your own YAML path to load a custom configuration.
    yaml_path = Path(stt.__file__).with_name("config.yaml")
    stt.initialize(config_path=yaml_path)
    try:
        operation = stt.listen(on_feedback=lambda feedback: print(feedback["stage"]))
        operation.on_result(on_result)
        operation.wait_for_completion()
        completed.wait()
    finally:
        stt.close()


if __name__ == "__main__":
    main()
