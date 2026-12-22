#!/usr/bin/env python3
"""Listen for one phrase and print its transcription."""

import sys

import sttflow as stt


def show_stage(feedback):
    if feedback["stage"] == "waiting_for_wakeword":
        print("Waiting for the wake word…", file=sys.stderr, flush=True)
    elif feedback["stage"] == "waiting_for_speech":
        print("Speak now.", file=sys.stderr, flush=True)


def main():
    stt.initialize()
    try:
        operation = stt.listen(on_feedback=show_stage)
        operation.wait_for_completion()
        if text := operation.result():
            print(text)
    except KeyboardInterrupt:
        pass
    finally:
        stt.close()


if __name__ == "__main__":
    main()
