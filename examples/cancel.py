"""Cancel a listening operation after two seconds."""

import sttflow as stt


def main():
    stt.initialize()
    try:
        operation = stt.listen()
        try:
            operation.wait_for_completion(timeout=2)
        except TimeoutError:
            operation.cancel()
            operation.wait_for_completion()
        print(repr(operation.result()))
    finally:
        stt.close()


if __name__ == "__main__":
    main()
