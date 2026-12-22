"""Cancellable PCM input with a bounded PortAudio callback buffer."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from queue import Empty, Full, Queue
from time import monotonic

from .config import AudioConfig


_BLOCK_SAMPLES = 256  # Divides both the 512-sample VAD and 1280-sample wake-word frames.
_POLL_INTERVAL = 0.05
ReadFrame = Callable[[int, float | None], bytes]


class AudioCapture:
    def __init__(self, config: AudioConfig):
        try:
            import sounddevice
        except OSError as error:
            raise RuntimeError("Audio requires PortAudio (install libportaudio2)") from error
        self._sounddevice = sounddevice
        self._settings = {
            "device": config.device,
            "samplerate": config.sample_rate,
            "channels": config.channels,
            "dtype": "int16",
        }
        sounddevice.check_input_settings(**self._settings)

    @contextmanager
    def capture(self, cancelled: Callable[[], bool]) -> Iterator[ReadFrame]:
        """Yield a frame reader. Empty bytes signal cancellation or an expired deadline."""
        blocks = Queue(maxsize=64)
        failure = None

        def callback(indata, frames, time_info, status):
            nonlocal failure
            if status.input_overflow:
                failure = "PortAudio reported an input overflow"
            else:
                try:
                    blocks.put_nowait(bytes(indata))
                    return
                except Full:
                    failure = "Audio capture buffer overflowed"
            raise self._sounddevice.CallbackAbort

        stream = self._sounddevice.RawInputStream(
            **self._settings, blocksize=_BLOCK_SAMPLES, callback=callback,
        )

        def read(frame_samples, deadline=None):
            if frame_samples <= 0 or frame_samples % _BLOCK_SAMPLES:
                raise ValueError(f"Frame size must be a positive multiple of {_BLOCK_SAMPLES}")
            frame = bytearray()
            while len(frame) < frame_samples * 2 and not cancelled():
                if failure is not None:
                    raise RuntimeError(failure)
                remaining = _POLL_INTERVAL if deadline is None else deadline - monotonic()
                if remaining <= 0:
                    return b""
                try:
                    frame.extend(blocks.get(timeout=min(remaining, _POLL_INTERVAL)))
                except Empty:
                    if not stream.active and not cancelled():
                        raise RuntimeError(failure or "Audio capture stopped unexpectedly")
            return b"" if cancelled() else bytes(frame)

        try:
            stream.start()
            yield read
        finally:
            try:
                stream.abort()
            finally:
                stream.close()
