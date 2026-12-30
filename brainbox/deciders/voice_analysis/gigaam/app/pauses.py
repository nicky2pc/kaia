"""The recognition of a recording that is still going on"""
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Iterator, Protocol, TypeVar
import numpy as np
from audio import PAUSE, SAMPLE_RATE, last_sound, read_samples

# In samples. A longer one is recognized only when it ends: it would take seconds in each pause
LONGEST_RECORDING = 12 * SAMPLE_RATE
# How loud they are, see `last_sound`. A doubtful sound may be the end of a phrase that is lost in the noise
SPEECH, DOUBTFUL_SOUND = (3, 0.04), (1.3, 0.02)

T = TypeVar('T')


class IRunOptions(Protocol):
    """RunOptions of onnxruntime: True stops the recognition that has them"""
    terminate: bool


def recognize_in_pauses(
        chunks: Iterable[bytes], recognize: Callable[[np.ndarray, IRunOptions], T], new_options: Callable[[], IRunOptions],
) -> T:
    """
    A page ends the recording after about a second of silence, and the recognition takes about as long. So everything is
    recognized as soon as the speech stops. If there is only silence later, it is the answer. If not, all is recognized again.
    """
    heard, answer, options = 0, None, new_options()
    with ThreadPoolExecutor(1) as executor:
        for samples, is_over in _as_it_grows(chunks):
            end = last_sound(samples, *(DOUBTFUL_SOUND if is_over else SPEECH))
            if end > heard or (is_over and answer is None):
                options.terminate, answer = True, None
                if is_over or len(samples) - end >= PAUSE:
                    heard, options = len(samples), new_options()
                    answer = executor.submit(recognize, samples, options)
        return answer.result()


def _as_it_grows(chunks: Iterable[bytes]) -> Iterator[tuple[np.ndarray, bool]]:
    """Everything that is recorded so far, and whether it is the whole recording"""
    audio, samples = b'', np.zeros(0)
    for chunk in chunks:
        audio += chunk
        if len(samples) <= LONGEST_RECORDING:
            samples = read_samples(audio)
            yield samples, False
    yield read_samples(audio), True
