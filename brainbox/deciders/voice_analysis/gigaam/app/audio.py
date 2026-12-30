"""The sound as the GigaAM models take it"""
from io import BytesIO
import numpy as np
import soundfile

SAMPLE_RATE = 16000
WINDOW, STEP, MELS = 320, 160, 64
# In samples. The model takes recordings of up to 30 seconds, and its memory grows as the square of the length
LONGEST_PART, PAUSE = 30 * SAMPLE_RATE, SAMPLE_RATE // 5


def read_samples(audio: bytes) -> np.ndarray:
    """One channel at `SAMPLE_RATE`"""
    if audio[36:44] == b'data' + bytes(4):
        # The header of a WAV that is still being recorded has no length yet
        audio = audio[:40] + (len(audio) - 44).to_bytes(4, 'little') + audio[44:]
    samples, sample_rate = soundfile.read(BytesIO(audio), dtype='float32', always_2d=True)
    samples = samples.mean(axis=1)
    if sample_rate != SAMPLE_RATE and len(samples) > 0:
        length = round(len(samples) * SAMPLE_RATE / sample_rate)
        samples = np.fft.irfft(np.fft.rfft(samples), length) * (length / len(samples))
    return samples


def last_sound(samples: np.ndarray, times_quietest: float, times_loudest: float) -> int:
    """The end of the last sound that is so loud, compared both with the quietest place and with the loudest one. 0 if there is none"""
    windows = samples[:len(samples) // WINDOW * WINDOW].reshape(-1, WINDOW)
    if len(windows) == 0:
        return 0
    levels = np.sqrt((windows ** 2).mean(axis=1))
    loudest = np.sort(levels)[-5:][0]  # a click is shorter than 5 windows
    loud = np.flatnonzero(levels > max(times_quietest * levels.min(), times_loudest * loudest))
    return (int(loud[-1]) + 1) * WINDOW if len(loud) > 0 else 0


def split(samples: np.ndarray) -> list[np.ndarray]:
    """A long recording by parts, each one ends at the quietest place of the second half of `LONGEST_PART`"""
    parts = []
    while len(samples) > LONGEST_PART:
        energy = np.cumsum(samples[LONGEST_PART // 2:LONGEST_PART] ** 2, dtype=np.float64)
        end = LONGEST_PART // 2 + int((energy[PAUSE:] - energy[:-PAUSE]).argmin()) + PAUSE // 2
        parts.append(samples[:end])
        samples = samples[end:]
    return [*parts, samples]


def log_mel(samples: np.ndarray) -> np.ndarray:
    """The energies of the sound in the mel bands, as in the training of the model"""
    samples = np.pad(samples, (0, max(0, WINDOW - len(samples))))
    windows = np.lib.stride_tricks.sliding_window_view(samples, WINDOW)[::STEP] * np.hanning(WINDOW + 1)[:-1]
    energies = np.abs(np.fft.rfft(windows)) ** 2 @ _mel_filters()
    return np.log(np.clip(energies, 1e-9, 1e9)).T.astype(np.float32)


def _mel_filters() -> np.ndarray:
    """The triangles of the HTK scale from 0 to a half of the sample rate"""
    top = 2595 * np.log10(1 + SAMPLE_RATE / 2 / 700)
    edges = 700 * (10 ** (np.linspace(0, top, MELS + 2) / 2595) - 1)
    frequencies = np.linspace(0, SAMPLE_RATE / 2, WINDOW // 2 + 1)[:, None]
    rising, falling = (frequencies - edges[:-2]) / np.diff(edges)[:-1], (edges[2:] - frequencies) / np.diff(edges)[1:]
    return np.maximum(0, np.minimum(rising, falling))
