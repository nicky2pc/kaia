from typing import Callable, Iterable
import numpy as np
from onnxruntime import RunOptions
from interface import IGigaAM, FileLike
from audio import read_samples
from pauses import recognize_in_pauses
from foundation_kaia.brainbox_utils import SingleModelStorage
from foundation_kaia.marshalling import FileLikeHandler, JSON

DEFAULT_MODEL = 'multilingual'


class GigaAMService(IGigaAM):
    def __init__(self, storage: SingleModelStorage):
        self.storage = storage

    def transcribe(
            self,
            file: FileLike,
            languages: list[str] | None = None,
            expected_words: list[str] | None = None,
            expected_phrases: dict[str, list[str]] | None = None,
            model: str | None = None,
    ) -> JSON:
        recognize = self._recognizer(languages, expected_words, expected_phrases, model)
        return recognize(read_samples(FileLikeHandler.to_bytes(file)))

    def transcribe_stream(
            self,
            audio: Iterable[bytes] | FileLike,
            languages: list[str] | None = None,
            expected_words: list[str] | None = None,
            expected_phrases: dict[str, list[str]] | None = None,
            model: str | None = None,
    ) -> JSON:
        recognize = self._recognizer(languages, expected_words, expected_phrases, model)
        return recognize_in_pauses(FileLikeHandler.to_bytes_iterable(audio), recognize, RunOptions)

    def _recognizer(
            self, languages: list[str] | None, words: list[str] | None, phrases: dict[str, list[str]] | None, model: str | None,
    ) -> Callable[..., list[dict]]:
        recognizer = self.storage.get_model(model or DEFAULT_MODEL)
        return lambda samples, options=None: recognizer.recognize(samples, languages or ['auto'], words or [], phrases or {}, options)
