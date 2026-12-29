from interface import IGigaAM, FileLike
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
        recognizer = self.storage.get_model(model or DEFAULT_MODEL)
        return recognizer.recognize(FileLikeHandler.to_bytes(file), languages or ['auto'], expected_words or [], expected_phrases or {})
