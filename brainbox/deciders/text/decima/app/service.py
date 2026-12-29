from interface import IDecima
from foundation_kaia.brainbox_utils import SingleModelStorage
from foundation_kaia.marshalling import JSON

DEFAULT_MODEL = 'base'


class DecimaService(IDecima):
    def __init__(self, storage: SingleModelStorage):
        self.storage = storage

    def decide(self, text: str, question: str, answers: list[str], model: str | None = None) -> JSON:
        return self.storage.get_model(model or DEFAULT_MODEL).decide(text, question, answers)
