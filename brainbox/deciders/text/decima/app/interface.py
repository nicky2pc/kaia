from foundation_kaia.marshalling import service, JSON
from foundation_kaia.brainbox_utils import brainbox_endpoint


@service
class IDecima:
    @brainbox_endpoint
    def decide(self, text: str, question: str, answers: list[str], model: str | None = None) -> JSON:
        """
        Chooses the answer to a question about a text, which may be in another language: "Schalte das Licht aus",
        "Does the user want to turn on the light?", `['yes', 'no']`. The answer is a dict with the probability of each of the `answers`.
        """
        ...
