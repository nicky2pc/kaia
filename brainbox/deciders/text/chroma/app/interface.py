from foundation_kaia.marshalling import service
from foundation_kaia.brainbox_utils import brainbox_endpoint


@service
class IChroma:
    @brainbox_endpoint
    def train(self, utterances: list[dict], collection_name: str|None = None) -> None:
        ...

    @brainbox_endpoint
    def export_collection(self, collection_name: str|None = None) -> list[dict]:
        ...

    @brainbox_endpoint
    def import_collection(self, records: list[dict], collection_name: str|None = None) -> None:
        ...

    @brainbox_endpoint
    def find_neighbors(self, text: str, k: int = 5, collection_name: str|None = None) -> list[dict]:
        ...

    @brainbox_endpoint
    def classify(self, texts: list[str], collection_name: str|None = None, by_nearest: bool = False) -> list[dict[str, float]]:
        """The score of each intent of the collection for each text: above 0 if the text is rather of this intent than of the others.
        The utterances that are not commands must have the intent `none`, see IntentClassifier.

        With `by_nearest`, one very similar utterance is also enough for a high score. It is for a collection where every utterance is
        a wording of its own: "give me the recipe for dish" may be the only one of its intent with the word "recipe"."""
        ...

    @brainbox_endpoint
    def familiarity(self, texts: list[str], collection_name: str|None = None) -> list[float]:
        """The share of the pieces of the words, 3-5 letters each, that the utterances of the collection have. It is about 0.8 for the
        phrases in their languages, and about 0.5 for the same phrases in the letters of another language: "Ай вона спик ту Анна"."""
        ...

    @brainbox_endpoint
    def get_vector(self, text: str) -> list[float]:
        ...
