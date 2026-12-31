import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class IntentClassifier:
    """
    Compares a text with all the utterances at once, not only with the nearest one. Two texts are similar by their meaning,
    the vectors of the sentences, and by the letters of their words.

    Every utterance pulls the texts around it to its intent (kernel ridge regression). A linear model has one rule for all the
    utterances that are not commands, so "Turn off the light" is on the side of "Turn on the light", far from the rest of them.
    """
    VERSION = 2  # of the saved classifiers, which outlive the image. A new one if the fields change, then they are trained again
    NO_INTENT = 'none'  # the intent of the utterances that are not commands
    # How much the scores of the utterances themselves may differ from 1 and -1
    RIDGE = 0.1

    def __init__(self, texts: list[str], embeddings: list[list[float]], intents: list[str]):
        self.letters = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), dtype=np.float32).fit(texts)
        features = self._features(texts, embeddings)
        # Transposed once: at each request, this would take longer than all the rest of `scores`
        self.utterances = features[0].T, features[1].T.tocsr()
        self.intents, self.names = np.array(intents), np.unique(intents).tolist()
        # There is nothing to compare the only intent with, so it has no score
        self.weights = self._train(features) if len(self.names) > 1 else None

    def _train(self, features: tuple) -> np.ndarray:
        """The pull of each utterance to each intent"""
        kernel = self._kernel(features)
        kernel[np.diag_indices_from(kernel)] += self.RIDGE
        targets = np.where(self.intents[:, None] == self.names, 1, -1).astype(np.float32)
        # Of the transposed matrix, which is the same one, no copy is made
        return cho_solve(cho_factor(kernel.T, overwrite_a=True), targets)

    def _features(self, texts: list[str], embeddings: list[list[float]]) -> tuple:
        return normalize(np.array(embeddings, dtype=np.float32)), self.letters.transform(texts)

    def _kernel(self, features: tuple) -> np.ndarray:
        """The similarity of the texts to each utterance, 1 for the same text"""
        (vectors, letters), (known_vectors, known_letters) = features, self.utterances
        kernel = vectors @ known_vectors
        # By parts and in place: of 20 thousand utterances, this is 1.6 GB
        for start in range(0, len(kernel), 1000):
            part = slice(start, start + 1000)
            kernel[part] = np.exp((kernel[part] + (letters[part] @ known_letters).toarray()) / 2 - 1)
        return kernel

    def scores(self, texts: list[str], embeddings: list[list[float]], by_nearest: bool = False) -> list[dict[str, float]]:
        """
        About 1 for the utterances of the intent, about -1 for the others.
        With `by_nearest`, the score of an intent is at least the similarity of the text to the nearest utterance of this intent.
        The utterances that are not commands have little in common, so their score is this similarity alone.
        """
        if self.weights is None:
            return [{} for _ in texts]
        kernel = self._kernel(self._features(texts, embeddings))
        scores = kernel @ self.weights
        if by_nearest:
            similarities = 2 * np.log(kernel) + 1  # from -1, nothing in common, to 1, the same text
            for i, intent in enumerate(self.names):
                nearest = similarities[:, self.intents == intent].max(axis=1)
                scores[:, i] = nearest if intent == self.NO_INTENT else np.maximum(scores[:, i], nearest)
        return [dict(zip(self.names, row)) for row in scores.tolist()]

    def familiarity(self, text: str) -> float:
        pieces = self.letters.build_analyzer()(text)
        return sum(piece in self.letters.vocabulary_ for piece in pieces) / max(len(pieces), 1)
