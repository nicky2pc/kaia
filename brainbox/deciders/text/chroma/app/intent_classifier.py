import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize


class IntentClassifier:
    """
    Compares a text with all the utterances of each intent at once, not only with the nearest one, by what these utterances have
    in common and the others do not. A text is described by its meaning, the vector of the sentence, and by the letters of its words.

    Each intent has a linear model of its own. The utterances of all the other intents have the same total weight in it, however many
    intents there are, and so do the utterances that are not commands. Otherwise, the more commands an assistant had, the more
    of other phrases it would take for them.
    """
    NO_INTENT = 'none'  # the intent of the utterances that are not commands
    # The total weights of the utterances, if those of the intent itself weigh 1
    NO_INTENT_WEIGHT = 1
    OTHER_INTENTS_WEIGHT = 3

    def __init__(self, texts: list[str], embeddings: list[list[float]], intents: list[str]):
        self.letters = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)).fit(texts)
        features, intents = self._features(texts, embeddings), np.array(intents)
        names = np.unique(intents).tolist()
        self.utterances, self.intents = features.astype(np.float32), intents
        # There is nothing to compare the only intent with, so it has no score
        self.models = {intent: self._train(features, intents, intent) for intent in names} if len(names) > 1 else {}

    def _features(self, texts: list[str], embeddings: list[list[float]]):
        return hstack([csr_matrix(normalize(embeddings)), self.letters.transform(texts)]).tocsr()

    def _train(self, features, intents: np.ndarray, intent: str) -> Ridge:
        own, weights = intents == intent, np.zeros(len(intents))
        no_intent = (intents == self.NO_INTENT) & ~own
        for group, weight in ((own, 1), (no_intent, self.NO_INTENT_WEIGHT), (~own & ~no_intent, self.OTHER_INTENTS_WEIGHT)):
            weights[group] = weight / max(group.sum(), 1)
        weights *= len(weights) / weights.sum()
        return Ridge(solver='sparse_cg', tol=1e-3).fit(features, np.where(own, 1, -1), sample_weight=weights)

    def scores(self, texts: list[str], embeddings: list[list[float]], by_nearest: bool = False) -> list[dict[str, float]]:
        """
        With `by_nearest`, the score of an intent is at least the similarity of the text to the nearest utterance of this intent.
        The utterances that are not commands have little in common, so their score is this similarity alone.
        """
        features = self._features(texts, embeddings)
        by_intent = {intent: model.predict(features) for intent, model in self.models.items()}
        if by_nearest:
            # From -1, nothing in common, to 1, the same text: these are also the targets of the models
            similarities = (features @ self.utterances.T).toarray() - 1
            for intent, scores in by_intent.items():
                nearest = similarities[:, self.intents == intent].max(axis=1)
                by_intent[intent] = nearest if intent == self.NO_INTENT else np.maximum(scores, nearest)
        return [{intent: float(scores[i]) for intent, scores in by_intent.items()} for i in range(len(texts))]
