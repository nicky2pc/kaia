"""
Finds the expected words in what the recognizer has heard.

The recognizer misspells the names it does not know: Lyudmila comes as "Lumila". The words that look like a part of its text
are checked by the sound: the same model tells how much less probable the text becomes for the same audio with the word
in the place of this part.
"""
import re
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from spelling import forms, only_words, sound_spelling, spellings
from transducer import TextScorer, Transducer


class WordSearch:
    MAX_DISTANCE = 0.5  # a word is checked by the sound if at least a half of its letters is in the text
    MORE_WORDS = 3  # the recognizer may split a word: so many more words of the text may stand in its place
    LONGEST_AUDIO = 160  # frames of 80 ms: a longer one is not a command, and the search in it would take seconds
    LEAST_CONFIDENCE = 0.01  # among all the words: a word is much more probable among the options of one command, if they are few
    # The logarithm of the odds that a word was said: each of its letters in the text speaks for it, the loss of the probability
    # against it, and in a longer list some word fits by chance more often. Fitted on natural speech with rare words
    BY_LETTER, BY_LOSS, PRIOR = 0.6, 0.4, 5.0

    def __init__(self, tokenizer, transducer: Transducer):
        self.tokenizer = tokenizer
        self.transducer = transducer

    def find(self, frames: np.ndarray, words: list[str]) -> list[dict]:
        """The words that may have been said, the surest first, by the frames of the encoder. See INemotron.transcribe"""
        frames, words = frames.reshape(-1, len(self.transducer.head[0])), [word for word in dict.fromkeys(words) if only_words(word) != '']
        if len(words) == 0 or len(frames) > self.LONGEST_AUDIO:
            return []
        heard = self.transducer.recognize(frames)
        candidates, letters = [], []
        for word, start, stop in self._near_words(heard.text, words):
            part = self._decode(heard.text[start:stop])
            for form in forms(word, part):
                similarity = 1 - Levenshtein.normalized_distance(sound_spelling(form), sound_spelling(part))
                for spelling in spellings(form):
                    candidates.append((word, start, stop, self.tokenizer.encode(spelling)))
                    letters.append(similarity * sum(c.isalnum() for c in form))
        if len(candidates) == 0:
            return []

        least = np.log(self.LEAST_CONFIDENCE / (1 - self.LEAST_CONFIDENCE))
        without_loss = self.BY_LETTER * np.array(letters) + self.PRIOR - np.log(len(words))
        scorer = TextScorer(self.transducer, heard, [tokens for *_, tokens in candidates])
        losses = scorer.losses([
            (tokens, start, stop, greatest) for (_, start, stop, tokens), greatest in zip(candidates, (without_loss - least) / self.BY_LOSS)
        ])
        evidence = without_loss - self.BY_LOSS * np.array(losses)

        found = {}
        for i in np.argsort(-evidence, kind='stable'):
            word, start, stop, _ = candidates[i]
            if evidence[i] > least and word not in found:
                found[word] = dict(
                    word=word, confidence=float(1 / (1 + np.exp(-evidence[i]))), heard=self._decode(heard.text[start:stop]),
                    before=self._decode(heard.text[:start]), after=self._decode(heard.text[stop:]),
                )
        return list(found.values())

    def _decode(self, tokens: list[int]) -> str:
        """The words without the punctuation. The tags, as `<en-US>`, are not a part of the text"""
        return only_words(self.tokenizer.decode([token for token in tokens if not self.tokenizer.id_to_piece(token).startswith('<')]))

    def _near_words(self, text: list[int], words: list[str]) -> list[tuple[str, int, int]]:
        """The words that look like a part of the text, with the first and the next token of this part"""
        longest = self.MORE_WORDS + max(len(word.split()) for word in words)
        parts = _parts([self.tokenizer.id_to_piece(token) for token in text], longest)
        if len(parts) == 0:
            return []
        written = [self._decode(text[start:stop]) for start, stop in parts]
        beside = [' '.join(self._decode(text[:start]).split()[-1:] + self._decode(text[stop:]).split()[:1]) for start, stop in parts]
        distances = process.cdist(
            [sound_spelling(part) for part in written], [sound_spelling(word) for word in words], scorer=Levenshtein.normalized_distance)
        return [
            (words[i], *parts[k]) for k, i in np.argwhere(distances <= self.MAX_DISTANCE) if not _other_number(written[k], beside[k], words[i])
        ]


def _parts(pieces: list[str], longest: int) -> list[tuple[int, int]]:
    """The first and the next token of each part of the text, up to so many whole words"""
    for i in range(1, len(pieces) - 1):
        if pieces[i] in ('.', ',', ':') and pieces[i - 1][-1:].isdigit() and pieces[i + 1][:1].isdigit():
            pieces[i] = '0'  # `2.5` is one word
    begins = [
        i for i, piece in enumerate(pieces)
        if piece.startswith('▁') or piece[:1].isalnum() and (i == 0 or not pieces[i - 1][-1:].isalnum() and pieces[i - 1] != '▁')
    ]
    ends = [i + 1 for i, piece in enumerate(pieces) if piece[-1:].isalnum() and (i + 1 == len(pieces) or not pieces[i + 1][:1].isalnum())]
    return [(begin, end) for begin in begins for end in [end for end in ends if end > begin][:longest]]


def _other_number(heard: str, beside: str, word: str) -> bool:
    """`lamp 1` is not a misheard `lamp 2`, and not the `lamp` of `lamp 2`: `beside` are the words before and after `heard`"""
    said, expected = re.findall(r'\d', heard) or re.findall(r'\d', beside), re.findall(r'\d', word)
    return len(said) > 0 and len(expected) > 0 and said != expected
