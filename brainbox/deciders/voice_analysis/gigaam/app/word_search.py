"""
Finds the expected words and phrases in what the recognizer has heard.

The recognizer misspells the names it does not know: Lyudmila comes as "Lumila". In a short phrase it also misspells the words around
them: "Call Lyudmila" comes as "Cool Lumila". So what looks like a part of its text is checked by the sound: the same model tells
how much less probable the text becomes for the same audio with the expected words in the place of this part.
"""
from dataclasses import dataclass
from functools import cache
from math import exp, inf, log
from typing import Sequence
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from spelling import digits, forms, in_words, only_words, sound_spelling, spellings
from transducer import Heard, TextScorer, Transducer

SPACE = '▁'  # always a token of its own
Part = tuple[str, int, int]  # what is said instead of the tokens [start, stop) of the text


@dataclass
class _Guess:
    """An expected word in the text, or an expected phrase instead of the whole text"""
    word: str | None
    phrase: str | None
    start: int  # the place of the word in the text, or of the phrase if it has no word
    stop: int
    said: list[Part]  # the rest of the text is as it was heard
    prior: float


class WordSearch:
    MAX_DISTANCE = 0.5  # something is checked by the sound if at least a half of its letters is in the text
    MORE_WORDS = 3  # the recognizer may split a word: so many more words of the text may stand in its place
    LONGEST_AUDIO = 320  # frames of 40 ms: the search in a longer one would take seconds
    LEAST_CONFIDENCE = 0.01  # among all the words: a word is much more probable among the options of one command, if they are few
    # The logarithm of the odds that something was said: each of its letters in the text speaks for it, the loss of the probability
    # against it, and in a longer list something fits by chance more often
    BY_LETTER, BY_LOSS, PRIOR = 0.6, 0.4, 5.0

    def __init__(self, tokenizer, transducer: Transducer):
        self.tokenizer = tokenizer
        self.transducer = transducer

    def find(self, heard: Heard, words: list[str], phrases: dict[str, list[str]]) -> list[dict] | None:
        """What may have been said, the surest first. See IGigaAM.transcribe"""
        if len(heard.frames) > self.LONGEST_AUDIO:
            return None
        text = _Text(self.tokenizer, heard.text)
        if text.stop == 0:
            return []
        phrases = {phrase: [word for word in of_phrase if only_words(word) != ''] for phrase, of_phrase in phrases.items()}
        words = dict.fromkeys([*words, *(word for of_phrase in phrases.values() for word in of_phrase)])
        words = [word for word in words if only_words(word) != '']
        guesses = [
            guess for guess in (*self._find_words(text, words), *self._find_phrases(text, phrases, len(words)))
            if not any(text.has_other_number(*part) for part in guess.said)
        ]
        found, least = {}, log(self.LEAST_CONFIDENCE / (1 - self.LEAST_CONFIDENCE))
        for guess, evidence in sorted(zip(guesses, self._weigh(heard, text, guesses, least)), key=lambda item: -item[1]):
            if evidence > least and (guess.phrase, guess.word) not in found:
                found[guess.phrase, guess.word] = dict(
                    word=guess.word, phrase=guess.phrase, confidence=1 / (1 + exp(-evidence)), before=text.words(0, guess.start),
                    heard=text.words(guess.start, guess.stop), after=text.words(guess.stop, len(heard.text)),
                )
        return list(found.values())

    def _find_words(self, text: '_Text', words: list[str]) -> list[_Guess]:
        """The words that look like a part of the text. "7" is read aloud only for a word with a number: it is not a misheard "Sven" """
        if len(words) == 0:
            return []
        parts = text.whole_words(self.MORE_WORDS + max(len(word.split()) for word in words))
        heard, with_number, others = [text.words(*part) for part in parts], [], []
        for word in words:
            (with_number if digits(word) else others).append(word)
        alike = [(others[i], k) for i, k in self._alike_pairs(others, heard)]
        for read in zip(zip(*map(in_words, with_number)), zip(*map(in_words, heard))):  # in each of the languages
            alike += [(with_number[i], k) for i, k in self._alike_pairs(*read)]
        prior = self.PRIOR - log(len(words))
        return [_Guess(word, None, *parts[k], [(word, *parts[k])], prior) for word, k in dict.fromkeys(alike)]

    def _alike_pairs(self, words: Sequence[str], heard: Sequence[str]) -> np.ndarray:
        distances = process.cdist(words, heard, scorer=Levenshtein.normalized_distance, processor=sound_spelling)
        return np.argwhere(distances <= self.MAX_DISTANCE)

    def _find_phrases(self, text: '_Text', phrases: dict[str, list[str]], words_count: int) -> list[_Guess]:
        """
        The phrases that look like the whole text. The words around the expected one are one more piece of evidence, and only by
        their difference from the text: the same words were heard anyway. Without a difference, the phrase is already in the text.
        """
        guesses = []
        for phrase, words in phrases.items():
            before, has_word, after = phrase.partition('*')
            before, after = only_words(before), only_words(after)
            prior = self.PRIOR - log(len(phrases))
            if not has_word:
                around = text.difference(before, 0, text.stop)
                if around and self._is_alike(before, text.sound(0, text.stop)):
                    guesses.append(_Guess(None, phrase, 0, text.stop, around, prior))
                continue
            words = [word for word in words if self._is_alike(f'{before} {word} {after}', text.sound(0, text.stop))]
            for word, (start, stop) in zip(words, text.places(before, words, after)):
                around = text.difference(before, 0, start), text.difference(after, stop, text.stop)
                if None in around or not self._is_alike(word, text.sound(start, stop)):
                    continue
                around = [*around[0], *around[1]]
                if around or text.is_inside_word(start) or text.is_inside_word(stop):
                    prior_of_both = self.PRIOR - log(words_count) + (prior if around else 0)
                    guesses.append(_Guess(word, phrase, start, stop, [(word, start, stop), *around], prior_of_both))
        return guesses

    def _is_alike(self, said: str, sound: str) -> bool:
        return Levenshtein.normalized_distance(sound_spelling(said), sound) <= self.MAX_DISTANCE

    def _weigh(self, heard: Heard, text: '_Text', guesses: list[_Guess], least: float) -> list[float]:
        """The logarithm of the odds of each guess. If it is less than `least`, it may be minus infinity"""
        spelled = {part: self._spell(text, *part) for guess in guesses for part in guess.said}
        letters = {part: max((count for count, _ in by_tokens.values()), default=0) for part, by_tokens in spelled.items()}
        greatest_loss = dict.fromkeys(spelled, 0.0)
        for guess in guesses:
            without_loss = guess.prior + self.BY_LETTER * sum(letters[part] for part in guess.said)
            for part in guess.said:
                greatest_loss[part] = max(greatest_loss[part], (without_loss - least) / self.BY_LOSS)

        losses, weights = self._losses(heard, spelled, greatest_loss), {}
        for part, by_tokens in spelled.items():
            weights[part] = max(
                (self.BY_LETTER * count - self.BY_LOSS * losses[part, tokens] for tokens, (count, _) in by_tokens.items()), default=-inf,
            )
        return [guess.prior + sum(weights[part] for part in guess.said) for guess in guesses]

    def _losses(
            self, heard: Heard, spelled: dict[Part, dict[tuple[int, ...], tuple[float, bool]]], greatest: dict[Part, float]
    ) -> dict[tuple[Part, tuple[int, ...]], float]:
        """
        The loss of the probability of the text with each of the spellings. If a word sounds the same as the text, it is only another
        way to write what was heard, and its loss says nothing against it. But if there are both "Karl" and "Carl", the one that is
        more like the text is surer.
        """
        candidates = [(part, tokens) for part, by_tokens in spelled.items() for tokens in by_tokens]
        if len(candidates) == 0:
            return {}
        scorer = TextScorer(self.transducer, heard, [tokens for _, tokens in candidates])
        same_sound = {(part, tokens) for part, tokens in candidates if spelled[part][tokens][1]}
        losses = dict(zip(candidates, scorer.losses([
            (tokens, *part[1:], inf if (part, tokens) in same_sound else greatest[part]) for part, tokens in candidates
        ])))
        of_word, of_place = {}, {}  # the least losses of what sounds the same
        for part, tokens in same_sound:
            of_word[part] = min(losses[part, tokens], of_word.get(part, inf))
            of_place[part[1:]] = min(losses[part, tokens], of_place.get(part[1:], inf))
        return losses | {(part, tokens): of_word[part] - of_place[part[1:]] for part, tokens in same_sound}

    def _spell(self, text: '_Text', said: str, start: int, stop: int) -> dict[tuple[int, ...], tuple[float, bool]]:
        """
        The tokens of all the forms and spellings, each with the number of its letters that are in the text, and whether it sounds
        the same
        """
        result, heard = {}, text.words(start, stop)
        for form in forms(said, heard):
            similarity, letters = max(
                (Levenshtein.normalized_similarity(*both, processor=sound_spelling), sum(map(str.isalnum, both[0])))
                for both in (zip(in_words(form), in_words(heard)) if digits(said) else [(form, heard)])
            )
            for spelling in spellings(form):
                tokens = (*[self.tokenizer.piece_to_id(SPACE)] * text.needs_space(start), *self.tokenizer.encode(spelling))
                if self.tokenizer.unk_id() not in tokens:
                    result[tokens] = max(result.get(tokens, (0, False)), (similarity * letters, similarity == 1))
        return result


class _Text:
    """The text that was heard, by its tokens"""
    def __init__(self, tokenizer, tokens: list[int]):
        self.words = cache(lambda start, stop: only_words(tokenizer.decode(tokens[start:stop])))
        self.sound = cache(lambda start, stop: sound_spelling(self.words(start, stop)))
        self.pieces = [tokenizer.id_to_piece(token) for token in tokens]
        for i in range(1, len(tokens) - 1):
            beside = self.pieces[i - 1] + self.pieces[i + 1]
            if self.pieces[i] in ('.', ',', ':') and beside.isdigit() or self.pieces[i] == "'" and beside.isalnum():
                self.pieces[i] = '0'  # `2.5` is one word, and so is `don't`
        self.stop = max((i + 1 for i, piece in enumerate(self.pieces) if piece.isalnum()), default=0)  # without the last punctuation

    def is_inside_word(self, i: int) -> bool:
        return 0 < i < len(self.pieces) and self.pieces[i - 1].isalnum() and self.pieces[i].isalnum()

    def needs_space(self, i: int) -> bool:
        """Whether a word that begins here begins with a space"""
        return i > 0 and (self.pieces[i - 1].isalnum() or i < len(self.pieces) and self.pieces[i] == SPACE)

    def whole_words(self, most: int) -> list[tuple[int, int]]:
        """Each part of the text of up to so many words, as its first token and the next one after it"""
        begins = [
            i for i, piece in enumerate(self.pieces)
            if piece == SPACE or piece.isalnum() and (i == 0 or self.pieces[i - 1] != SPACE and not self.pieces[i - 1].isalnum())
        ]
        ends = [i + 1 for i, piece in enumerate(self.pieces) if piece.isalnum() and not self.is_inside_word(i + 1)]
        return [(begin, end) for begin in begins for end in [end for end in ends if end > begin][:most]]

    def places(self, before: str, words: list[str], after: str) -> list[tuple[int, int]]:
        """
        For each word, its place in the text if the text is cut to be the most like the phrase with this word.
        A cut may be inside a word: the recognizer glues short words together
        """
        if len(words) == 0:
            return []
        cuts = [i for i, piece in enumerate(self.pieces[:self.stop]) if piece == SPACE or piece.isalnum()] + [self.stop]
        places = [(start, stop) for start in (cuts if before else [0]) for stop in (cuts if after else [self.stop]) if start < stop]
        before, after = sound_spelling(before), sound_spelling(after)
        around = [
            Levenshtein.distance(before, self.sound(0, start)) + Levenshtein.distance(after, self.sound(stop, self.stop))
            for start, stop in places
        ]
        both = [self.sound(*place) for place in places], [sound_spelling(word) for word in words]
        distances = process.cdist(*both, scorer=Levenshtein.distance) + np.array(around)[:, None]
        return [places[i] for i in distances.argmin(axis=0)]

    def difference(self, said: str, start: int, stop: int) -> list[Part] | None:
        """
        What is said instead of which tokens, if `said` stands in this place: without the first and the last words that sound the same.
        None if a word that was heard would be left out: the model drops words easily, and "do not call" is not "call". And if words
        would be added where nothing was heard: a name alone is not "Call" with this name
        """
        said, begins = said.split(), [start, *(i for i in range(start + 1, stop) if self.pieces[i] == SPACE), stop]
        heard = [(begin, self.sound(begin, end)) for begin, end in zip(begins, begins[1:]) if self.words(begin, end) != '']
        if len(heard) > len(said):
            return None
        first = last = 0
        while first < len(heard) and heard[first][1] == sound_spelling(said[first]):
            first += 1
        while last < len(heard) - first and heard[-1 - last][1] == sound_spelling(said[-1 - last]):
            last += 1
        if first + last == len(said):
            return []
        if first + last == len(heard):
            return None
        begins = [begin for begin, _ in heard] + [stop]
        return [(' '.join(said[first:len(said) - last]), begins[first], begins[len(heard) - last])]

    def has_other_number(self, word: str, start: int, stop: int) -> bool:
        """`lamp 1` is not a misheard `lamp 2`, and not the `lamp` of `lamp 2`"""
        expected = digits(word)
        if len(expected) == 0:
            return False
        beside = self.words(0, start).split()[-1:] + self.words(stop, len(self.pieces)).split()[:1]
        said = digits(self.words(start, stop)) or digits(' '.join(beside))
        return len(said) > 0 and said != expected
