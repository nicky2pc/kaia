import sys
import time
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
import numpy as np
import soundfile
from rapidfuzz.distance import Levenshtein
import brainbox

sys.path.insert(0, str(Path(brainbox.__file__).parent/'deciders'/'voice_analysis'/'gigaam'/'app'))
from audio import LONGEST_PART, MELS, PAUSE, SAMPLE_RATE, WINDOW, last_sound, log_mel, read_samples, split  # noqa: E402
from pauses import DOUBTFUL_SOUND, LONGEST_RECORDING, SPEECH, recognize_in_pauses  # noqa: E402
from spelling import (  # noqa: E402
    forms, has_foreign_letters, in_words, only_words, sound_spelling, spellings, to_other_script, with_digits,
)
from transducer import Heard, TextScorer, Transducer  # noqa: E402
from word_search import WordSearch  # noqa: E402


def as_it_is(size: int) -> tuple[np.ndarray, np.ndarray]:
    """A layer of the encoder that does nothing"""
    return np.eye(size), np.zeros(size)


def random_transducer(rng: np.random.Generator, tokens: int, with_memory: bool) -> Transducer:
    size, joint = 6, 8
    from_input, from_state, bias = rng.normal(size=(size, 4 * size)), rng.normal(size=(size, 4 * size)), rng.normal(size=4 * size)
    if not with_memory:
        # The output depends only on the last token: the state is not used, and the forget gate is shut
        from_state[:] = 0
        from_input[:, size:2 * size], bias[size:2 * size] = 0, -60
    return Transducer(
        as_it_is(joint), rng.normal(size=(tokens + 1, size)), (from_input, from_state, bias),
        (rng.normal(size=(size, joint)), rng.normal(size=joint)), (rng.normal(size=(joint, tokens + 1)), rng.normal(size=tokens + 1)),
    )


def log_probabilities(model: Transducer, frame: np.ndarray, out: np.ndarray) -> np.ndarray:
    p = np.maximum(frame + out, 0) @ model.head[0] + model.head[1]
    return p - np.logaddexp.reduce(p)


def log_probability(model: Transducer, frames: np.ndarray, tokens: list[int]) -> float:
    """The forward algorithm of RNNT as it is defined, over all the frames and the whole vocabulary"""
    out, state = model.start()
    outs = [out[0]]
    for token in tokens:
        out, state = model.predict([token], state)
        outs.append(out[0])
    alpha = np.full((len(frames) + 1, len(tokens) + 1), -np.inf)
    alpha[0, 0] = 0
    for t, frame in enumerate(frames):
        for u, out in enumerate(outs):
            p = log_probabilities(model, frame, out)
            alpha[t + 1, u] = np.logaddexp(alpha[t + 1, u], alpha[t, u] + p[model.blank])
            if u < len(tokens):
                alpha[t, u + 1] = np.logaddexp(alpha[t, u + 1], alpha[t, u] + p[tokens[u]])
    return alpha[-1, -1]


class AudioTestCase(TestCase):
    def tone(self, seconds: float, frequency: float = 1000, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        return np.sin(2 * np.pi * frequency * np.arange(int(seconds * sample_rate)) / sample_rate).astype(np.float32) / 2

    def test_other_sample_rate_and_channels(self):
        file = BytesIO()
        soundfile.write(file, np.stack([self.tone(1, sample_rate=44100), np.zeros(44100)], axis=1), 44100, format='WAV')
        np.testing.assert_allclose(self.tone(1) / 2, read_samples(file.getvalue()), atol=0.01)

    def test_recording_that_is_not_finished(self):
        """The page writes the header first, without the length"""
        file = BytesIO()
        soundfile.write(file, self.tone(1), SAMPLE_RATE, format='WAV', subtype='PCM_16')
        finished = file.getvalue()
        unfinished = finished[:4] + bytes(4) + finished[8:40] + bytes(4) + finished[44:]
        for length, samples in ((44, 0), (45, 0), (44 + 2 * 100, 100), (len(finished), SAMPLE_RATE)):
            for audio in (finished, unfinished):
                np.testing.assert_allclose(self.tone(1)[:samples], read_samples(audio[:length]), atol=1e-4)

    def test_last_sound(self):
        noise = np.random.default_rng(0).normal(0, 0.005, 3 * SAMPLE_RATE).astype(np.float32)
        speech = np.pad(self.tone(1), (SAMPLE_RATE, SAMPLE_RATE))
        click = np.zeros(3 * SAMPLE_RATE)
        click[SAMPLE_RATE // 2:][:3 * WINDOW] = 1
        for samples, seconds in (
            (np.zeros(0), 0), (np.zeros(10), 0), (np.zeros(SAMPLE_RATE), 0), (noise, 0), (speech, 2), (speech + noise, 2),
            (speech / 10_000, 2), (speech[:SAMPLE_RATE * 3 // 2], 1.5), (speech / 20 + click, 2),
        ):
            for loudness in (SPEECH, DOUBTFUL_SOUND):
                self.assertAlmostEqual(seconds, last_sound(samples, *loudness) / SAMPLE_RATE, delta=0.03)
        self.assertEqual(0, last_sound(speech / 50 + noise, *SPEECH))
        self.assertAlmostEqual(2, last_sound(speech / 50 + noise, *DOUBTFUL_SOUND) / SAMPLE_RATE, delta=0.03)

    def test_mel_energies(self):
        """One window, by the definition"""
        samples, n = np.random.default_rng(0).normal(size=WINDOW), np.arange(WINDOW)
        top = 2595 * np.log10(1 + SAMPLE_RATE / 2 / 700)
        low, middle, high = (700 * (10 ** ((np.arange(MELS) + i) * top / (MELS + 1) / 2595) - 1) for i in range(3))
        expected = np.zeros(MELS)
        for k in range(WINDOW // 2 + 1):
            power = abs(np.sum(samples * (1 - np.cos(2 * np.pi * n / WINDOW)) / 2 * np.exp(-2j * np.pi * k * n / WINDOW))) ** 2
            frequency = k * SAMPLE_RATE / WINDOW
            expected += power * np.clip(np.minimum((frequency - low) / (middle - low), (high - frequency) / (high - middle)), 0, None)
        np.testing.assert_allclose(np.log(expected), log_mel(samples)[:, 0], atol=1e-3)

    def test_shorter_than_a_window(self):
        for length in (0, 1, 100):
            self.assertEqual((MELS, 1), log_mel(np.zeros(length)).shape)

    def test_long_recording_is_cut_in_the_pauses(self):
        longest = LONGEST_PART / SAMPLE_RATE
        samples = np.random.default_rng(0).normal(0, 0.1, int(2.5 * LONGEST_PART)).astype(np.float32)
        for pause, loudness in ((0.2, 0.001), (0.7, 0.001), (0.9, 0.01), (1.5, 0.001)):  # the first one is too early
            begin = int(pause * LONGEST_PART)
            samples[begin:begin + PAUSE] *= loudness
        parts = split(samples)
        np.testing.assert_array_equal(samples, np.concatenate(parts))
        ends = np.cumsum([len(part) for part in parts]) / SAMPLE_RATE
        np.testing.assert_allclose(np.array([0.7, 1.5]) * longest + 0.1, ends[:2], atol=0.01)
        self.assertTrue(all(len(part) <= LONGEST_PART for part in parts))

    def test_short_recording_is_not_cut(self):
        for length in (0, LONGEST_PART):
            self.assertEqual([length], [len(part) for part in split(np.zeros(length))])


class PausesTestCase(TestCase):
    def setUp(self):
        self.begun, self.finished = [], []  # the seconds of each recognized part

    def recognize(self, chunks, takes: float = 0) -> str:
        def recognize(samples: np.ndarray, options: SimpleNamespace) -> str:
            seconds, end = round(len(samples) / SAMPLE_RATE, 1), time.time() + takes
            self.assertEqual(len(self.begun), len(self.finished))  # one at a time
            self.begun.append(seconds)
            while time.time() < end and not options.terminate:
                time.sleep(0.001)
            self.finished.append('stopped' if options.terminate else seconds)
            return f'{self.finished[-1]} seconds'

        return recognize_in_pauses(chunks, recognize, lambda: SimpleNamespace(terminate=False))

    def chunks(self, *seconds: float, wait: float = 0.01, last: float = 0.1, noise: float = 0):
        """
        The speech and the pauses in turn, by 0.1 second, as the page sends them: the header is a chunk too.
        `last` is how loud the last speech is
        """
        levels = [0 if i % 2 else 0.1 if i < (len(seconds) - 1) // 2 * 2 else last for i in range(len(seconds))]
        samples = np.concatenate([np.full(round(length * SAMPLE_RATE), level) for length, level in zip(seconds, levels)])
        samples += np.random.default_rng(0).normal(0, noise, len(samples))
        file = BytesIO()
        soundfile.write(file, samples, SAMPLE_RATE, format='WAV', subtype='PCM_16')
        audio, step = file.getvalue(), SAMPLE_RATE // 10 * 2
        for chunk in (audio[:44], *(audio[i:i + step] for i in range(44, len(audio), step))):
            time.sleep(wait)
            yield chunk

    def test_answer_of_the_pause(self):
        for takes in (0, 0.2):  # the second one is not ready when the recording ends
            self.setUp()
            self.assertEqual('1.2 seconds', self.recognize(self.chunks(1, 0.9), takes))
            self.assertEqual([1.2], self.finished)

    def test_speech_goes_on(self):
        self.assertEqual('2.7 seconds', self.recognize(self.chunks(1, 0.5, 1, 0.9)))
        self.assertEqual([1.2, 2.7], self.finished)

    def test_quiet_end_in_a_noise(self):
        self.assertEqual('1.8 seconds', self.recognize(self.chunks(1, 0.5, 0.1, 0.2, noise=0.02)))
        self.assertEqual('3.0 seconds', self.recognize(self.chunks(1, 0.5, 0.6, 0.9, noise=0.02, last=0.04)))
        self.assertEqual([1.2, 1.8, 1.2, 3.0], self.finished)

    def test_useless_recognition_is_stopped(self):
        self.assertEqual('2.4 seconds', self.recognize(self.chunks(1, 0.3, 0.9, 0.9), 0.3))
        self.assertEqual(([1.2, 2.4], ['stopped', 2.4]), (self.begun, self.finished))
        self.setUp()
        self.assertEqual('1.8 seconds', self.recognize(self.chunks(1, 0.3, 0.5), 0.3))
        self.assertEqual(([1.2, 1.8], ['stopped', 1.8]), (self.begun, self.finished))

    def test_no_pause_at_the_end(self):
        for seconds in ((1,), (1, 0.1)):
            self.setUp()
            self.assertEqual(f'{sum(seconds):.1f} seconds', self.recognize(self.chunks(*seconds)))
            self.assertEqual(1, len(self.finished))

    def test_silence(self):
        for seconds in ((0,), (0, 1)):
            self.setUp()
            self.recognize(self.chunks(*seconds))
            self.assertEqual([seconds[-1]], self.finished)

    def test_long_recording_is_recognized_when_it_ends(self):
        longest = LONGEST_RECORDING / SAMPLE_RATE
        self.assertEqual(f'{longest + 2} seconds', self.recognize(self.chunks(longest + 1, 1, wait=0)))
        self.assertEqual([longest + 2], self.finished)

    def test_errors(self):
        def broken_chunks():
            yield from self.chunks(1, 0.9)
            raise IOError('The recording was deleted')

        with self.assertRaisesRegex(IOError, 'The recording was deleted'):
            self.recognize(broken_chunks())
        with self.assertRaises(ZeroDivisionError):
            recognize_in_pauses(self.chunks(1, 0.9), lambda samples, options: 1 / 0, SimpleNamespace)


class TransducerTestCase(TestCase):
    def test_predictor(self):
        """The LSTM as PyTorch defines it, and the layer after it"""
        rng, size = np.random.default_rng(0), 3
        model, sigmoid = random_transducer(rng, 4, with_memory=True), lambda x: 1 / (1 + np.exp(-x))
        from_input, from_state, bias = model.lstm
        size = len(from_input)
        (out, state), h, c = model.start(), np.zeros(size), np.zeros(size)
        for token in (4, 0, 3, 3):  # it starts with the blank, the last token
            gates = from_input.T @ model.embedding[token] + from_state.T @ h + bias
            c = sigmoid(gates[size:2 * size]) * c + sigmoid(gates[:size]) * np.tanh(gates[2 * size:3 * size])
            h = sigmoid(gates[3 * size:]) * np.tanh(c)
            if token != 4:
                out, state = model.predict([token], state)
            np.testing.assert_allclose(model.predictor[0].T @ h + model.predictor[1], out[0])

    def test_recognition(self):
        for seed in range(10):
            rng = np.random.default_rng(seed)
            model, encoded = random_transducer(rng, 5, with_memory=True), rng.normal(size=(20, 4))
            model.encoder = rng.normal(size=(4, 8), scale=1.5), rng.normal(size=8)
            (out, state), text, steps = model.start(), [], []
            for frame in encoded @ model.encoder[0] + model.encoder[1]:
                said = 0
                while said < 10:
                    steps.append(log_probabilities(model, frame, out[0]))
                    token = int(steps[-1].argmax())
                    if token == model.blank:
                        break
                    text.append(token)
                    said += 1
                    out, state = model.predict([token], state)
            heard = model.recognize(encoded)
            self.assertEqual(text, heard.text)
            np.testing.assert_allclose(np.max(steps, axis=0), heard.likely, atol=1e-4)

    def test_forbidden_tokens(self):
        """As if the model did not know them"""
        for seed in range(10):
            rng = np.random.default_rng(seed)
            model, encoded, forbidden = random_transducer(rng, 5, with_memory=True), rng.normal(size=(4, 4), scale=2), [1, 3]
            model.encoder = rng.normal(size=(4, 8), scale=1.5), rng.normal(size=8)
            without = replace(model, head=(model.head[0], np.where(np.isin(np.arange(6), forbidden), -1e9, model.head[1])))
            heard, expected = model.recognize(encoded, forbidden), without.recognize(encoded)
            self.assertEqual(expected.text, heard.text)
            np.testing.assert_allclose(np.delete(expected.likely, forbidden), np.delete(heard.likely, forbidden), atol=1e-4)
            self.assertAlmostEqual(log_probability(without, heard.frames, heard.text), TextScorer(model, heard, []).log_probability, 3)

    def test_several_tokens_in_a_frame(self):
        """The model of `letters_search` forgets all but the last token, so it would say the same two for ever"""
        a, b = Letters().encode('ab')
        frames = np.zeros((1, len(Letters.PIECES)), np.float32)
        frames[0, [a, b]] = 10, 9
        self.assertEqual([a, b] * 5, letters_search().transducer.recognize(frames).text)


class ScoreTestCase(TestCase):
    """The fast losses against the definition, on small random models"""
    TOKENS = 12

    def cases(self, with_memory: bool, seeds: int = 25):
        """A text and words for the places in it; the last ones stand at its end"""
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            model = random_transducer(rng, self.TOKENS, with_memory)
            frames = rng.normal(size=(rng.integers(2, 14), 8), scale=1.5).astype(np.float32)
            some = lambda longest: [int(token) for token in rng.integers(0, self.TOKENS, rng.integers(1, longest))]
            text, words = some(7), []
            for at_the_end in (False, False, False, True, True):
                start = int(rng.integers(0, len(text)))
                words.append((some(5), start, len(text) if at_the_end else int(rng.integers(start, len(text) + 1))))
            steps = [model.start()]
            for token in text:
                steps.append(model.predict([token], steps[-1][1]))
            scorer = TextScorer(model, Heard(frames, text, steps, np.zeros(self.TOKENS + 1)), [word for word, _, _ in words])
            self.assertAlmostEqual(log_probability(model, frames, text), scorer.log_probability, 3)
            yield scorer, words, [
                scorer.log_probability - log_probability(model, frames, text[:start] + word + text[stop:]) for word, start, stop in words
            ]

    def test_words_at_the_end(self):
        for scorer, words, expected in self.cases(with_memory=True):
            np.testing.assert_allclose(scorer.losses([(*word, np.inf) for word in words])[-2:], expected[-2:], atol=1e-3)

    def test_words_in_the_text(self):
        """After the word and the next token, the predictor goes on as without the word, so it is exact only without a memory"""
        for scorer, words, expected in self.cases(with_memory=False):
            np.testing.assert_allclose(scorer.losses([(*word, np.inf) for word in words]), expected, atol=1e-3)

    def test_improbable_words_are_given_up(self):
        given_up = 0
        for scorer, words, _ in self.cases(with_memory=True):
            expected = scorer.losses([(*word, np.inf) for word in words])
            for loss, exact in zip(scorer.losses([(*word, 2) for word in words]), expected):
                if exact <= 2:
                    self.assertAlmostEqual(exact, loss, 3)
                else:
                    self.assertGreater(loss, 2)
                    given_up += loss == np.inf
            limited = [(*word, loss + 0.01) for word, loss in zip(words, expected)]
            np.testing.assert_allclose(scorer.losses(limited), expected, atol=1e-3)
        self.assertGreater(given_up, 0)

    def test_words_with_the_same_beginning(self):
        """A word is not given up because of the limits of the others"""
        for scorer, words, _ in self.cases(with_memory=True, seeds=5):
            word, start, stop = words[0]
            both = word, [*word, 0]
            exact = scorer.losses([(tokens, start, stop, np.inf) for tokens in both])
            for limits in ((np.inf, -100), (-100, np.inf)):
                losses = scorer.losses([(tokens, start, stop, limit) for tokens, limit in zip(both, limits)])
                self.assertAlmostEqual(exact[limits.index(np.inf)], losses[limits.index(np.inf)], 3)


class Letters:
    """A tokenizer: a token for a letter. As in the model, the space is a token, and an unknown letter gives the first one"""
    PIECES = ['<unk>', '▁', *'abcdefghijklmnopqrstuvwxyzабвгдеёжзийклмнопрстуфхцчшщъыьэюя0123456789.,-\'']

    def encode(self, text: str) -> list[int]:
        return [self.PIECES.index(c) if c in self.PIECES else 0 for c in text.lower().replace(' ', '▁')]

    def decode(self, tokens: list[int]) -> str:
        return ''.join(self.PIECES[token] for token in tokens).replace('▁', ' ')

    def id_to_piece(self, token: int) -> str:
        return self.PIECES[token]

    def piece_to_id(self, piece: str) -> int:
        return self.PIECES.index(piece)

    def unk_id(self) -> int:
        return 0


def letters_search() -> WordSearch:
    """A model that says the token of each frame once: the output of its predictor hides the last token"""
    n = len(Letters.PIECES)
    size = n + 1  # with the blank
    from_input = np.zeros((size, 4 * size))
    from_input[:, 2 * size:3 * size] = np.eye(size) * 20
    gates = np.repeat([60, -60, 0, 60], size)  # remembers only the last token
    embedding = np.eye(size)
    embedding[n] = 0
    return WordSearch(Letters(), Transducer(
        as_it_is(n), embedding, (from_input, np.zeros_like(from_input), gates), (-13.2 * np.eye(size, n), np.zeros(n)),
        (1.6 * np.eye(n, size), np.eye(size)[n] * 8),
    ))


def say(text: str, similar: str = '') -> np.ndarray:
    """The frames of the text without double letters; for each pair of `similar`, the first letter sounds a little as the second one"""
    letters = Letters()
    frames = []
    for token in letters.encode(text + '.'):
        frame = np.zeros(len(Letters.PIECES), np.float32)
        frame[token] = 10
        for one, other in zip(similar[::2], similar[1::2]):
            if letters.PIECES[token] == one:
                frame[letters.PIECES.index(other)] = 4.8
        frames += [frame, np.zeros_like(frame)]
    return np.stack(frames)


class WordSearchTestCase(TestCase):
    def setUp(self):
        self.search = letters_search()

    def find(self, frames: np.ndarray, *words: str) -> list[dict]:
        return self.search.find(self.search.transducer.recognize(frames), list(words), {})

    def test_misheard_name(self):
        self.search.LEAST_CONFIDENCE = 1e-9
        found = self.find(say('ring lubmila now', 'bd'), 'Lyudmila', 'Ludmila', 'Forest', 'Camila')
        self.assertEqual(
            dict(word='Ludmila', phrase=None, heard='lubmila', before='ring', after='now'),
            {k: v for k, v in found[0].items() if k != 'confidence'},
        )
        self.assertGreater(found[0]['confidence'], 0.5)
        self.assertEqual(sorted(found, key=lambda item: -item['confidence']), found)
        self.assertEqual({'Ludmila', 'Lyudmila', 'Camila'}, {item['word'] for item in found})  # `Forest` is not like any part of the text

    def test_words_that_sound_alike_are_given_for_one_place(self):
        first, second = self.find(say('ring keli', 'ia'), 'Keli', 'Kela')
        self.assertEqual(('Keli', 'Kela'), (first['word'], second['word']))
        self.assertEqual((first['heard'], first['before']), (second['heard'], second['before']))

    def test_several_words(self):
        found = self.find(say('ring ludmila and boris'), 'Boris', 'Ludmila')
        self.assertEqual(
            {'Ludmila': ('ring', 'and boris'), 'Boris': ('ring ludmila and', '')},
            {item['word']: (item['before'], item['after']) for item in found},
        )

    def test_word_split_by_the_recognizer(self):
        self.assertEqual('lu d mi la', self.find(say('ring lu d mi la now'), 'Ludmila')[0]['heard'])

    def test_long_name(self):
        name = 'the fault in our stars and other tales'
        self.assertEqual(name, self.find(say(f'find {name} now'), name)[0]['heard'])

    def test_part_of_another_word(self):
        self.assertEqual([], self.find(say('find a supermarket'), 'Mark', 'Super'))

    def test_confidence(self):
        others = [f'{a}{b}forest' for a in 'abcdefghij' for b in 'abcdefghij']
        frames = say('ring lubmila now', 'bd')
        of_text, of_name = (
            log_probability(self.search.transducer, frames, Letters().encode(f'ring {word} now.')) for word in ('lubmila', 'ludmila')
        )
        similarity = 1 - Levenshtein.normalized_distance(sound_spelling('ludmila'), sound_spelling('lubmila'))
        evidence = 0.6 * similarity * 7 - 0.4 * (of_text - of_name) - np.log(101) + 5
        self.assertAlmostEqual(1 / (1 + np.exp(-evidence)), self.find(frames, 'Ludmila', *others)[0]['confidence'], 4)

    def test_other_spelling_of_the_same_sound(self):
        """The recognizer cannot know how a name is written, so nothing speaks against it"""
        others = [f'{a}{b}forest' for a in 'abcdefghij' for b in 'abcdefghij']
        for heard, name, letters in (('olga maria', 'Olga Maria', 9), ('шон', 'Schon', 3), ('sasha', 'Саша', 5), ('саша', 'Sasha', 5)):
            found = self.find(say(f'ring {heard} now'), name, *others)[0]
            self.assertAlmostEqual(1 / (1 + np.exp(-0.6 * letters - 5 + np.log(101))), found['confidence'], 4, (heard, name))

    def test_words_of_the_same_sound(self):
        """The one that is written in the text is as sure as without the other"""
        for heard, other in ('karl', 'Carl'), ('carl', 'Karl'):
            frames, name = say(f'ring {heard} now', 'kcck'), heard.capitalize()
            (alone,), (other_alone,) = self.find(frames, name), self.find(frames, other)
            self.assertAlmostEqual(alone['confidence'], other_alone['confidence'])
            for words in (name, other), (other, name):
                first, second = self.find(frames, *words)
                self.assertEqual((name, other), (first['word'], second['word']))
                of_name, of_other = (
                    log_probability(self.search.transducer, frames, Letters().encode(f'ring {word} now.')) for word in (name, other)
                )
                for found, loss in (first, 0), (second, of_name - of_other):
                    evidence = 0.6 * 4 - 0.4 * loss - np.log(2) + 5
                    self.assertAlmostEqual(1 / (1 + np.exp(-evidence)), found['confidence'], 4)
        # The text may be not like any of them
        first, second = self.find(say('ring karla koka now'), 'Carla Cocca', 'Carla Coca')
        self.assertEqual(('Carla Coca', 'Carla Cocca'), (first['word'], second['word']))

    def test_apostrophe_is_inside_a_word(self):
        said, not_said = (self.find(say(text), 'Don')[0]['confidence'] for text in ('don ring', "don't ring"))
        self.assertGreater(said, 0.99)
        self.assertLess(not_said, 0.5)
        for name in 'Ludmila', 'George':
            (found,) = self.find(say(f"ring {name.lower()}'s phone"), name)
            self.assertEqual((f"{name.lower()}'s", 'phone'), (found['heard'], found['after']))
            self.assertAlmostEqual(1 / (1 + np.exp(-0.6 * (len(name) + 1) - 5)), found['confidence'], 4)

    def test_repeated_word_counts_once(self):
        frames = say('ring lubmila now', 'bd')
        self.assertEqual(self.find(frames, 'Ludmila'), self.find(frames, 'Ludmila', 'Ludmila', '', '...'))

    def test_numbers(self):
        first, *others = self.find(say('turn on lamp 2'), 'lamp 1', 'lamp 2')
        self.assertEqual(('lamp 2', 'lamp 2'), (first['word'], first['heard']))
        self.assertEqual([], others)
        self.assertEqual([], self.find(say('turn on lamp 3'), 'lamp 1', 'lamp 2'))
        self.assertEqual([], self.find(say('wait for 7 minutes'), '5 minutes'))
        self.assertEqual([], self.find(say('wait for 2.5 minutes'), '5 minutes'))
        self.assertEqual('2.5 minutes', self.find(say('wait for 2.5 minutes'), '2.5 minutes')[0]['heard'])
        self.assertEqual('lamp', self.find(say('turn on lamp'), 'lamp 1')[0]['heard'])
        self.search.LEAST_CONFIDENCE = 1e-9
        self.assertEqual([], self.find(say('turn on lamp one'), 'lamp 2'))
        self.assertEqual([], self.find(say('play thirty one pilots'), '21 Pilots'))
        # "7" is not a misheard name, though it is read like one
        self.assertEqual([], self.find(say('wait for 7 minutes'), 'Sven'))
        self.assertAlmostEqual(*(self.find(say(f'ring {i} hansen'), 'Sven Hansen')[0]['confidence'] for i in (4, 7)))

    def test_number_in_a_name(self):
        """It may be written in another way than in the list: nothing speaks against this, and its letters are those of the words"""
        for heard, name, read in (
                ('21 pilots', 'Twenty One Pilots', 'twentyonepilots'), ('neunundneunzig monde', '99 Monde', 'neunundneunzigmonde'),
                ('blink 1 82', 'Blink-182', 'blinkoneeightytwo'), ('би два', 'Би-2', 'бидва'),
                ('achtzehn neunundneunzig', '1899', 'achtzehnneunundneunzig'),
                ('восемнадцать девяносто девять', '1899', 'восемнадцатьдевяностодевять'),
        ):
            (found,) = self.find(say(f'play {heard} now'), name)
            self.assertEqual((heard, 'play', 'now'), (found['heard'], found['before'], found['after']))
            self.assertAlmostEqual(1 / (1 + np.exp(-0.6 * len(read) - 5)), found['confidence'], 4, name)
        self.assertEqual([], self.find(say('play 31 pilots now'), 'Twenty One Pilots'))
        self.assertEqual(1, len(self.find(say('play maron fife now', 'fv'), 'Maron Five')))
        # The longer name explains more of the text
        found = self.find(say('play 7 nation army now'), 'Nation Army', 'Seven Nation Army', *(f'forest {i}' for i in range(10, 60)))
        self.assertEqual(['Seven Nation Army', 'Nation Army'], [item['word'] for item in found])

    def test_punctuation_does_not_count(self):
        self.assertEqual('jk ludmila', self.find(say('ring jk ludmila'), 'J.K. Ludmila')[0]['heard'])
        self.assertEqual('in 2.5 minutes', self.find(say('ring ludmila. in 2.5 minutes'), 'Ludmila')[0]['after'])

    def test_part_of_a_name_with_a_hyphen(self):
        self.assertEqual(('maria', 'ring olga-'), tuple(self.find(say('ring olga-maria'), 'Maria')[0][key] for key in ('heard', 'before')))

    def test_letter_that_the_recognizer_does_not_know(self):
        plain, with_accent = (self.find(say('ring lukasz'), word)[0]['confidence'] for word in ('Lukasz', 'Łukasz'))
        self.assertEqual(plain, with_accent)
        self.assertEqual([], self.find(say('ring lukasz'), '卢卡斯'))

    def test_other_alphabet(self):
        first = self.find(say('позвони ангелика'), 'Angelika')[0]
        self.assertEqual(('Angelika', 'ангелика', 'позвони', ''), tuple(first[key] for key in ('word', 'heard', 'before', 'after')))

    def test_other_grammatical_form(self):
        first = self.find(say('позвони лудмиле', 'ую'), 'Людмила', 'Камила')[0]
        self.assertEqual(('Людмила', 'лудмиле'), (first['word'], first['heard']))
        self.assertGreater(first['confidence'], 0.5)

    def test_spaces_around_the_word(self):
        (first,) = self.find(say('позвони лудмиле'), ' Людмила ')
        self.assertEqual((' Людмила ', 'лудмиле'), (first['word'], first['heard']))
        self.assertAlmostEqual(self.find(say('позвони лудмиле'), 'Людмила')[0]['confidence'], first['confidence'])

    def test_improbable_words_are_not_given(self):
        frames = say('ring keli', 'iaeo')
        self.assertEqual([], self.find(frames, 'Kola'))
        self.search.LEAST_CONFIDENCE = 0.001
        self.assertLess(self.find(frames, 'Kola')[0]['confidence'], 0.05)

    def test_pauses_around_the_word(self):
        ring, lubmila, now = say('ring')[:-2], say('lubmila', 'bd')[:-2], say('now')  # without the full stop
        confidences = []
        for pause in (0, 12, 50):
            silence = np.zeros((pause, ring.shape[1]), np.float32)
            space = say(' ')[:2]
            (word,) = self.find(np.concatenate([ring, silence, space, lubmila, silence, space, now]), 'Ludmila')
            self.assertEqual(('ring', 'now'), (word['before'], word['after']))
            confidences.append(word['confidence'])
        np.testing.assert_allclose(confidences, confidences[0], atol=1e-3)

    def test_nothing_to_find(self):
        self.assertEqual([], self.find(say('ring ludmila')))
        self.assertEqual([], self.find(say('ring ludmila'), '', '...'))
        self.assertEqual([], self.find(np.zeros((5, len(Letters.PIECES)), np.float32), 'Ludmila'))
        self.assertEqual([], self.find(say(''), 'Ludmila'))

    def test_long_recording(self):
        frames = np.zeros((321, len(Letters.PIECES)), np.float32)
        said = say('ring ludmila')
        frames[:len(said)] = said
        self.assertEqual(1, len(self.find(frames[:320], 'Ludmila')))
        self.assertIsNone(self.find(frames, 'Ludmila'))


class PhraseSearchTestCase(TestCase):
    PEOPLE = ['Ludmila', 'Boris']

    def setUp(self):
        self.search = letters_search()

    def find(self, frames: np.ndarray, phrases: dict[str, list[str]], *words: str) -> list[dict]:
        """Without the words that are found in the text as it is"""
        found = self.search.find(self.search.transducer.recognize(frames), list(words), phrases)
        return [item for item in found if item['phrase'] is not None]

    def evidence(self, frames: np.ndarray, heard: str, *said: tuple[str, str]) -> float:
        """What speaks for `said` in the place of these parts of `heard`, without the numbers of the words and of the phrases"""
        of_text = log_probability(self.search.transducer, frames, Letters().encode(heard + '.'))
        result = 0
        for word, part in said:
            similarity = 1 - Levenshtein.normalized_distance(sound_spelling(word), sound_spelling(part))
            loss = of_text - log_probability(self.search.transducer, frames, Letters().encode(heard.replace(part, word) + '.'))
            result += 0.6 * similarity * len(word) - 0.4 * loss
        return result

    def test_misheard_words_around(self):
        """The word and the words around it are two pieces of evidence, each as one of its own list"""
        frames = say('rink lubmila', 'bdkg')
        (found,) = self.find(frames, {'ring *': self.PEOPLE, 'photos of *': self.PEOPLE, 'good night': []})
        self.assertEqual(
            dict(word='Ludmila', phrase='ring *', heard='lubmila', before='rink', after=''),
            {k: v for k, v in found.items() if k != 'confidence'},
        )
        evidence = self.evidence(frames, 'rink lubmila', ('ring', 'rink'), ('ludmila', 'lubmila')) + 5 - np.log(2) + 5 - np.log(3)
        self.assertAlmostEqual(1 / (1 + np.exp(-evidence)), found['confidence'], 4)

    def test_words_of_the_phrases_are_expected_words(self):
        frames = say('rink lubmila', 'bdkg')
        phrases = {'ring *': self.PEOPLE}
        self.assertEqual(self.find(frames, phrases), self.find(frames, phrases, 'Boris', 'Ludmila'))
        self.assertGreater(self.find(frames, phrases)[0]['confidence'], self.find(frames, phrases, 'Forest', 'Garden')[0]['confidence'])
        self.assertEqual(
            {None, 'ring *'}, {found['phrase'] for found in self.search.find(self.search.transducer.recognize(frames), [], phrases)}
        )

    def test_only_the_difference_counts(self):
        """The same words around are no evidence for the phrase: they were heard anyway"""
        frames = say('show me the photos frog ludmila', 'gm')
        (found,) = self.find(frames, {'show me the photos from *': self.PEOPLE, 'good night': []})
        evidence = self.evidence(frames, 'show me the photos frog ludmila', ('from', 'frog')) + 0.6 * 7 + 5 - np.log(2) + 5 - np.log(2)
        self.assertAlmostEqual(1 / (1 + np.exp(-evidence)), found['confidence'], 4)

    def test_phrase_that_was_heard(self):
        """It is not found once more, only its word is"""
        for text in ('call ludmila', 'kal, ludmila', 'call ludmila, please', 'play music'):
            self.assertEqual([], self.find(say(text), {'call *': self.PEOPLE, 'call * please': self.PEOPLE, 'play music': []}), text)

    def test_glued_words(self):
        (found,) = self.find(say('rinludmila', 'ng'), {'ring *': self.PEOPLE})
        self.assertEqual(('Ludmila', 'rin', 'ludmila'), (found['word'], found['before'], found['heard']))
        (found,) = self.find(say('ringludmila'), {'ring *': self.PEOPLE})
        self.assertEqual(('Ludmila', 'ring', 'ludmila'), (found['word'], found['before'], found['heard']))

    def test_words_on_both_sides(self):
        (found,) = self.find(say('fint ludmila on the map', 'td'), {'find * on the map': self.PEOPLE, 'find * on the wall': self.PEOPLE})
        self.assertEqual(('find * on the map', 'fint', 'on the map'), (found['phrase'], found['before'], found['after']))
        self.assertEqual('on the mab', self.find(say('find ludmila on the mab', 'bp'), {'find * on the map': self.PEOPLE})[0]['after'])

    def test_word_that_was_heard_is_not_left_out(self):
        """The recognizer drops words easily, and "do not ring" must not become "ring" """
        phrases = {'ring *': self.PEOPLE, 'find * on the map': self.PEOPLE, 'play music': []}
        for text in ('do not rink ludmila', 'fink ludmila here on the map', 'do not blay music', 'blay music now'):
            self.assertEqual([], self.find(say(text, 'kgbp'), phrases), text)

    def test_nothing_is_added_to_the_heard_words(self):
        """A name alone is not a command, even if something before it could be "ring" """
        frames = np.concatenate([say('ring ')[:-2] * 0.49, say('ludmila')])
        heard = self.search.transducer.recognize(frames)
        self.assertEqual('ludmila.', Letters().decode(heard.text))
        scorer = TextScorer(self.search.transducer, heard, [Letters().encode('ring ')])
        self.assertLess(scorer.losses([(Letters().encode('ring '), 0, 0, np.inf)])[0], 2)
        self.assertEqual([], self.find(frames, {'ring *': self.PEOPLE}))
        self.assertEqual([], self.find(say('find the forest or lake'), {'find the forest or the lake': []}))

    def test_other_number_in_a_phrase(self):
        self.assertEqual([], self.find(say('durn on lamp 1', 'dt'), {'turn on lamp 2': []}))
        self.assertEqual(1, len(self.find(say('durn on lamp 2', 'dt'), {'turn on lamp 2': []})))
        self.assertEqual([], self.find(say('durn 1 for ludmila', 'dt'), {'turn 2 for *': self.PEOPLE}))
        self.assertEqual(1, len(self.find(say('durn 2 for ludmila', 'dt'), {'turn 2 for *': self.PEOPLE})))

    def test_option_without_letters(self):
        frames = say('rink lubmila', 'bdkg')
        self.assertEqual(self.find(frames, {'ring *': self.PEOPLE}), self.find(frames, {'ring *': [*self.PEOPLE, '...', '']}))
        self.assertEqual([], self.find(say('rink now', 'kg'), {'ring * now': ['...']}))

    def test_phrase_without_a_word(self):
        frames = say('blay music', 'bp')
        (found,) = self.find(frames, {'play music': [], 'ring *': self.PEOPLE})
        self.assertEqual(
            dict(word=None, phrase='play music', heard='blay music', before='', after=''),
            {k: v for k, v in found.items() if k != 'confidence'},
        )
        evidence = self.evidence(frames, 'blay music', ('play', 'blay')) + 5 - np.log(2)
        self.assertAlmostEqual(1 / (1 + np.exp(-evidence)), found['confidence'], 4)

    def test_other_text(self):
        """At least a half of the letters must be there"""
        self.assertEqual([], self.find(say('music', 'ei'), {'play music': []}))
        self.assertEqual([], self.find(say('find the forest'), {'ring *': self.PEOPLE}))

    def test_punctuation(self):
        """Neither that of the phrase nor that of the text counts"""
        (found,) = self.find(say('rink, ludmila', 'kg'), {'ring, *!': self.PEOPLE})
        self.assertEqual(('ring, *!', 'rink', 'ludmila', ''), tuple(found[key] for key in ('phrase', 'before', 'heard', 'after')))


class SpellingTestCase(TestCase):
    def test_other_script(self):
        self.assertEqual(['Zinaida', 'Sinaida'], to_other_script('Зинаида'))
        self.assertIn('Кантштрассе', to_other_script('Kantstraße'))
        self.assertIn('Женя', to_other_script('Zhenya'))
        self.assertIn('Чупакабра', to_other_script('Chupakabra'))
        self.assertIn('Бах', to_other_script('Bach'))

    def test_letters_of_other_languages(self):
        self.assertIn('Истанбул', to_other_script('İstanbul'))
        self.assertIn('Диярбакир', to_other_script('Diyarbakır'))
        self.assertIn('Андре', to_other_script('André'))
        self.assertIn('Lukasz', spellings('Łukasz'))
        self.assertEqual(sound_spelling('Soren'), sound_spelling('Søren'))

    def test_only_words(self):
        self.assertEqual("JK Rowling's 2.5 Yo-Yo 7:30", only_words("J.K. Rowling’s: 2.5, «Yo-Yo» - 7:30."))

    def test_sound_spelling(self):
        self.assertEqual(sound_spelling('Анжелика'), sound_spelling('anshelika'))
        self.assertEqual(sound_spelling('Anna'), sound_spelling('Ana'))
        self.assertNotEqual(sound_spelling('11'), sound_spelling('1'))
        self.assertEqual('', sound_spelling('...'))
        for cyrillic, latin in (
                ('Тёма', 'Tyoma'), ('Лёха', 'Lyokha'), ('Женя', 'Zhenya'), ('Щукин', 'Shukin'), ('Бьорк', 'Björk'), ('Вьетнам', 'Vietnam'),
        ):
            self.assertEqual(sound_spelling(cyrillic), sound_spelling(latin), latin)

    def test_numbers_in_words_and_digits(self):
        for text, expected in (
                ('Twenty-One Pilots', '21 Pilots'), ('einundzwanzig', '21'), ('Двадцать один', '21'), ('Ninety Nine', '99'),
                ('Blink-182', 'Blink-182'), ('someone tends', 'someone tends'), ('ein Lied', 'ein Lied'),
        ):
            self.assertEqual(expected, with_digits(text))
        self.assertEqual(['two.five minutes', 'zwei.fünf minutes', 'два.пять minutes'], in_words('2.5 minutes'))
        for text, expected in (
                ('1975', 'nineteenseventy five'), ('182', 'oneeighty two'), ('1000', 'ten00'), ('100 years', 'one hundred years'),
                ('Top100', 'Topone hundred'),
        ):
            self.assertEqual(expected, in_words(text)[0])
        self.assertEqual(['Anna'] * 3, in_words('Anna'))

    def test_foreign_letters(self):
        for text, language in (('▁კარგი', 'ka'), ('Ա', 'hy')):
            self.assertTrue(has_foreign_letters(text, ['en', 'ru']))
            self.assertFalse(has_foreign_letters(text, ['en', language]))
            self.assertFalse(has_foreign_letters(text, ['auto']))
        for text in ('Céline', 'Жизнь', 'і', '▁', '5', '<unk>'):
            self.assertFalse(has_foreign_letters(text, ['en']))

    def test_forms(self):
        for word, heard, expected in (
                ('Людмила', 'Лумиле', 'Людмиле'), ('Павел', 'Паулу', 'Павлу'), ('пирожок', 'перожков', 'пирожков'), ('Оля', 'Олю', 'Олю'),
                ('Тверская улица', 'Тферской улице', 'Тверской улице'), ('Тверская улица', 'Тферскую улицу', 'Тверскую улицу'),
                ('Красная площадь', 'Гразной площадью', 'Красной площадью'), ('Новый Арбат', 'Навого Орбата', 'Нового Арбата'),
                ('Новый Арбат', 'Навому Орбату', 'Новому Арбату'), ('Песня', 'Беснями', 'Песнями'),
                ('Croissant', 'Krossants', 'Croissants'), ('Anna', 'Hannas', 'Annas'), ('Anna', "Hanna's", "Anna's"),
                ('George', "Jorge's", "George's"),
                ('Brötchen', 'Brotschens', 'Brötchens'), ('Freund', 'Froinden', 'Freunden'),
                ('Angelika', 'Анжелике', 'Ангелике'), ('Людмила', 'Lumilas', 'Lyudmilas'),
        ):
            self.assertIn(expected, forms(word, heard), (word, heard))
        self.assertEqual(['Ei'], forms('Ei', 'ein'))
        self.assertNotIn('какая', forms('cake', 'какая'))
        self.assertNotIn('такая', forms('taco', 'такая'))
        self.assertNotIn('Erinern', forms('Erin', 'erinnern'))

    def test_letter_yo(self):
        """The recognizer writes it, and the lists of names often have `е` instead"""
        for word, heard, expected in (
                ('Артем', 'Артёму', 'Артёму'), ('Петр Киселев', 'Пётру Киселёву', 'Пётру Киселёву'),
                ('Алексей Королев', 'Алексею Королёву', 'Алексею Королёву'),
                ('Семен', 'Сёмену', 'Сёмену'), ('Елка', 'Ёлку', 'ёлку'), ('Fedor', 'Фёдору', 'Фёдору'),
        ):
            self.assertIn(expected, forms(word, heard), (word, heard))
        self.assertEqual(['Семен', 'Семену'], forms('Семен', 'Семену'))

    def test_forms_of_a_name_with_letters_of_an_ending(self):
        """Together with its last letters, a short ending looks like a longer one"""
        for word, heard in (('Максим', 'Максиму'), ('Артем', 'Артему'), ('Салем', 'Салему'), ('Иерусалим', 'Иерусалиму')):
            self.assertIn(heard, forms(word, heard))

    def test_forms_of_a_name_in_plural(self):
        for word, heard in (
                ('блины', 'блинов'), ('пельмени', 'пельменей'), ('Мытищи', 'Мытищах'), ('Набережные Челны', 'Набережных Челнах'),
                ('Великие Луки', 'Великих Луки'), ('Новые Черёмушки', 'Новыми Черёмушками'), ('гренки', 'гренок'), ('булочка', 'булочек'),
        ):
            self.assertIn(heard, forms(word, heard), (word, heard))
        # The words that only look like a form
        for word, heard in (('Афины', 'Афина'), ('Дели', 'делах'), ('водка', 'вод')):
            self.assertNotIn(heard, forms(word, heard), (word, heard))

    def test_forms_of_several_words(self):
        self.assertEqual(['James Blunt', 'James Blunts'], forms('James Blunt', 'James Blunts'))
        self.assertIn('Johannes Oerdings', forms('Johannes Oerding', 'Yohannes Erdings'))

    def test_spellings(self):
        self.assertIn('andre', spellings('André'))
        self.assertIn('Kantstrasse', spellings('Kantstraße'))
        self.assertIn('алена', spellings('Алёна'))
        self.assertNotIn('Андреи', spellings('Андрей'))
        self.assertLess({'Би 2', 'би-2'}, set(spellings('Би-2')))
        self.assertIn('Borscht', spellings('borscht'))
        self.assertIn('21 Pilots', spellings('Twenty-One Pilots'))
