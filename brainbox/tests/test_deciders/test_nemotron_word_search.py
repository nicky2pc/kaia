import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np
from rapidfuzz.distance import Levenshtein
import brainbox

sys.path.insert(0, str(Path(brainbox.__file__).parent/'deciders'/'voice_analysis'/'nemotron'/'app'))
from spelling import forms, only_words, sound_spelling, spellings, to_other_script  # noqa: E402
from transducer import Heard, TextScorer, Transducer  # noqa: E402
from word_search import WordSearch  # noqa: E402


def transducer(embedding, layers, projection, projection_bias, head, head_bias) -> Transducer:
    """`layers` are (input weights, recurrent weights, bias) of the gates: input, forget, cell, output"""
    weights = {
        'decoder.prediction.embed.weight': embedding, 'joint.pred.weight': projection, 'joint.pred.bias': projection_bias,
        'joint.joint_net.2.weight': head, 'joint.joint_net.2.bias': head_bias,
    }
    for i, (from_input, from_state, bias) in enumerate(layers):
        lstm = f'decoder.prediction.dec_rnn.lstm.%s_l{i}.%s'
        weights |= {
            lstm % ('ih', 'weight'): from_input, lstm % ('hh', 'weight'): from_state,
            lstm % ('ih', 'bias'): bias, lstm % ('hh', 'bias'): np.zeros_like(bias),
        }
    return Transducer({name: np.asarray(value, np.float32) for name, value in weights.items()})


def random_transducer(rng: np.random.Generator, tokens: int, with_memory: bool) -> Transducer:
    size, joint = 6, 8
    layers = [(rng.normal(size=(4 * size, size)), rng.normal(size=(4 * size, size)), rng.normal(size=4 * size)) for _ in range(2)]
    if not with_memory:
        # The output depends only on the last token: the state is not used, and the forget gate is shut
        for from_input, from_state, bias in layers:
            from_state[:] = 0
            from_input[size:2 * size], bias[size:2 * size] = 0, -60
    return transducer(
        rng.normal(size=(tokens + 1, size)), layers, rng.normal(size=(joint, size)), rng.normal(size=joint),
        rng.normal(size=(tokens + 1, joint)), rng.normal(size=tokens + 1),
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


class TransducerTestCase(TestCase):
    def test_predictor(self):
        """Two layers of LSTM as PyTorch defines them, and the projection for the joint"""
        rng, size, lstm = np.random.default_rng(0), 3, 'decoder.prediction.dec_rnn.lstm'
        weights = {'decoder.prediction.embed.weight': (5, size), 'joint.pred.weight': (4, size), 'joint.pred.bias': 4,
                   'joint.joint_net.2.weight': (5, 4), 'joint.joint_net.2.bias': 5}
        for name in ('ih_l0', 'hh_l0', 'ih_l1', 'hh_l1'):
            weights |= {f'{lstm}.{name}.weight': (4 * size, size), f'{lstm}.{name}.bias': 4 * size}
        weights = {name: rng.normal(size=shape) for name, shape in weights.items()}
        model, sigmoid = Transducer(weights), lambda x: 1 / (1 + np.exp(-x))

        (out, state), h, c = model.start(), np.zeros((2, size)), np.zeros((2, size))
        for token in (4, 0, 3, 3):  # it starts with the blank, the last token
            x = weights['decoder.prediction.embed.weight'][token]
            for i in range(2):
                gates = sum(weights[f'{lstm}.{name}_l{i}.weight'] @ value + weights[f'{lstm}.{name}_l{i}.bias'] for name, value in (('ih', x), ('hh', h[i])))
                c[i] = sigmoid(gates[3:6]) * c[i] + sigmoid(gates[:3]) * np.tanh(gates[6:9])
                x = h[i] = sigmoid(gates[9:]) * np.tanh(c[i])
            if token != 4:
                out, state = model.predict([token], state)
            np.testing.assert_allclose(weights['joint.pred.weight'] @ x + weights['joint.pred.bias'], out[0], atol=1e-5)

    def test_recognition(self):
        for seed in range(10):
            rng = np.random.default_rng(seed)
            model, frames = random_transducer(rng, 5, with_memory=True), rng.normal(size=(20, 8), scale=1.5).astype(np.float32)
            (out, state), text, steps = model.start(), [], []
            for frame in frames:
                said = 0
                while said < 10:
                    steps.append(log_probabilities(model, frame, out[0]))
                    token = int(steps[-1].argmax())
                    if token == model.blank:
                        break
                    text.append(token)
                    said += 1
                    out, state = model.predict([token], state)
            heard = model.recognize(frames)
            self.assertEqual(text, heard.text)
            np.testing.assert_allclose(np.max(steps, axis=0), heard.likely, atol=1e-4)

    def test_several_tokens_in_a_frame(self):
        """The model of `letters_search` forgets all but the last token, so it would say the same two for ever"""
        a, b = Letters().encode('ab')[1:]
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
            self.assertAlmostEqual(log_probability(model, frames, text), scorer.probability, 3)
            yield scorer, words, [
                scorer.probability - log_probability(model, frames, text[:start] + word + text[stop:]) for word, start, stop in words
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
            for loss, exact in zip(scorer.losses([(*word, 10) for word in words]), expected):
                if exact <= 10:
                    self.assertAlmostEqual(exact, loss, 3)
                else:
                    self.assertGreater(loss, 10)
                    given_up += loss == np.inf
            limited = [(*word, loss + 0.01) for word, loss in zip(words, expected)]
            np.testing.assert_allclose(scorer.losses(limited), expected, atol=1e-3)
        self.assertGreater(given_up, 0)

    def test_only_likely_tokens_are_counted(self):
        model = random_transducer(np.random.default_rng(0), self.TOKENS, with_memory=True)
        heard = Heard(np.zeros((3, 8), np.float32), [2], [model.start()] * 2, np.arange(self.TOKENS + 1))

        class Scorer(TextScorer):
            LIKELY_TOKENS = 3

        self.assertEqual({10, 11, model.blank, 2, 5, 7}, set(Scorer(model, heard, [[5], [7, 2]]).place))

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
    """A tokenizer: a token for a letter, `▁` begins a word"""
    PIECES = ['▁', *'abcdefghijklmnopqrstuvwxyzабвгдеёжзийклмнопрстуфхцчшщъыьэюя0123456789.-', '<en-US>']

    def encode(self, text: str) -> list[int]:
        """An unknown letter gives the last token"""
        return [self.PIECES.index(c) if c in self.PIECES else len(self.PIECES) - 1 for c in '▁' + text.lower().replace(' ', '▁')] if text != '' else []

    def decode(self, tokens: list[int]) -> str:
        return ''.join(self.PIECES[token] for token in tokens).replace('▁', ' ').strip()

    def id_to_piece(self, token: int) -> str:
        return self.PIECES[token]


def letters_search() -> WordSearch:
    """A model that says the token of each frame once: the output of its predictor hides the last token"""
    n = len(Letters.PIECES)
    size = n + 1  # with the blank
    from_input = np.zeros((4 * size, size))
    from_input[2 * size:3 * size] = np.eye(size) * 20
    gates = np.repeat([60, -60, 0, 60], size)  # remembers only the last token
    embedding = np.eye(size)
    embedding[n] = 0
    return WordSearch(Letters(), transducer(
        embedding, [(from_input, np.zeros_like(from_input), gates)], -13.2 * np.eye(n, size), np.zeros(n),
        1.6 * np.eye(size, n), np.eye(size)[n] * 8,
    ))


def say(text: str, similar: str = '') -> np.ndarray:
    """The frames of the text without double letters; for each pair of `similar`, the first letter sounds a little as the second one"""
    letters = Letters()
    frames = []
    for token in [*letters.encode(text), *letters.encode('.')[1:], Letters.PIECES.index('<en-US>')]:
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
        return self.search.find(frames, list(words))

    def test_misheard_name(self):
        self.search.LEAST_CONFIDENCE = 1e-9
        found = self.find(say('ring lubmila now', 'bd'), 'Lyudmila', 'Ludmila', 'Forest', 'Camila')
        self.assertEqual(dict(word='Ludmila', heard='lubmila', before='ring', after='now'), {k: v for k, v in found[0].items() if k != 'confidence'})
        self.assertGreater(found[0]['confidence'], 0.5)
        self.assertEqual(sorted(found, key=lambda item: -item['confidence']), found)
        self.assertEqual({'Ludmila', 'Lyudmila', 'Camila'}, {item['word'] for item in found})  # `Forest` is not like any part of the text

    def test_words_that_sound_alike_are_given_for_one_place(self):
        first, second = self.find(say('ring keli', 'ia'), 'Keli', 'Kela')
        self.assertEqual(('Keli', 'Kela'), (first['word'], second['word']))
        self.assertEqual((first['heard'], first['before']), (second['heard'], second['before']))

    def test_several_words(self):
        found = self.find(say('ring ludmila and boris'), 'Boris', 'Ludmila')
        self.assertEqual({'Ludmila': ('ring', 'and boris'), 'Boris': ('ring ludmila and', '')}, {item['word']: (item['before'], item['after']) for item in found})

    def test_word_split_by_the_recognizer(self):
        self.assertEqual('lu d mi la', self.find(say('ring lu d mi la now'), 'Ludmila')[0]['heard'])

    def test_long_name(self):
        name = 'the fault in our stars and other tales'
        self.assertEqual(name, self.find(say(f'find {name} now'), name)[0]['heard'])

    def test_part_of_another_word(self):
        self.assertEqual([], self.find(say('find a supermarket'), 'Mark', 'Super'))

    def test_confidence(self):
        others = [f'{a}{b}forest' for a in 'abcdefghij' for b in 'abcdefghij']
        for heard, similar, name in (('olga maria', '', 'Olga Maria'), ('lubmila', 'bd', 'Ludmila')):
            frames = say(f'ring {heard} now', similar)
            of_text, of_name = (
                log_probability(self.search.transducer, frames, Letters().encode(f'ring {word} now.<')) for word in (heard, name)
            )
            similarity = 1 - Levenshtein.normalized_distance(sound_spelling(name), sound_spelling(heard))
            evidence = 0.6 * similarity * len(name.replace(' ', '')) - 0.4 * (of_text - of_name) - np.log(101) + 5
            self.assertAlmostEqual(1 / (1 + np.exp(-evidence)), self.find(frames, name, *others)[0]['confidence'], 4)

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

    def test_punctuation_does_not_count(self):
        self.assertEqual('jk ludmila', self.find(say('ring jk ludmila'), 'J.K. Ludmila')[0]['heard'])
        self.assertEqual('in 2.5 minutes', self.find(say('ring ludmila. in 2.5 minutes'), 'Ludmila')[0]['after'])

    def test_part_of_a_name_with_a_hyphen(self):
        self.assertEqual(('maria', 'ring olga-'), tuple(self.find(say('ring olga-maria'), 'Maria')[0][key] for key in ('heard', 'before')))

    def test_letter_that_the_recognizer_does_not_know(self):
        plain, with_accent = (self.find(say('ring andre'), word)[0]['confidence'] for word in ('Andre', 'André'))
        self.assertAlmostEqual(plain, with_accent)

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
        ring, ludmila, now = say('ring')[:-4], say('ludmila')[:-4], say('now')  # without the full stop and the tag
        confidences = []
        for pause in (0, 12, 50):
            silence = np.zeros((pause, ring.shape[1]), np.float32)
            (word,) = self.find(np.concatenate([ring, silence, ludmila, silence, now]), 'Ludmila')
            self.assertEqual(('ring', 'now'), (word['before'], word['after']))
            confidences.append(word['confidence'])
        np.testing.assert_allclose(confidences, confidences[0], atol=1e-3)

    def test_nothing_to_find(self):
        self.assertEqual([], self.find(say('ring ludmila')))
        self.assertEqual([], self.find(say('ring ludmila'), '', '...'))
        self.assertEqual([], self.find(np.zeros((5, len(Letters.PIECES)), np.float32), 'Ludmila'))
        self.assertEqual([], self.find(np.empty(0, np.float32), 'Ludmila'))

    def test_long_recording(self):
        frames = np.zeros((161, len(Letters.PIECES)), np.float32)
        said = say('ring ludmila')
        frames[:len(said)] = said
        self.assertEqual(1, len(self.find(frames[:160], 'Ludmila')))
        self.assertEqual([], self.find(frames, 'Ludmila'))


class RecognizerTestCase(TestCase):
    def test_text_is_not_lost_if_the_search_fails(self):
        with patch.dict(sys.modules, gguf=Mock(), sentencepiece=Mock()):
            import nemo_asr
        recognizer = nemo_asr.NemoRecognizer.__new__(nemo_asr.NemoRecognizer)
        recognizer._handle, recognizer.word_search = None, Mock(find=Mock(side_effect=ValueError('no tokenizer')))
        with patch.multiple(nemo_asr, _read_result=lambda _: dict(text='Call Lumila', is_final=True), _read_encoder_frames=Mock()):
            self.assertEqual(dict(text='Call Lumila', is_final=True, found=[]), recognizer.read(None, ['Lyudmila']))


class SpellingTestCase(TestCase):
    def test_other_script(self):
        self.assertEqual(['Zinaida', 'Sinaida'], to_other_script('Зинаида'))
        self.assertEqual(['Кантштрассе'], to_other_script('Kantstraße'))

    def test_letters_of_other_languages(self):
        self.assertEqual(['Истанбул'], to_other_script('İstanbul'))
        self.assertEqual(['Диярбакир'], to_other_script('Diyarbakır'))
        self.assertEqual(['Андре'], to_other_script('André'))
        self.assertIn('Lukasz', spellings('Łukasz'))
        self.assertEqual(sound_spelling('Soren'), sound_spelling('Søren'))

    def test_only_words(self):
        self.assertEqual("JK Rowling's 2.5 Yo-Yo 7:30", only_words("J.K. Rowling's: 2.5, «Yo-Yo» - 7:30."))

    def test_sound_spelling(self):
        self.assertEqual(sound_spelling('Анжелика'), sound_spelling('anshelika'))
        self.assertEqual(sound_spelling('Anna'), sound_spelling('Ana'))
        self.assertNotEqual(sound_spelling('11'), sound_spelling('1'))
        self.assertEqual('', sound_spelling('...'))

    def test_forms(self):
        for word, heard, expected in (
                ('Людмила', 'Лумиле', 'Людмиле'), ('Павел', 'Паулу', 'Павлу'), ('пирожок', 'перожков', 'пирожков'), ('Оля', 'Олю', 'Олю'),
                ('Тверская улица', 'Тферской улице', 'Тверской улице'), ('Тверская улица', 'Тферскую улицу', 'Тверскую улицу'),
                ('Красная площадь', 'Гразной площадью', 'Красной площадью'), ('Новый Арбат', 'Навого Орбата', 'Нового Арбата'),
                ('Новый Арбат', 'Навому Орбату', 'Новому Арбату'), ('Песня', 'Беснями', 'Песнями'),
                ('Croissant', 'Krossants', 'Croissants'), ('Anna', 'Hannas', 'Annas'), ('Anna', "Hanna's", "Anna's"),
                ('Brötchen', 'Brotschens', 'Brötchens'), ('Freund', 'Froinden', 'Freunden'), ('Kind', 'Kintern', 'Kindern'),
                ('Angelika', 'Анжелике', 'Ангелике'), ('Людмила', 'Lumilas', 'Lyudmilas'),
        ):
            self.assertIn(expected, forms(word, heard), (word, heard))
        self.assertEqual(['Angelika', 'Ангелика', 'Ангелике'], forms('Angelika', 'Анжелике'))
        self.assertEqual(['Ei'], forms('Ei', 'ein'))
        self.assertNotIn('какая', forms('cake', 'какая'))
        self.assertNotIn('такая', forms('taco', 'такая'))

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
