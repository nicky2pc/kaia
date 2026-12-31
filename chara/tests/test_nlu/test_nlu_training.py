from unittest import TestCase
from brainbox import ISelfManagingDecider
from brainbox.deciders import Collector
from brainbox.framework.app.serverless_test import ServerlessTest
from brainbox.framework.controllers.architecture import ControllerRegistry
from foundation_kaia.marshalling import FileLike
from foundation_kaia.misc import Loc
from chara.common import Chara
from chara.nlu.nlu_training import NluTrainingPipeline
from avatar.daemon.streaming_stt_service.nlu_service import OPTION_COLLECTION


TEXT_DATASET = (
    [dict(text=f'what time is it {i}', intent='time', language='en') for i in range(10)]
    + [dict(text=f'stell den timer {i}', intent='timer', language='de') for i in range(10)]
    + [dict(text='what time is it 0', intent='time', language='en')]  # datasets repeat texts
)
TEXT_DATASET = [dict(r, pattern=r['text'], options={}) for r in TEXT_DATASET]
UNIQUE_TEXTS = len({r['text'] for r in TEXT_DATASET})

OPTION_DATASET = [
    dict(text=pattern.replace('{person}', person), pattern=pattern, options=dict(person=person), intent='call', language=language)
    for language, pattern, persons in (
        ('en', 'call {person} in 5 minutes', ('Yuki', 'Sakura')),
        ('ru', 'позвони {person} (срочно)', ('Юки', 'Сакуре')),
    )
    for person in persons
]

WITHOUT_PATTERN = dict(text='call Yuki', pattern='call Yuki', options={}, intent='call', language='en')

NEGATIVES = [f'nice weather {i}' for i in range(10)]
OPTION_NEGATIVES = [dict(text='where is {person}', language='en')]

VOICE_SAMPLES = [
    dict(file='what time is it 0', text='what time is it 0'),
    dict(file='stell den timer 0', text='stell den timer 0'),
    dict(file='not in the dataset', text='not in the dataset'),
]


class WhisperKenLMMock(ISelfManagingDecider):
    def __init__(self):
        self.corpora = []

    def get_name(self):
        return 'WhisperKenLM'

    def train_lm(self, corpus: str) -> None:
        self.corpora.append(corpus)

    def transcribe(self, file: FileLike, weight: float = 0.5, beams: int = 5, languages: list[str] | None = None) -> str:
        # Files of the test are named after their text
        return str(file)


class ChromaMock(ISelfManagingDecider):
    def __init__(self):
        self.collections = {}

    def get_name(self):
        return 'Chroma'

    def train(self, utterances: list[dict], collection_name: str | None = None) -> None:
        self.collections[collection_name] = utterances

    def export_collection(self, collection_name: str | None = None) -> list[dict]:
        return [dict(u, embedding=[0.0]) for u in self.collections[collection_name]]

    def classify(self, texts: list[str], collection_name: str | None = None) -> list[dict[str, float]]:
        intents, scores = dict(call=('call', 0.5), what=('time', 0.5), stell=('timer', 0.5), einen=('timer', -0.4)), []
        for text in texts:
            intent, score = intents.get(text.split()[0], ('none', 0.5))
            scores.append({'call': -0.6, 'time': -0.6, 'timer': -0.6, 'none': -0.6, intent: score})
        return scores

    def get_vector(self, text: str) -> list[float]:
        return [0.0]


class NluTrainingPipelineTestCase(TestCase):
    def run_pipeline(self, whisper, chroma, voice_samples, text_dataset=TEXT_DATASET, negatives=NEGATIVES, option_negatives=()):
        with Loc.create_test_folder() as folder:
            Chara.start(folder)
            # BrainBox.Api.serverless_test has the default resources folder, with the real lm.binary of the developer
            registry = ControllerRegistry([whisper, chroma, Collector()], folder/'resources')
            with ServerlessTest(registry=registry) as api:
                Chara.Apis.brainbox_api = api
                api.resources(whisper).upload('lm/lm.binary', b'lm')
                pipeline = NluTrainingPipeline(test_share=0.2, voices_per_language=1)
                return Chara.call(pipeline)(text_dataset, negatives, option_negatives, voice_samples)

    def test_evaluates_on_held_out_texts_and_deploys_on_all(self):
        whisper, chroma = WhisperKenLMMock(), ChromaMock()
        report = self.run_pipeline(whisper, chroma, VOICE_SAMPLES)

        evaluation_corpus, deployment_corpus = whisper.corpora
        evaluation_index = chroma.collections[NluTrainingPipeline.EVALUATION_COLLECTION]
        held_out = {t['reference'] for t in report.transcriptions}
        self.assertEqual({'what time is it 0', 'stell den timer 0'}, held_out)
        for text in held_out:
            self.assertNotIn(text, evaluation_corpus.split('\n'))
            self.assertNotIn(text, [u['text'] for u in evaluation_index])
        self.assertEqual(len(TEXT_DATASET), len(deployment_corpus.split('\n')))
        self.assertEqual(len(TEXT_DATASET) + len(NEGATIVES), len(chroma.collections[None]))

        stats = report.languages['all']
        self.assertEqual(2, stats.voices)
        self.assertEqual(0, stats.wer)
        self.assertEqual((1, 1), (stats.voice_intent, stats.voice_intent_at_threshold))
        self.assertEqual((1, 1), (stats.text_intent, stats.text_intent_at_threshold))
        self.assertEqual(UNIQUE_TEXTS - len({u['text'] for u in evaluation_index if u['intent'] != 'none'}), stats.texts)

    def test_variants_of_one_phrase_are_held_out_together(self):
        dataset = [
            dict(text=f'call {name} {i}', pattern=f'call {{person}} {i}', options=dict(person=name), intent='call', language='en')
            for i in range(10) for name in ('Yuki', 'Sakura', 'Ren')
        ]
        chroma, voices = ChromaMock(), [dict(file='call Yuki 0', text='call Yuki 0')]
        report = self.run_pipeline(WhisperKenLMMock(), chroma, voices, dataset, option_negatives=OPTION_NEGATIVES)
        known = [u['text'].split()[-1] for u in chroma.collections[NluTrainingPipeline.EVALUATION_COLLECTION] if u['intent'] == 'call']
        self.assertEqual({3}, {known.count(phrase) for phrase in known})
        self.assertNotIn('0', known)
        self.assertEqual(len(dataset) - len(known), report.languages['en'].texts)

    def test_works_without_voices(self):
        whisper, chroma = WhisperKenLMMock(), ChromaMock()
        report = self.run_pipeline(whisper, chroma, [])

        self.assertEqual(0, report.languages['all'].voices)
        self.assertIsNone(report.languages['all'].wer)
        self.assertEqual(len(TEXT_DATASET) + len(NEGATIVES), len(chroma.collections[None]))
        self.assertEqual([], chroma.collections[OPTION_COLLECTION])

    def test_threshold(self):
        texts = [f'{beginning} timer {i}' for beginning in ('stell', 'einen') for i in range(10)]
        dataset = [dict(text=text, pattern=text, options={}, intent='timer', language='de') for text in texts]
        report = self.run_pipeline(WhisperKenLMMock(), ChromaMock(), [], dataset)
        stats = report.languages['de']
        self.assertEqual(1, stats.text_intent)
        self.assertLess(stats.text_intent_at_threshold, 1)
        self.assertGreater(stats.text_intent_at_threshold, 0)
        self.assertIn('@thr: the right command is also more probable than 0.5', str(report))

    def test_phrases_that_are_not_commands_are_necessary(self):
        for dataset, negatives, option_negatives, script in (
            (TEXT_DATASET, [], (), 'create_negatives'),
            (TEXT_DATASET + OPTION_DATASET, NEGATIVES, (), 'create_option_negatives'),
            (
                [*TEXT_DATASET, dict(text='call Yuki', pattern='call {person}', intent='call', language='en')],
                NEGATIVES,
                (),
                'create_dataset',
            ),  # of an older version
        ):
            with self.subTest(script), self.assertRaisesRegex(Exception, f'run {script}'):
                self.run_pipeline(WhisperKenLMMock(), ChromaMock(), [], dataset, negatives, option_negatives)

        chroma = ChromaMock()  # create_negatives has not been run
        self.run_pipeline(WhisperKenLMMock(), chroma, [], TEXT_DATASET + OPTION_DATASET, [], OPTION_NEGATIVES)
        self.assertEqual(1, sum(u['intent'] == 'none' for u in chroma.collections[None]))

    def test_index_has_phrases_that_are_not_commands(self):
        whisper, chroma = WhisperKenLMMock(), ChromaMock()
        negatives = [f'{beginning} {i}' for beginning in ('nice weather', 'what a day', 'einen moment') for i in range(10)]
        # No command has a city, and there are no commands with a person in German
        option_negatives = [dict(text=text, language=language) for text, language in (
            ('where is {person}', 'en'), ('где {person}', 'ru'), ('where is {city}', 'en'), ('wo ist {person}', 'de'),
        )]
        report = self.run_pipeline(whisper, chroma, [], TEXT_DATASET + OPTION_DATASET, negatives, option_negatives)

        deployed = [u['text'] for u in chroma.collections[None] if u['intent'] == 'none']
        english, russian = sorted(set(deployed) - set(negatives))
        self.assertIn(english, ('where is Yuki', 'where is Sakura'))
        self.assertIn(russian, ('где Юки', 'где Сакуре'))
        self.assertEqual(32, len(deployed))
        used = {u['text'] for u in chroma.collections[NluTrainingPipeline.EVALUATION_COLLECTION]}
        held_out = [text for text in deployed if text not in used]
        self.assertEqual((6, 6), (len(held_out), report.negatives))
        self.assertTrue(any(text.startswith('einen') for text in held_out))  # it is like a command, but less than the threshold
        self.assertEqual(sum(text.startswith('what') for text in held_out) / 6, report.mistaken)
        self.assertIn('of 6 phrases that are not commands are taken for a command', str(report))
        self.assertFalse(any(text in corpus for text in deployed for corpus in whisper.corpora))

    def test_german_options_have_their_articles(self):
        chroma, dataset = ChromaMock(), [
            dict(text='licht in der Küche', pattern='licht im {room}', options=dict(room='der Küche'), intent='light', language='de')
        ]
        negatives = [dict(text=text, language='de') for text in ('im {room} ist es kalt', 'wo ist {room}')]
        self.run_pipeline(WhisperKenLMMock(), chroma, [], TEXT_DATASET + dataset, [], negatives)
        self.assertEqual(
            {'in der Küche ist es kalt', 'wo ist der Küche'}, {u['text'] for u in chroma.collections[None] if u['intent'] == 'none'}
        )

    def test_words_of_a_command_are_not_a_phrase_that_is_not_one(self):
        """Of the same variable or of another one: "{alarm} on?" and "{lamp} on" are both "X on" """
        for negative in 'Call {person} in 5 minutes?', 'call {city} in 5 minutes':
            with self.subTest(negative):
                chroma, dataset = ChromaMock(), [
                    *OPTION_DATASET,
                    dict(text='weather in Kyoto', pattern='weather in {city}', options=dict(city='Kyoto'), intent='weather', language='en'),
                ]
                self.run_pipeline(
                    WhisperKenLMMock(),
                    chroma,
                    [],
                    TEXT_DATASET + dataset,
                    option_negatives=[dict(text=negative, language='en'), *OPTION_NEGATIVES],
                )
                self.assertEqual(['where is X'], [u['text'] for u in chroma.collections[OPTION_COLLECTION] if u['intent'] == 'none'])
                self.assertEqual(len(NEGATIVES) + 1, sum(u['intent'] == 'none' for u in chroma.collections[None]))

    def test_phrases_with_options_are_a_collection_of_their_own(self):
        chroma = ChromaMock()
        # An option inside an agreement, "two apples", has no pattern
        dataset, about_command = [*TEXT_DATASET, *OPTION_DATASET, WITHOUT_PATTERN], dict(text='end the call', language='en')
        self.run_pipeline(WhisperKenLMMock(), chroma, [], dataset, option_negatives=[*OPTION_NEGATIVES * 2, about_command])
        self.assertEqual([
            dict(text='call X in 5 minutes', intent='call', language='en'),
            dict(text='позвони X (срочно)', intent='call', language='ru'),
            dict(text='where is X', intent='none', language='en'),
        ], chroma.collections[OPTION_COLLECTION])
        self.assertIn(dict(text='end the call', intent='none', language=''), chroma.collections[None])
