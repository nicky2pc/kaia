import random
from unittest import TestCase
from brainbox import BrainBox
from brainbox.deciders import Collector
from foundation_kaia.misc import Loc
from avatar.daemon.streaming_stt_service.nlu_slots import numbers_to_digits
from chara.common import Chara
from chara.nlu.ner_training import NerTrainingPipeline, record_to_sample
from chara.nlu.ner_training.dataset import add_other_words, synthetic_timer_records
from chara.tests.test_nlu.test_slm_training.test_pipeline import (
    LlamaLoraSFTTrainerMock, LlamaLoraServerMock, _upload_run_files, CHECKPOINTS,
)

LANGUAGES = ('en', 'de', 'ru')


def _timer(i: int, language: str = 'en') -> dict:
    return dict(
        text=f'set the timer for {i} minutes {language}', intent='timer', language=language,
        values=[dict(name='duration', type='TimedeltaDub', value='five minutes')],
    )


TEXT_DATASET = (
    [_timer(i) for i in range(20)]
    + [_timer(i, 'ru') for i in range(20)]
    + [dict(text='cancel the timer', intent='cancel', language='en', values=[])]
    + [dict(text=f'cancel the {w} timer', intent='cancel', language='en',
            values=[dict(name='index', type='OrdinalDub', value=w)]) for w in ('first', 'second', 'third')]
    + [dict(text='what time is it', intent='time', language='en', values=[])]
)


NEGATIVES = ['pass the salt', 'nice weather today', 'where is my cup', 'the coffee is cold']
ANSWERS = {numbers_to_digits(r['text']): record_to_sample(r)['OUTPUT'] for r in TEXT_DATASET} | {t: '\nintent: none' for t in NEGATIVES}


class SlotsServerMock(LlamaLoraServerMock):
    """The middle checkpoint knows the answers, the others answer nothing"""
    def completion(self, *, task_name: str, prompt=None, prompts=None, max_tokens: int = 500):
        self.task_names.append(task_name)
        if task_name.endswith(f'_{CHECKPOINTS[1]}'):
            return [ANSWERS[p] + '\n' for p in prompts]
        return ['\n-\n' for _ in prompts]


class NerTrainingPipelineTestCase(TestCase):
    def test_samples(self):
        pipeline = NerTrainingPipeline(
            samples_per_intent=10, validation_per_intent=100, test_share=0.25, synthetic_timers_per_language=0, other_words_share=0
        )
        train, validation = pipeline._samples(TEXT_DATASET, NEGATIVES)

        self.assertEqual(set(), {s['INPUT'] for s in train} & {s['INPUT'] for s in validation})
        self.assertIn('time', {s['intent'] for s in train + validation})
        self.assertEqual(10, sum(s['intent'] == 'timer' for s in train))
        samples = {s['INPUT']: s['OUTPUT'] for s in train + validation}
        self.assertEqual('\nintent: timer\nduration: 5m', samples['set the timer for 0 minutes en'])
        self.assertEqual('\nintent: cancel', samples['cancel the timer'])
        self.assertEqual('\nintent: cancel\nindex: 2', samples['cancel the second timer'])
        self.assertEqual('\nintent: time', samples['what time is it'])
        self.assertEqual('\nintent: none', samples['pass the salt'])
        self.assertEqual(1, sum(s['intent'] == 'none' for s in validation))

    def test_numbers_are_digits(self):
        record = dict(text='remind me in thirty-two minutes', intent='remind', language='en',
                      values=[dict(name='minutes', type='CardinalDub', value='thirty-two')])
        self.assertEqual('\nintent: remind\nminutes: 32', record_to_sample(record)['OUTPUT'])
        record['values'][0]['value'] = '15'
        self.assertEqual('\nintent: remind\nminutes: 15', record_to_sample(record)['OUTPUT'])
        record['values'][0]['value'] = 'a few'
        self.assertIsNone(record_to_sample(record))

    def test_all_options_are_trained(self):
        def call(person: str, i: int) -> dict:
            return dict(text=f'call {person} {i}', intent='call', language='en',
                        values=[dict(name='person', type='OptionsDub', value=person)])

        dataset = [call('Yuki', i) for i in range(50)] + [call('Sakura', 0), call('Ren', 0)]
        pipeline = NerTrainingPipeline(samples_per_intent=5, test_share=0, synthetic_timers_per_language=0, other_words_share=0)
        train, _ = pipeline._samples(dataset, [])

        self.assertEqual(5, len(train))
        self.assertIn('call Sakura 0', {s['INPUT'] for s in train})
        self.assertIn('call Ren 0', {s['INPUT'] for s in train})

    def test_phrases_without_an_option_are_as_frequent(self):
        def light(i: int, room: str | None) -> dict:
            return dict(text=f'light {i} {room}', intent='light', language='en',
                        values=[] if room is None else [dict(name='room', type='OptionsDub', value=room)])

        rooms = ('hall', 'kitchen', 'bedroom', 'cellar', 'attic')
        dataset = [light(i, room) for i in range(20) for room in (None, *rooms)]

        def trained(limit: int) -> tuple[list[str], list[str]]:
            train, _ = NerTrainingPipeline(
                samples_per_intent=limit, test_share=0, synthetic_timers_per_language=0, other_words_share=0
            )._samples(dataset, [])
            texts = [s['INPUT'] for s in train]
            return [t for t in texts if t.endswith('None')], [t for t in texts if not t.endswith('None')]

        without, with_room = trained(60)
        self.assertEqual((30, 30), (len(without), len(with_room)))
        self.assertEqual({f'light {i} None' for i in range(20)}, set(without))
        without, with_room = trained(4)
        self.assertEqual((2, 5), (len(without), len(with_room)))
        self.assertEqual(set(rooms), {t.split()[-1] for t in with_room})

    def test_options_are_trained_with_each_set_of_variables(self):
        rooms = ['hall', 'kitchen', 'bedroom', 'cellar', 'attic']
        dataset = [
            dict(text=f'light {i} {room} {index}', intent='light', language='en', values=[
                dict(name='room', type='OptionsDub', value=room),
                *([] if index is None else [dict(name='index', type='OrdinalDub', value=index)]),
            ])
            for i in range(20) for room in rooms for index in (None, 'first')
        ]
        train, _ = NerTrainingPipeline(
            samples_per_intent=10, test_share=0, synthetic_timers_per_language=0, other_words_share=0
        )._samples(dataset, [])
        trained = sorted((room, 'first' in s['INPUT']) for s in train for room in rooms if room in s['INPUT'])
        self.assertEqual(sorted((room, with_index) for room in rooms for with_index in (False, True)), trained)

    def test_words_that_are_no_values(self):
        def beside(text: str, phrases: list[str]) -> set[str]:
            samples = [add_other_words(dict(INPUT=text, OUTPUT='answer', intent='light'), phrases, random.Random(i)) for i in range(200)]
            self.assertEqual({('answer', 'light')}, {(s['OUTPUT'], s['intent']) for s in samples})
            return {s['INPUT'] for s in samples}

        self.assertLessEqual({
            'Kaia, turn on the light', 'Анна, turn on the light', 'Hey Kaia, turn on the light', 'Эй, Анна, turn on the light',
            'Turn on the light, Kaia',
        }, beside('Turn on the light', []))
        self.assertIn('Is it dark, Kaia?', beside('Is it dark?', []))
        self.assertIn('Kaia, I need light', beside('I need light', []))
        self.assertIn('Кайя, в кухне темно', beside('В кухне темно', []))
        texts = beside('Turn on the light', ['Is it late?', 'the milk went off'])
        self.assertLessEqual({
            'Kaia, turn on the light', 'Is it late? Turn on the light.', 'Turn on the light. Is it late?',
            'the milk went off. Turn on the light.', 'Turn on the light. the milk went off.',
        }, texts)

    def test_share_of_words_that_are_no_values(self):
        pipeline = NerTrainingPipeline(test_share=0.25, synthetic_timers_per_language=60, other_words_share=0.25)
        for samples, plain in zip(pipeline._samples(TEXT_DATASET, NEGATIVES, NEGATIVES), self._plain(pipeline)):
            changed = [(s, p) for s, p in zip(samples, plain, strict=True) if s != p]
            self.assertAlmostEqual(0.25, len(changed) / len(plain), delta=0.1)
            for sample, before in changed:
                self.assertEqual(before['OUTPUT'], sample['OUTPUT'])
                self.assertIn(before['INPUT'][1:].rstrip('.!?'), sample['INPUT'])

    def test_negatives_that_change_a_command_are_not_beside_it(self):
        pipeline = NerTrainingPipeline(test_share=0, synthetic_timers_per_language=0, other_words_share=1)
        train, _ = pipeline._samples(TEXT_DATASET, [*NEGATIVES, 'do not stop it'], NEGATIVES)
        commands = [s['INPUT'] for s in train if s['intent'] != 'none']
        self.assertTrue(any(NEGATIVES[0] in text for text in commands))
        self.assertFalse(any('do not stop it' in text for text in commands))

    def test_numbers_are_digits_as_in_the_service(self):
        train, _ = NerTrainingPipeline(test_share=0, other_words_share=0)._samples(TEXT_DATASET, NEGATIVES)
        texts = {s['INPUT'] for s in train}
        self.assertEqual({numbers_to_digits(text) for text in texts}, texts)
        self.assertIn('cancel the 3 timer', texts)

    @staticmethod
    def _plain(pipeline: NerTrainingPipeline):
        return NerTrainingPipeline(test_share=pipeline.test_share, other_words_share=0)._samples(TEXT_DATASET, NEGATIVES)

    def test_durations_in_words_and_digits(self):
        texts = [r['text'] for r in synthetic_timer_records('timer', LANGUAGES)]
        self.assertIn('Засеки 10 секунд', texts)
        self.assertIn('Установи таймер на тридцать секунд', texts)

    def test_durations_without_a_number(self):
        answers = {r['text']: record_to_sample(r)['OUTPUT'] for r in synthetic_timer_records('timer', LANGUAGES)}
        self.assertEqual('\nintent: timer\nduration: 30m', answers['Set a timer for half an hour'])
        self.assertEqual('\nintent: timer\nduration: 1h 30m', answers['Stelle den Timer auf anderthalb Stunden'])
        self.assertEqual('\nintent: timer\nduration: 15m', answers['Засеки четверть часа'])
        self.assertEqual('\nintent: timer\nduration: 30s', answers['Поставь таймер на полминуты'])
        self.assertEqual('\nintent: timer\nduration: 2m 30s', answers['Timer auf zweieinhalb Minuten'])
        self.assertEqual({'de'}, {r['language'] for r in synthetic_timer_records('timer', ['de'])})

    def test_best_checkpoint_is_saved(self):
        model_id = 'mock_model'
        trainer, server = LlamaLoraSFTTrainerMock(), SlotsServerMock()
        with Loc.create_test_folder() as folder:
            with BrainBox.Api.serverless_test([server, trainer, Collector()]) as api:
                Chara.Apis.brainbox_api = api
                _upload_run_files(api, model_id, NerTrainingPipeline.ADAPTER)
                Chara.start(folder)
                report = Chara.call(
                    NerTrainingPipeline(model_id=model_id, test_share=0.25, synthetic_timers_per_language=0, other_words_share=0)
                )(TEXT_DATASET, NEGATIVES)
                self.assertTrue(report.adapter_file.is_file())

        self.assertEqual(CHECKPOINTS[1], report.best_checkpoint)
        self.assertEqual(1, report.accuracy['all'])
