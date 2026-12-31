import json
import os
from itertools import count
from unittest import TestCase
from unittest.mock import patch
from avatar.daemon.streaming_stt_service.nlu_service import OPTION_COLLECTION
from brainbox import BrainBox
from brainbox.deciders import Ollama
from brainbox.deciders.text.llama_lora_sft_trainer.api import TrainingRun
from brainbox.framework import ISelfManagingDecider
from brainbox.framework.app.serverless_test import ServerlessTest
from brainbox.framework.controllers.architecture import ControllerRegistry
from foundation_kaia.marshalling import FileLike
from foundation_kaia.misc import Loc
from chara.common import Chara
from chara.nlu.datasets.negatives.negative_case import COMMAND_NEGATIVE_WISHES, OPTION_NEGATIVE_WISHES
from chara.nlu.scripts import create_negatives, create_option_negatives, deploy_ultimate_nlu, train_ultimate_nlu
from chara.nlu.scripts.common import training_folder
from chara.nlu.nlu_training import NluTrainingReport
from chara.nlu.ner_training import NerTrainingReport
from chara.nlu.slm_training.stats import TrainingRunStats
from chara.nlu.testbed.intents import TestbedIntents, PERSON
from grammatron import OptionsDub, Template, VariableDub


WRITE = Template(f'Write to {PERSON}').with_name('Intents.write')


class OllamaMock(ISelfManagingDecider):
    """Every answer is a new list of phrases, the first phrase repeats in all of them; numbers and translations as small models add them"""
    def __init__(self):
        self.calls = 0

    def get_name(self):
        return "Ollama"

    def question(
        self, prompt: str, system_prompt: str | None = None, options: Ollama.Options | None = None, image: FileLike | None = None
    ) -> str:
        self.calls += 1
        return f'- 1. what a day (was für ein Tag)\n- phrase {self.calls}a\n- "phrase {self.calls}b" (Satz)'


class OptionOllamaMock(ISelfManagingDecider):
    """
    Phrases about the variable of the prompt, then without it, with its name translated, with two of them, and with an option instead.
    If the prompt is about a command, a phrase without a variable and one with it
    """
    numbers = count()

    def __init__(self):
        self.prompts = []

    def get_name(self):
        return "Ollama"

    def question(
        self, prompt: str, system_prompt: str | None = None, options: Ollama.Options | None = None, image: FileLike | None = None
    ) -> str:
        self.prompts.append(prompt)
        if 'No braces' in prompt:
            return f'- turn it off {next(self.numbers)} times\n- where is {{it}}'
        variable = prompt.split('` stands for')[0].split('`')[-1]
        phrases = (
            f'“is `{variable}` new?”',
            f'{next(self.numbers)} times {variable}',
            'is it new?',
            'was {it} new?',
            f'{variable} or {variable}?',
            'is Yuki new?',
        )
        return '\n'.join(f'- {phrase}' for phrase in phrases)


class TrainingMock:
    def __init__(self, report):
        self.report = report
        self.arguments = None

    def __call__(self, *args):
        self.arguments = args
        return self.report


class ChromaMock(ISelfManagingDecider):
    def __init__(self):
        self.collections = {}

    def get_name(self):
        return 'Chroma'

    def import_collection(self, records: list[dict], collection_name: str | None = None) -> None:
        self.collections[collection_name] = records


class CreateNegativesTestCase(TestCase):
    def test_runs_accumulate(self):
        with Loc.create_test_folder() as folder:
            with BrainBox.Api.serverless_test([OllamaMock()]) as api:
                Chara.Apis.brainbox_api = api
                create_negatives('mock', ('en', 'ru'), 2, folder)
                path = create_negatives('mock', ('en', 'ru'), 2, folder)
            runs = list((folder/'negatives').iterdir())
            phrases = path.read_text().splitlines()
        self.assertEqual(2, len(runs))
        self.assertEqual('what a day', phrases[0])
        self.assertEqual(1, phrases.count('what a day'))
        self.assertIn('phrase 1b', phrases)
        # 2 runs, 2 languages, 2 batches, 2 new phrases in each answer
        self.assertEqual(1 + 2 * 2 * 2 * 2, len(phrases))

    def test_unfinished_run_is_resumed(self):
        with Loc.create_test_folder() as folder:
            unfinished = folder/'negatives'/'$2000-01-01T00:00:00'
            os.makedirs(unfinished)
            with BrainBox.Api.serverless_test([OllamaMock()]) as api:
                Chara.Apis.brainbox_api = api
                create_negatives('mock', ('en',), 1, folder)
            runs = list((folder/'negatives').iterdir())
            has_result = Chara.from_folder(unfinished).has_result
        self.assertEqual([unfinished], runs)
        self.assertTrue(has_result)

    def test_failed_run_is_repeated(self):
        with Loc.create_test_folder() as folder, BrainBox.Api.serverless_test([OllamaMock()]) as api:
            Chara.Apis.brainbox_api = api
            with patch.object(OllamaMock, 'question', side_effect=ValueError('no model')), self.assertRaisesRegex(ValueError, 'no model'):
                create_negatives('mock', ('en',), 1, folder)
            self.assertIn('phrase 1a', create_negatives('mock', ('en',), 1, folder).read_text())


class CreateOptionNegativesTestCase(TestCase):
    def create(self, folder, *templates, languages=('en', 'ru'), model='mock') -> list[str]:
        ollama = OptionOllamaMock()
        with BrainBox.Api.serverless_test([ollama]) as api:
            Chara.Apis.brainbox_api = api
            path = create_option_negatives(list(templates), model, languages, folder)
        self.prompts = [prompt for prompt in ollama.prompts if 'No braces' not in prompt]
        self.command_prompts = [prompt for prompt in ollama.prompts if 'No braces' in prompt]
        self.languages = {phrase['text']: phrase['language'] for phrase in json.loads(path.read_text())}
        self.command_phrases = [phrase for phrase in self.languages if 'turn it off' in phrase]
        return [phrase for phrase in self.languages if phrase not in self.command_phrases]

    def test_phrases_have_the_variable(self):
        with Loc.create_test_folder() as folder:
            phrases = self.create(folder, *TestbedIntents.get_templates())
        # The room and the person, 2 languages
        self.assertEqual(4*len(OPTION_NEGATIVE_WISHES), len(self.prompts))
        self.assertEqual(
            {'is {room} new?', 'is {person} new?', 'was {room} new?', 'was {person} new?'},
            {phrase for phrase in phrases if phrase.endswith('new?')},
        )
        self.assertEqual(len(self.prompts), len([phrase for phrase in phrases if ' times {' in phrase]))
        self.assertEqual(4 + len(self.prompts), len(phrases))
        # The names of the rooms are not in the prompt, the LLM would write them instead of the variable
        prompt = next(prompt for prompt in self.prompts if '`{room}` stands for: the room where the light is turned on\n' in prompt)
        self.assertIn('* Turn on the light in the {room}\n', prompt)
        self.assertNotIn('{person}', prompt)

    def test_variable_without_description(self):
        play = Template(f"Play {VariableDub('song', OptionsDub(['Yesterday', 'Imagine']))}").with_name('play')
        with Loc.create_test_folder() as folder:
            self.create(folder, play, languages=('en',))
        self.assertEqual(len(OPTION_NEGATIVE_WISHES), len(self.prompts))
        self.assertNotIn('stands for', ''.join(self.prompts))

    def test_command_itself_has_its_own_prompts(self):
        with Loc.create_test_folder() as folder:
            self.create(folder, TestbedIntents.call, languages=('en',))
        about_the_command = [prompt for prompt in self.prompts if '{door}' in prompt]
        self.assertEqual(2, len(about_the_command))
        for example in (
            'tells the assistant NOT to do it',
            '"Don\'t open {door}"',
            'somebody has done it already',
            '"I opened {door} yesterday"',
        ):
            self.assertEqual(1, sum(example in prompt for prompt in about_the_command), example)
        for prompt in about_the_command:
            self.assertNotIn('What the person wants', prompt)
            self.assertIn('* Call {person}\n', prompt)

    def test_only_missing_phrases_are_asked_for(self):
        light, call = TestbedIntents.light, TestbedIntents.call
        with Loc.create_test_folder() as folder:
            first = self.create(folder, light, call)
            same = self.create(folder, light, call)
            asked_again = len(self.prompts)
            # "Write to {person}" could be among the first phrases
            changed = self.create(folder, light, call, WRITE)
        self.assertEqual((first, 0), (same, asked_again))
        self.assertEqual(2*len(OPTION_NEGATIVE_WISHES), len(self.prompts))
        self.assertTrue(all('* Write to {person}\n' in prompt for prompt in self.prompts))
        about = {
            variable: [{phrase for phrase in phrases if variable in phrase} for phrases in (first, changed)]
            for variable in ('{room}', '{person}')
        }
        self.assertEqual(about['{room}'][0], about['{room}'][1])
        self.assertEqual({'is {person} new?', 'was {person} new?'}, about['{person}'][0] & about['{person}'][1])
        self.assertEqual(*[len(phrases) for phrases in about['{person}']])

    def test_another_model_is_asked_again(self):
        with Loc.create_test_folder() as folder:
            for model in ('mock', 'another'):
                self.create(folder, TestbedIntents.call, model=model)
                self.assertEqual(2*len(OPTION_NEGATIVE_WISHES), len(self.prompts))

    def test_another_language_is_added(self):
        with Loc.create_test_folder() as folder:
            first = self.create(folder, TestbedIntents.call)
            both = self.create(folder, TestbedIntents.call, languages=('en', 'ru', 'de'))
        self.assertEqual(len(OPTION_NEGATIVE_WISHES), len(self.prompts))
        self.assertEqual(first, [phrase for phrase in both if phrase in first])
        self.assertEqual({'de'}, {self.languages[phrase] for phrase in both if 'times' in phrase and phrase not in first})

    def test_stopped_run_is_resumed(self):
        with Loc.create_test_folder() as folder:
            first = self.create(folder, TestbedIntents.call)
            # As if it was stopped when the LLM had answered, but the answers were not read yet
            run = max((folder/'option-negatives').iterdir())
            for path in (*run.glob('result*'), *run.glob('*/result.cases*')):
                path.unlink()
            self.assertFalse(Chara.from_folder(run).has_result)
            self.assertEqual((first, []), (self.create(folder, TestbedIntents.call), self.prompts))

    def test_failed_requests_are_repeated(self):
        with Loc.create_test_folder() as folder:
            answers = ['- is {person} new?', *[ValueError('no memory')]*(len(OPTION_NEGATIVE_WISHES) - 1)]
            with patch.object(OptionOllamaMock, 'question', side_effect=answers), self.assertRaisesRegex(ValueError, 'no memory'):
                self.create(folder, TestbedIntents.call, languages=('en',))
            phrases = self.create(folder, TestbedIntents.call, languages=('en',))
        self.assertEqual(2 + len(OPTION_NEGATIVE_WISHES), len(phrases))
        self.assertEqual(len(OPTION_NEGATIVE_WISHES), len(self.prompts))

    def test_no_commands_with_options(self):
        with Loc.create_test_folder() as folder:
            self.assertEqual([], self.create(folder, TestbedIntents.good_night))
        self.assertEqual([], self.prompts)

    def test_phrases_about_each_command(self):
        with Loc.create_test_folder() as folder:
            self.create(folder, TestbedIntents.light, TestbedIntents.good_night)
            prompts = self.command_prompts
            # Nothing has changed, so nothing is asked again
            self.create(folder, TestbedIntents.light, TestbedIntents.good_night)
        self.assertEqual(2*2*len(COMMAND_NEGATIVE_WISHES), len(prompts))
        self.assertEqual([], self.command_prompts)
        self.assertEqual(len(prompts), len(self.command_phrases))
        opposite = next(prompt for prompt in prompts if 'the opposite of the command' in prompt)
        its_own, others = opposite.split('The assistant has other commands too')
        self.assertIn('* Turn on the light\n', its_own)
        self.assertIn('* Turn on the light in the {room}\n', its_own)
        self.assertNotIn('Good night', its_own)
        self.assertIn('* Good night\n', others)
        self.assertNotIn('Turn on the light', others)


class TrainUltimateNluTestCase(TestCase):
    def test_negatives_are_trained_and_fingerprinted(self):
        dataset = [dict(text='call Yuki', pattern='call {person}', options=dict(person='Yuki'), intent='call', language='en', values=[])]
        nlu = TrainingMock(NluTrainingReport(0.5))
        ner = TrainingMock(NerTrainingReport(TrainingRunStats(TrainingRun('model', 'nlu-slots', 'guid'), []), 0))
        with Loc.create_test_folder() as folder:
            (folder/'dataset.json').write_text(json.dumps(dataset))
            without_negatives = training_folder(folder)
            (folder/'negatives.txt').write_text('nice weather\n\nwhere is my cup\n')
            with_general_negatives = training_folder(folder)
            (folder/'option-negatives.json').write_text(json.dumps([dict(text='where is {person}', language='en')]))
            with_negatives = training_folder(folder)
            with patch('chara.nlu.scripts.train_ultimate_nlu.NluTrainingPipeline', lambda: nlu), \
                 patch('chara.nlu.scripts.train_ultimate_nlu.NerTrainingPipeline', lambda: ner):
                train_ultimate_nlu(folder)
            trained_in = list((folder/'$training').iterdir())
        self.assertEqual(3, len({without_negatives, with_general_negatives, with_negatives}))
        self.assertEqual([with_negatives], trained_in)
        self.assertEqual((dataset, ['nice weather', 'where is my cup'], [dict(text='where is {person}', language='en')]), nlu.arguments)
        self.assertEqual((dataset, ['nice weather', 'where is Yuki', 'where is my cup']), (ner.arguments[0], sorted(ner.arguments[1])))
        self.assertEqual(['nice weather', 'where is my cup'], ner.arguments[2])

    def test_deployment(self):
        # BrainBox.Api.serverless_test has the default resources folder, with the real lm.binary of the developer
        chroma, resources = ChromaMock(), Loc.create_test_folder()
        with Loc.create_test_folder() as folder, resources, ServerlessTest(registry=ControllerRegistry([chroma], resources.path)) as api:
            for name, content in (
                ('dataset', '[]'),
                ('chroma_collection', '[{"text": "a phrase"}]'),
                ('chroma_options', '[{"text": "a pattern"}]'),
            ):
                (folder/f'{name}.json').write_text(content)
            for name in ('lm.binary', 'slots.gguf'):
                (folder/name).write_text(name)
            self.assertRaises(ValueError, deploy_ultimate_nlu, api, folder)
            nlu = TrainingMock(NluTrainingReport(0.5, deployment_folder=folder))
            ner = TrainingMock(
                NerTrainingReport(TrainingRunStats(TrainingRun('model', 'nlu-slots', 'guid'), []), 0, adapter_file=folder / 'slots.gguf')
            )
            with patch('chara.nlu.scripts.train_ultimate_nlu.NluTrainingPipeline', lambda: nlu), \
                 patch('chara.nlu.scripts.train_ultimate_nlu.NerTrainingPipeline', lambda: ner):
                train_ultimate_nlu(folder)
            deploy_ultimate_nlu(api, folder)
            self.assertEqual({None: [{'text': 'a phrase'}], OPTION_COLLECTION: [{'text': 'a pattern'}]}, chroma.collections)
            self.assertEqual(b'lm.binary', api.resources('WhisperKenLM').read('lm/lm.binary'))
            (adapter,) = api.resources('LlamaLoraServer').list('models', glob=True)
            self.assertTrue(adapter.endswith('lora_adapters/nlu-slots.gguf'))
