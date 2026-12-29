import json
import random
from pathlib import Path
from enum import Enum
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from brainbox import BrainBox
from brainbox.deciders import Ollama
from brainbox.framework import ISelfManagingDecider
from grammatron import Template, OptionsDub, CardinalDub, OrdinalDub, PluralAgreement, DeCasus, DeArticleType
from foundation_kaia.marshalling import FileLike
from foundation_kaia.misc import Loc
from chara.common import Chara, CaseCollection, CasePrioritization
from chara.common.pipelines.case_prioritization import PrioritizationItem
from chara.paraphrasing.common import Paraphrase
from chara.nlu.datasets.text_dataset import TextDatasetPipeline, TextDatasetCase, TextDatasetFingerprint, TextDatasetPrioritization
from chara.nlu.scripts import create_dataset


class Day(Enum):
    Today = 0
    Tomorrow = 1


class TextDatasetExportTestCase(TestCase):
    def test_options_are_the_values_of_the_original_template(self):
        original = Template(f"Call {OptionsDub(['Yuki', 'Sakura']).as_variable('person')}").with_name('Intents.call')
        # As after the paraphrasing into Russian: the options are said in Russian
        dub = OptionsDub(['Yuki', 'Sakura'])
        dub.value_to_strs['Yuki'] = ['Юки']
        dub.value_to_strs['Sakura'] = ['Сакуре']
        translated = Template(ru=f"Позвони {dub.as_variable('person')}")
        case = SimpleNamespace(original_template=original, resulting_template=translated, target_language_code='ru')

        random.seed(0)
        records = TextDatasetPipeline.export([case], 30)

        text_to_value = {r['text']: r['values'][0]['value'] for r in records}
        self.assertEqual({'Позвони Юки': 'Yuki', 'Позвони Сакуре': 'Sakura'}, text_to_value)
        self.assertEqual({'Intents.call'}, {r['intent'] for r in records})
        self.assertEqual({'ru'}, {r['language'] for r in records})

    def test_enum_options(self):
        original = Template(f"What date is {OptionsDub(Day).as_variable('delta')}?").with_name('Intents.date')
        dub = OptionsDub(Day)
        dub.value_to_strs[Day.Today] = ['сегодня']
        dub.value_to_strs[Day.Tomorrow] = ['завтра']
        translated = Template(ru=f"Какое число {dub.as_variable('delta')}?")
        case = SimpleNamespace(original_template=original, resulting_template=translated, target_language_code='ru')

        random.seed(0)
        records = TextDatasetPipeline.export([case], 20)

        text_to_value = {r['text']: r['values'][0]['value'] for r in records}
        english = OptionsDub(Day)
        self.assertEqual({'Какое число сегодня?': english.to_str(Day.Today), 'Какое число завтра?': english.to_str(Day.Tomorrow)},
                         text_to_value)

    def test_pattern_has_the_names_of_the_variables_instead_of_the_options(self):
        person, minutes = OptionsDub(['Yuki', 'Sakura']).as_variable('person'), CardinalDub(5, 6).as_variable('minutes')
        original = Template(f'Call {person} in {minutes} minutes', 'Call somebody').with_name('Intents.call')
        cases = [
            SimpleNamespace(original_template=original, resulting_template=Template(ru=text), target_language_code='ru')
            for text in (f'Набери {person}, жду {minutes} минут', 'Позвони кому-нибудь')
        ]
        records = TextDatasetPipeline.export(cases, 20)

        patterns = {r['text']: r.get('pattern') for r in records}
        self.assertEqual(
            {
                **{
                    f'Набери {name}, жду {number} минут': f'Набери {{person}}, жду {number} минут'
                    for name in ('Yuki', 'Sakura')
                    for number in ('пять', 'шесть', '5', '6')
                },
                'Позвони кому-нибудь': 'Позвони кому-нибудь',
            },
            patterns,
        )

    def test_option_in_an_agreement_stays_in_the_pattern(self):
        amount, fruit = CardinalDub(2, 3).as_variable('amount'), OptionsDub(['apple']).as_variable('fruit')
        buy = Template(f'Buy {PluralAgreement(amount, fruit)}').with_name('Intents.buy')
        records = TextDatasetPipeline.export(
            [SimpleNamespace(original_template=buy, resulting_template=buy, target_language_code='en')], 20
        )
        self.assertEqual({'Buy two apples', 'Buy three apples', 'Buy 2 apples', 'Buy 3 apples'}, {r['text'] for r in records})
        self.assertTrue(all(r['pattern'] == r['text'] for r in records))

    def test_ordinals_in_digits(self):
        index = OrdinalDub(1, 2).as_variable('index')
        original, russian = Template(f'Stop the {index} alarm').with_name('Intents.stop'), Template(ru=f'Выключи {index} будильник')
        records = TextDatasetPipeline.export(
            [SimpleNamespace(original_template=original, resulting_template=russian, target_language_code='ru')], 20
        )
        self.assertEqual({
            ('Выключи первый будильник', 'first'), ('Выключи будильник номер 1', 'first'),
            ('Выключи второй будильник', 'second'), ('Выключи будильник номер 2', 'second'),
        }, {(r['text'], r['values'][0]['value']) for r in records})
        self.assertTrue(all(r['pattern'] == r['text'] for r in records))
        for language, template, text in (
            ('en', f'Stop the {index} alarm, please', 'Stop the alarm number 1, please'),
            ('de', f'Mach den {index} Wecker aus', 'Mach den Wecker Nummer 1 aus'),
            ('de', f'Mach den {index} aus', 'Mach den Nummer 1 aus'),  # no noun
            ('en', f'Stop the {index} please', 'Stop the number 1 please'),
            ('en', f'Remove the {index} from the list', 'Remove the number 1 from the list'),
            ('ru', f'Выключи {index} на кухне', 'Выключи номер 1 на кухне'),
            ('fr', f'Arrête le {index} réveil', 'Arrête le 1 réveil'),
        ):
            case = SimpleNamespace(
                original_template=original, resulting_template=Template(**{language: template}), target_language_code=language
            )
            self.assertIn(text, [r['text'] for r in TextDatasetPipeline.export([case], 20)])

    def test_number_that_is_not_an_ordinal_stays(self):
        lamp = Template(f"Turn on lamp number {CardinalDub(2, 3).as_variable('lamp')} upstairs").with_name('Intents.light')
        records = TextDatasetPipeline.export(
            [SimpleNamespace(original_template=lamp, resulting_template=lamp, target_language_code='en')], 20
        )
        self.assertEqual({f'Turn on lamp number {number} upstairs' for number in ('two', 'three', '2', '3')}, {r['text'] for r in records})

    def test_german_articles(self):
        room = OptionsDub(['Flur', 'Küche', 'Bad']).as_variable('room').grammar.de(DeCasus.DATIV, article_type=DeArticleType.WEAK)
        for template, texts in (
            (f'Licht im {room} an', {'Licht im Flur an', 'Licht in der Küche an', 'Licht im Bad an'}),
            (f'Im {room} Licht an', {'Im Flur Licht an', 'In der Küche Licht an', 'Im Bad Licht an'}),
            (f'Licht zum {room}', {'Licht zum Flur', 'Licht zur Küche', 'Licht zum Bad'}),
            (f'Licht in {room}', {'Licht in dem Flur', 'Licht in der Küche', 'Licht in dem Bad'}),
        ):
            template = Template(de=template).with_name('Intents.light')
            records = TextDatasetPipeline.export(
                [SimpleNamespace(original_template=template, resulting_template=template, target_language_code='de')], 20
            )
            self.assertEqual(texts, {r['text'] for r in records})
            self.assertEqual({'dem Flur', 'der Küche', 'dem Bad'}, {r['options']['room'] for r in records})

    def test_export_is_deterministic(self):
        template = Template(f"Call {OptionsDub(['Yuki', 'Sakura', 'Ren']).as_variable('person')}").with_name('Intents.call')
        case = SimpleNamespace(original_template=template, resulting_template=template, target_language_code='en')

        random.seed(1)
        state = random.getstate()
        records = TextDatasetPipeline.export([case], 30)
        self.assertEqual(state, random.getstate())

        random.seed(2)
        self.assertEqual(records, TextDatasetPipeline.export([case], 30))


class TextDatasetFingerprintTestCase(TestCase):
    def test_fingerprint(self):
        template = Template(
            f"Call {OptionsDub(['Yuki', 'Sakura']).as_variable('person')}",
            "Call somebody",
        ).with_name('Intents.call')
        cases = Paraphrase([TextDatasetCase(template, 'de', 'neutral')]).prepare()
        self.assertEqual(
            {
                TextDatasetFingerprint('Intents.call', 'person', 'de', 'neutral', ('Call {person}',)),
                TextDatasetFingerprint('Intents.call', '', 'de', 'neutral', ('Call somebody',)),
            },
            {case.to_fingerprint() for case in cases.cases}
        )


def _prepared_cases(templates, languages, moods) -> list[TextDatasetCase]:
    return list(Paraphrase([
        TextDatasetCase(template, language, mood)
        for mood in moods
        for language in languages
        for template in templates
    ]).prepare().cases)


def _write_finished_run(run: Path, cases: list[TextDatasetCase]):
    for case in cases:
        case.resulting_template = case.original_template

    def paraphrase():
        return cases

    Chara.start(run)
    Chara.call(paraphrase)()


CALL = Template("Call Yuki").with_name('Intents.call')
STOP = Template("Stop").with_name('Intents.stop')


class OllamaMock(ISelfManagingDecider):
    def __init__(self, phrases: tuple[str, ...]):
        self.phrases = phrases

    def get_name(self):
        return 'Ollama'

    def question(
        self, prompt: str, system_prompt: str | None = None, options: Ollama.Options | None = None, image: FileLike | None = None
    ) -> str:
        return '\n'.join(f'- {phrase}' for phrase in self.phrases)


class TextDatasetRestorationTestCase(TestCase):
    NAMES = 'Naruto', 'Sakura', 'Yuki'
    PERSON, ROOM = OptionsDub(NAMES).as_variable('person'), OptionsDub(['kitchen']).as_variable('room')

    def create(self, template: str, *phrases: str) -> list[str]:
        """The patterns of the phrases of the LLM that got into the dataset"""
        random.seed(0)  # all the names are among the examples, the first two are in the prompt
        with Loc.create_test_folder() as folder, BrainBox.Api.serverless_test([OllamaMock(phrases)]) as api:
            Chara.Apis.brainbox_api = api
            path = create_dataset([Template(template).with_name('Intents.test')], 'mock', 1, folder, ('en',), ('neutral',))
            return [record['pattern'] for record in json.loads(path.read_text())]

    def test_only_variable_is_restored(self):
        patterns = self.create(
            f'Call {self.PERSON}', 'Phone {person}', 'Phone {Name}', 'Phone {{person}}', *(f'Ring {name}' for name in self.NAMES)
        )
        self.assertEqual(['Phone {person}'] * 3 + ['Ring {person}'] * 2, patterns)

    def test_right_phrases_stay(self):
        phrases = [f'Not {name}, call {{person}}' for name in self.NAMES]
        self.assertEqual(phrases, self.create(f'Call {self.PERSON}', *phrases))

    def test_unclear_phrases_are_dropped(self):
        not_names = [text.format(name) for name in self.NAMES for text in ('Ring {}s', 'Ring X-{}', 'Ring {}-X')]
        for template, right, *unclear in (
            (f'Call {self.PERSON}', 'Phone {person}', 'Ring them up', '{Person}, {name}', *not_names),
            (
                f'Call {self.PERSON} to the {self.ROOM}',
                '{person}, go to the {room}',
                'Go to the {room}, {Person}',
                'Go to the kitchen, {person}',
            ),
        ):
            with self.subTest(right):
                self.assertEqual([right], self.create(template, right, *unclear))

    def test_agreement_is_not_restored(self):
        minutes = PluralAgreement(CardinalDub(2, 2).as_variable('minutes'), 'minute')
        patterns = self.create(f'Wake me in {minutes}', 'Get me up in {minutes+minute}', 'Get me up in {minutes} minutes')
        self.assertEqual(['Get me up in two minutes'], patterns)

    def test_replies_of_the_assistant_are_not_changed(self):
        case = Paraphrase([Paraphrase.Case(Template(f'I called {self.PERSON}').with_name('Replies.test'), 'en')]).prepare().cases[0]
        with self.assertRaises(ValueError):
            case.restore_template('I rang up {Person}')


class TextDatasetPrioritizationTestCase(TestCase):
    def collect(self, positives_folder: Path, cases: list[TextDatasetCase]) -> dict:
        items = {case.to_fingerprint(): PrioritizationItem(case.to_fingerprint(), [case]) for case in cases}
        TextDatasetPrioritization(positives_folder, CasePrioritization.Strategy.only_new, 100).collect_statistics(items)
        return {fingerprint.language: item.existing for fingerprint, item in items.items()}

    def test_existing_counts_finished_runs_only(self):
        with Loc.create_test_folder() as folder:
            _write_finished_run(folder/'$1', _prepared_cases([CALL], ['en'], ['neutral']))
            _write_finished_run(folder/'$2', _prepared_cases([CALL], ['en'], ['neutral']))
            (folder/'$3').mkdir()
            self.assertEqual({'en': 2, 'de': 0}, self.collect(folder, _prepared_cases([CALL], ['en', 'de'], ['neutral'])))

    def test_missing_folder(self):
        with Loc.create_test_folder() as folder:
            self.assertEqual({'en': 0}, self.collect(folder/'positives', _prepared_cases([CALL], ['en'], ['neutral'])))

    def test_only_new_selects_new_language_and_template(self):
        with Loc.create_test_folder() as folder:
            _write_finished_run(folder/'positives'/'$1', _prepared_cases([CALL], ['en'], ['neutral']))
            prioritization = TextDatasetPrioritization(folder/'positives', CasePrioritization.Strategy.only_new, 100)
            Chara.start(folder/'run')
            selected = prioritization(CaseCollection(_prepared_cases([CALL, STOP], ['en', 'de'], ['neutral'])))
            self.assertEqual(
                {('Intents.call', 'de'), ('Intents.stop', 'en'), ('Intents.stop', 'de')},
                {(case.to_fingerprint().template_name, case.to_fingerprint().language) for case in selected.successes}
            )

    def test_create_dataset_without_new_cases_does_not_paraphrase(self):
        with Loc.create_test_folder() as folder:
            _write_finished_run(folder/'positives'/'$1', _prepared_cases([CALL], ['en'], ['neutral']))
            # No BrainBox here: the pipeline would fail if it got to the paraphrasing
            path = create_dataset([CALL], folder=folder, languages=('en',), moods=('neutral',))
            records = json.loads(path.read_text())
            self.assertEqual(
                [dict(text='Call Yuki', pattern='Call Yuki', options={}, intent='Intents.call', values=[], language='en')], records
            )
            self.assertEqual(2, len([run for run in (folder/'positives').iterdir() if run.is_dir()]))

    def test_only_what_the_commands_have_now_stays(self):
        with Loc.create_test_folder() as folder:
            _write_finished_run(folder/'positives'/'$1', _prepared_cases([CALL, STOP], ['en', 'de'], ['neutral']))
            changed = Template('Ring Yuki').with_name('Intents.call')
            with BrainBox.Api.serverless_test([OllamaMock(('Phone Yuki',))]) as api:
                Chara.Apis.brainbox_api = api
                path = create_dataset([changed, STOP], 'mock', folder=folder, languages=('en',), moods=('neutral',))
            self.assertEqual(['Stop', 'Phone Yuki'], [record['text'] for record in json.loads(path.read_text())])

    def test_run_goes_on_when_the_model_is_there(self):
        with Loc.create_test_folder() as folder:
            arguments = dict(model='mock', folder=folder, languages=('en',), moods=('neutral',))
            with BrainBox.Api.serverless_test([OllamaMock(('Ring Yuki',))]) as api:
                Chara.Apis.brainbox_api = api
                with (
                    patch.object(OllamaMock, 'question', side_effect=ValueError('no model')),
                    self.assertRaisesRegex(Exception, 'no model'),
                ):
                    create_dataset([CALL], **arguments)
                path = create_dataset([CALL], **arguments)
            self.assertEqual(['Ring Yuki'], [record['text'] for record in json.loads(path.read_text())])
