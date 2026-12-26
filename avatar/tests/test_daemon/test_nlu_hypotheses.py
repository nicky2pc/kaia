import time
from datetime import timedelta
from enum import Enum
from math import exp
from unittest import TestCase
from unittest.mock import patch
from brainbox import BrainBox, ISelfManagingDecider
from brainbox.deciders import Collector
from foundation_kaia.misc import Loc
from grammatron import Template, VariableDub, TimedeltaDub, OptionsDub, Utterance
from avatar.daemon import (
    BrainBoxService, NLUService, NLUTextEvent, IntentsPack, RecognitionEvent, SoundStreamingStartEvent, SoundStreamingEndEvent,
    STTIntegrationService, TemplatesRecognitionRequest, TextEvent, MAIN_CONTEXT,
)
from avatar.daemon.streaming_stt_service import IntentSource
from avatar.daemon.streaming_stt_service.nlu_hypotheses import Command, Commands, command_probabilities
from avatar.daemon.streaming_stt_service.nlu_service import OPTION_COLLECTION
from avatar.daemon.streaming_stt_service.nlu_slots import intent_label, NO_INTENT
from avatar.messaging import AvatarDaemon, AvatarClient, IMessage
from avatar.messaging.processing.filters import ExceptionFilter, MaxTimeFilter, MessageFoundFilter
from .test_stt_integration import make_streamed_wav


class Day(Enum):
    Today = 0
    Tomorrow = 1


PEOPLE = OptionsDub(dict(Lyudmila='L', Людмила='L', Oleg='O'))
CALL = Template(f"Call {VariableDub('person', PEOPLE)}").with_name('test.Intents.call')
PHOTOS = Template(f"Show the photos of {VariableDub('person', PEOPLE)}").with_name('test.Intents.photos')
DATE = Template('What is the date?', f"What date is {VariableDub('day', OptionsDub(Day))}?").with_name('test.Intents.date')
WEATHER = Template('What is the weather?').with_name('test.Intents.weather')
WAKE = Template(f"Wake {VariableDub('person', PEOPLE)} in {VariableDub('delay', TimedeltaDub())}").with_name('test.Intents.wake')
TEMPLATES = (CALL, PHOTOS, DATE, WEATHER, WAKE)


def _found(word: str, confidence: float, before: str = '', after: str = '') -> dict:
    return dict(word=word, confidence=confidence, heard='heard', before=before, after=after)


def _scores(**by_name: float) -> dict[str, float]:
    return {NO_INTENT if name == 'none' else f'test.Intents.{name}': score for name, score in by_name.items()}


class CommandsTestCase(TestCase):
    def setUp(self):
        self.commands = Commands(TEMPLATES)

    def probabilities(self, of_text: dict[str, float], *found: dict, slots=None, **of_patterns: dict[str, float]) -> dict[Command, float]:
        """`of_patterns` are the scores by the name of the variable"""
        scores = {pattern: of_patterns[next(name for name in of_patterns if name in pattern)] for pattern in self.commands.patterns(list(found))}
        return self.commands.probabilities(of_text, list(found), scores, slots)

    def best(self, *args, **kwargs) -> tuple[Command, float]:
        probabilities = self.probabilities(*args, **kwargs)
        command = max(probabilities, key=probabilities.get)
        return command, probabilities[command]

    def test_text_alone(self):
        for scores, expected in (
            (_scores(weather=0.5), exp(3) / (1 + exp(3))),
            (_scores(weather=0.5, none=0.5), exp(3) / (1 + 2 * exp(3))),
            (_scores(weather=0.5, date=0.2, none=-0.5), exp(3) / (1 + exp(3) + exp(1.2) + exp(-3))),
        ):
            by_command = {Command(intent): score for intent, score in scores.items()}
            self.assertAlmostEqual(expected, command_probabilities(by_command)[Command(WEATHER.get_name())])
            self.assertAlmostEqual(expected, self.commands.probabilities(scores, [], {})[Command(WEATHER.get_name())])
        # The commands of other contexts are not named
        self.assertEqual({Command(NO_INTENT)}, set(self.commands.probabilities({NO_INTENT: 0.9, 'other.Intents.call': 0.9}, None, {})))

    def test_option(self):
        command, probability = self.best(_scores(none=0), _found('Lyudmila', 0.8, 'Call'), person=_scores(call=0.5, photos=-0.5, wake=-1))
        self.assertEqual(Command(CALL.get_name(), 'person', 'L'), command)
        # 5 options, 3 of them are people; the odds of 0.8 are 4
        odds, call, photos, wake = 4 * 5 / 3, exp(3), exp(-3), exp(-6)
        expected = odds * call / (2 * (1 + odds) + (odds + 0.3) * (call + photos + wake))
        self.assertAlmostEqual(expected, probability)
        # The text may be more like the command than the text with the variable
        _, probability = self.best(_scores(none=0, call=0.9), _found('Lyudmila', 0.99, 'Call'), person=_scores(call=0.5, photos=-0.5, wake=-1))
        self.assertGreater(probability, 0.6)

    def test_option_is_only_mentioned(self):
        found = _found('Lyudmila', 0.99, 'I have seen')
        command, probability = self.best(_scores(none=0.5, weather=-0.5), found, person=_scores(call=-0.2, photos=-0.3, wake=-0.9))
        self.assertEqual(Command(NO_INTENT), command)
        self.assertGreater(probability, 0.9)

    def test_option_in_phrase_that_is_not_command(self):
        """"Who is Lyudmila": it is not a command by the text without the name, as "Call Lyudmila" is a command by it"""
        found, person = _found('Lyudmila', 0.99, 'Who is'), dict(call=0.5, photos=-0.5, wake=-1)
        command, _ = self.best(_scores(none=0), found, person=_scores(**person, none=-0.5))
        self.assertEqual(Command(CALL.get_name(), 'person', 'L'), command)
        command, probability = self.best(_scores(none=0), found, person=_scores(**person, none=1))
        self.assertEqual(Command(NO_INTENT), command)
        self.assertGreater(probability, 0.9)

    def test_word_of_another_command(self):
        """"What is the weather tomorrow" is as good as "What is the weather", though there is a command with "tomorrow" """
        without, probability = self.best(_scores(weather=0.5, date=-0.5, none=-0.5))
        found = _found('Tomorrow', 0.99, 'What is the weather')
        command, probability_with_word = self.best(_scores(weather=0.5, date=-0.5, none=-0.5), found, day=_scores(date=-0.4))
        self.assertEqual((without, without), (command, Command(WEATHER.get_name())))
        self.assertAlmostEqual(probability, probability_with_word, delta=0.02)

    def test_word_elsewhere(self):
        """"Call Lyudmila tomorrow" is as good as "Call Lyudmila", even if "tomorrow" looks like a word of a phrase that is not a command"""
        lyudmila, tomorrow = _found('Lyudmila', 0.9, 'Call', 'tomorrow'), _found('Tomorrow', 0.99, 'Call Lumila')
        scores = dict(person=_scores(call=0.8, photos=-0.5, wake=-1, none=0), day=_scores(date=-0.4, none=0.5))
        alone, both = self.probabilities(_scores(none=-0.5), lyudmila, **scores), self.probabilities(_scores(none=-0.5), lyudmila, tomorrow, **scores)
        call = Command(CALL.get_name(), 'person', 'L')
        self.assertGreater(alone[call], 0.9)
        self.assertGreater(both[call], 0.8)

        # But only one word was said at one place, and only one option of a command is meant
        for rival in _found('Tomorrow', 0.99, 'Call', 'tomorrow'), _found('Oleg', 0.99, 'Call Lumila'):
            self.assertLess(self.probabilities(_scores(none=-0.5), lyudmila, rival, **scores)[call], 0.3)

    def test_word_that_was_hardly_found(self):
        """It must not change what is clear without it"""
        call, tomorrow = Command(CALL.get_name(), 'person', 'L'), Command(DATE.get_name(), 'day', Day.Tomorrow)
        person, day = _scores(call=0.8, photos=-0.5, wake=-1, none=-0.5), _scores(date=0.1, none=-0.5)
        for name, scores, found, weak, expected in (
            # It sounds like a word elsewhere, and is an option of the same command as the name
            ('Call Lumila tomorrow', _scores(none=-0.5), [_found('Lyudmila', 0.95, 'Call', 'tomorrow'), _found('Tomorrow', 0.99, 'Call Lumila')],
             _found('Oleg', 0.05, 'Call Lumila'), call),
            # The text without the name does not look like a command, and the word is elsewhere
            ('Call Lumila please', _scores(none=0.6), [_found('Lyudmila', 0.95, 'Call', 'please')], _found('Today', 0.05, 'Call Lumila'), call),
            # A command that has no option here
            ('What is the date Oleg', _scores(date=0.7, none=-0.5), [_found('Oleg', 0.99, 'What is the date')],
             _found('Today', 0.05, 'What is the date'), Command(DATE.get_name())),
        ):
            of_patterns = dict(person=_scores(call=0.8, photos=-0.5, wake=-1, none=-0.5) if 'Call' in name else _scores(call=-0.5), day=day)
            command, probability = self.best(scores, *found, **of_patterns)
            self.assertEqual(expected, command, name)
            self.assertGreater(probability, 0.8, name)
            command, with_weak = self.best(scores, *found, weak, **of_patterns)
            self.assertEqual(expected, command, name)
            self.assertAlmostEqual(probability, with_weak, delta=0.1, msg=name)

        # "Call Tomorrow" is a call of somebody who is not in the list, and not the command with tomorrow
        scores, found = _scores(call=0.8, none=-0.5), _found('Tomorrow', 0.99, 'Call')
        for weak in [], [_found('Oleg', 0.05, 'Call')]:
            self.assertLess(self.probabilities(scores, found, *weak, person=person, day=day)[tomorrow], 0.3)

    def test_option_of_a_short_list(self):
        """The more words the other commands have, the less sure Nemotron is of each one"""
        songs = Template(f"Play {VariableDub('song', OptionsDub([f'Song {i}' for i in range(300)]))}").with_name('test.Intents.song')
        found, of_patterns = [_found('Lyudmila', 0.05, 'Call')], {'Call person': _scores(call=0.8, none=-0.5)}
        for templates, is_said in (([CALL], False), ([CALL, songs], True)):
            probabilities = Commands(templates).probabilities(_scores(none=-0.5), found, of_patterns)
            self.assertEqual(is_said, probabilities[Command(CALL.get_name(), 'person', 'L')] > 0.5)

    def test_very_sure_options(self):
        """Two long titles that differ by one word"""
        found = _found('Lyudmila', 1.0, 'Call'), _found('Oleg', 1 - 1e-10, 'Call')
        command, probability = self.best(_scores(none=-0.5), *found, person=_scores(call=0.8, photos=-0.5, wake=-1))
        self.assertEqual(Command(CALL.get_name(), 'person', 'L'), command)
        self.assertGreater(probability, 0.9)

    def test_command_with_and_without_its_option(self):
        scores = _scores(date=0.6, none=-0.5)
        self.assertEqual(Command(DATE.get_name()), self.best(scores)[0])
        for confidence, day in ((0.9, Day.Tomorrow), (0.1, None)):
            command, _ = self.best(scores, _found('Tomorrow', confidence, 'What date is'), day=_scores(date=0.5))
            self.assertEqual(day, command.value)
        # Without the option, a command that needs it is not named, unless the options were not looked for
        self.assertNotIn(Command(CALL.get_name()), self.commands.probabilities(_scores(call=0.9), [], {}))
        self.assertIn(Command(CALL.get_name()), self.commands.probabilities(_scores(call=0.9), None, {}))

    def test_command_without_the_option_it_needs(self):
        """"Call Ivan" is not another command, though Ivan is not in the list"""
        scores = dict(weather=0.3, none=-0.5)
        self.assertEqual(Command(WEATHER.get_name()), self.best(_scores(**scores))[0])
        command, probability = self.best(_scores(**scores, call=0.9))
        self.assertEqual(Command(CALL.get_name(), is_listed=False), command)
        self.assertGreater(probability, 0.8)

    def test_option_that_the_slots_model_has_read(self):
        """It knows the options in other languages"""
        scores, by_slots = _scores(call=0.7, weather=0.3, none=-0.5), Command(CALL.get_name(), 'person', 'L')
        self.assertEqual(by_slots, self.best(scores, slots=dict(person='Lyudmila'))[0])
        self.assertEqual(Command(DATE.get_name(), 'day', Day.Tomorrow), self.best(_scores(date=0.7), slots=dict(day='Tomorrow'))[0])
        for slots in (dict(person='Ivan'), dict(name='Lyudmila'), dict(person='Lyudmila', name='Lyudmila'), {}):
            self.assertNotIn(by_slots, self.probabilities(scores, slots=slots))

        # If it is found in the sound too, it is the same command
        found, of_patterns = _found('Lyudmila', 0.9, 'Call'), _scores(call=0.7, photos=-0.5, wake=-1)
        command, probability = self.best(scores, found, slots=dict(person='Lyudmila'), person=of_patterns)
        self.assertEqual(by_slots, command)
        self.assertGreater(probability, 0.8)
        # The sound is more reliable
        command, _ = self.best(scores, found, slots=dict(person='Oleg'), person=of_patterns)
        self.assertEqual(by_slots, command)

    def test_commands_with_the_same_options(self):
        found = _found('Oleg', 0.9, 'Show')
        command, probability = self.best(_scores(none=-0.5), found, person=_scores(call=-0.3, photos=0.4, wake=-0.9))
        self.assertEqual(Command(PHOTOS.get_name(), 'person', 'O'), command)
        self.assertGreater(probability, 0.5)
        _, probability = self.best(_scores(none=-0.5), found, person=_scores(call=0.4, photos=0.4, wake=-0.9))
        self.assertLess(probability, 0.5)  # it is not clear which of them was said

    def test_other_commands_have_the_same_options(self):
        """A word was said once, however many commands have it"""
        found, scores = [_found('Lyudmila', 0.9, 'Call'), _found('Oleg', 0.8, 'Call')], _scores(call=0.5, photos=-2, wake=-2, none=-0.2)
        call, *others = [
            Commands(templates).probabilities(_scores(none=-0.5), found, {'Call person': scores})[Command(CALL.get_name(), 'person', 'L')]
            for templates in ([CALL], [CALL, PHOTOS], [CALL, PHOTOS, WAKE])
        ]
        for other in others:
            self.assertAlmostEqual(call, other, 3)

    def test_several_texts_of_an_option(self):
        one, two = _found('Lyudmila', 0.9, 'Call'), _found('Людмила', 0.7, 'Call')
        scores = _scores(call=0.5, photos=-0.5, wake=-1)
        self.assertEqual(self.best(_scores(none=0), one, person=scores), self.best(_scores(none=0), one, two, person=scores))

    def test_another_option_is_heard_beside(self):
        """The options that sound alike share the probability"""
        found = _found('Lyudmila', 0.9, 'Call'), _found('Oleg', 0.9, 'Call')
        _, probability = self.best(_scores(none=-0.5), *found, person=_scores(call=0.8, photos=-0.5, wake=-1))
        self.assertLess(probability, 0.5)

    def test_option_alone(self):
        """It may be an answer to the assistant"""
        found = _found('Lyudmila', 0.99)
        self.assertEqual([], self.commands.patterns([found]))
        self.assertEqual(['person please'], self.commands.patterns([_found('Lyudmila', 0.99, after='please')]))
        for slots in (None, dict(person='Lyudmila')):
            _, probability = self.best(_scores(call=0.6, date=-0.5, none=-0.5), found, slots=slots)
            self.assertLess(probability, 0.3)

    def test_unknown_option_or_command(self):
        self.assertEqual([], self.commands.patterns([_found('Ivan', 0.9, 'Call')]))
        # Chroma was trained when the command did not exist
        probabilities = self.probabilities(_scores(none=-0.5), _found('Oleg', 0.9, 'Call'), person=_scores(photos=-0.5))
        self.assertEqual({NO_INTENT, CALL.get_name(), PHOTOS.get_name(), WAKE.get_name()}, {command.intent for command in probabilities})
        self.assertEqual({0}, {probabilities[Command(template.get_name(), 'person', 'O')] for template in (CALL, WAKE)})


class NemotronMock(ISelfManagingDecider):
    """`second` is what the second model hears, None if it fails"""
    def __init__(self, second: dict | None, delay: float = 0):
        self.second = second
        self.delay = delay
        self.requests = []

    def get_name(self):
        return 'Nemotron'

    def load_model(self, model: str):
        self.requests.append(model)

    def transcribe(self, file, language: str = 'auto', model: str | None = None, expected_words: list[str] | None = None):
        self.requests.append((file, language, model, expected_words))
        time.sleep(self.delay)
        if self.second is None:
            raise ValueError('The model\nis not installed')
        return self.second


class ChromaMock(ISelfManagingDecider):
    """The scores of the texts. An unknown text is not like anything"""
    def __init__(self, scores: dict[str, dict[str, float]], fails: tuple[str | None, ...] = (), slow_text: str | None = None):
        self.scores = scores
        self.fails = fails
        self.slow_text = slow_text

    def get_name(self):
        return 'Chroma'

    def classify(self, texts: list[str], collection_name: str | None = None, by_nearest: bool = False) -> list[dict[str, float]]:
        assert by_nearest == (collection_name == OPTION_COLLECTION)
        if collection_name in self.fails:
            raise ValueError('The collection is empty')
        if self.slow_text in texts:
            time.sleep(4)
        return [{**_scores(call=-1, photos=-1, date=-1, weather=-1, wake=-1, none=0), **self.scores.get(text, {})} for text in texts]


class SlotsMock(ISelfManagingDecider):
    def __init__(self, slots: dict[str, str]):
        self.slots = slots

    def get_name(self):
        return 'LlamaLoraServer'

    def completion(self, task_name: str, prompt: str, max_tokens: int = 32):
        return self.slots[prompt]


SCORES = {'Call person': _scores(call=0.5, none=-0.5), 'What is the weather': _scores(weather=0.5, none=-0.5)}
MISHEARD = 'Cole Lumila'
CALL_LYUDMILA = dict(text='Call Ludmila', found=[_found('Lyudmila', 0.9, 'Call')])


def _run(proc: AvatarDaemon, expected: type, *messages: IMessage) -> IMessage:
    messages = proc.debug(messages, [MessageFoundFilter(expected), ExceptionFilter(), MaxTimeFilter(10)]).messages
    return next(message for message in messages if isinstance(message, expected))


class NLUServiceFlowTestCase(TestCase):
    def recognize(self, text: str, found: list[dict] | None = (), second: dict | None = None, scores=SCORES, slots=None, chroma_fails=(),
                  slow_text: str | None = None, delay: float = 0, duration: float = 0, seconds_after_the_end: float | None = None, is_last: bool = True,
                  **kwargs) -> Utterance | str:
        self.nemotron = NemotronMock(second, delay)
        deciders = [self.nemotron, ChromaMock(scores, chroma_fails, slow_text), Collector(), SlotsMock(slots or {})]
        with BrainBox.Api.serverless_test(deciders) as api:
            proc = AvatarDaemon(AvatarClient.default(), timeout_in_pull_in_seconds=0)
            proc.rules.bind(NLUService(slots_adapter=None if slots is None else 'nlu-slots', **kwargs))
            proc.rules.bind(BrainBoxService(api))
            proc.client.push(NLUService.TrainingCommand([IntentsPack(MAIN_CONTEXT, TEMPLATES)]))
            if seconds_after_the_end is not None:
                proc.client.push(SoundStreamingStartEvent('said.wav'))
                time.sleep(duration)
                proc.client.push(SoundStreamingEndEvent('said.wav', True))
                time.sleep(seconds_after_the_end)
            if not is_last:
                proc.client.push(SoundStreamingStartEvent('next.wav'))
            event = NLUTextEvent('said.wav', text, TemplatesRecognitionRequest(), found=None if found is None else list(found))
            result = _run(proc, RecognitionEvent, event)
        self.assertIsNone(result.error)
        return result.recognition

    def assertCommand(self, template: Template, value: dict, recognition: Utterance | str):
        self.assertIsInstance(recognition, Utterance)
        self.assertEqual((template.get_name(), value), (recognition.template.get_name(), recognition.value))

    def assertHeardAgain(self, expected: bool):
        requests = [request for request in self.nemotron.requests if request != 'offline']
        self.assertEqual([('said.wav', 'auto', 'offline', ['Lyudmila', 'Людмила', 'Oleg', 'Today', 'Tomorrow'])] if expected else [], requests)

    def test_command_with_an_option(self):
        self.assertCommand(CALL, dict(person='L'), self.recognize('Call Lumila', [_found('Lyudmila', 0.9, 'Call')]))
        self.assertEqual(['offline'], self.nemotron.requests)  # it is loaded, but not asked

    def test_command_without_options(self):
        self.assertCommand(WEATHER, {}, self.recognize('What is the weather'))
        self.assertHeardAgain(False)

    def test_second_model(self):
        self.assertCommand(CALL, dict(person='L'), self.recognize(MISHEARD, second=CALL_LYUDMILA))
        self.assertHeardAgain(True)
        self.assertCommand(WEATHER, {}, self.recognize('What is the whether', second=dict(text='What is the weather', found=[])))

    def test_only_the_second_model_hears(self):
        self.assertCommand(CALL, dict(person='L'), self.recognize('', second=CALL_LYUDMILA, seconds_after_the_end=0))
        self.assertHeardAgain(True)
        # Chroma finds some command in an empty text too
        self.assertEqual('', self.recognize('', second=dict(text='', found=[]), scores={'': _scores(weather=0.9)}, seconds_after_the_end=0))

    def test_noise_does_not_delay_the_next_recording(self):
        for text, expected in (('', False), (MISHEARD, True)):
            self.recognize(text, second=CALL_LYUDMILA, seconds_after_the_end=0, is_last=False)
            self.assertHeardAgain(expected)

    def test_second_model_does_not_help(self):
        self.assertEqual(MISHEARD, self.recognize(MISHEARD, second=dict(text='Coal', found=[])))
        self.assertEqual(MISHEARD, self.recognize(MISHEARD, second=dict(text='', found=[]), scores={'': _scores(weather=0.9)}))
        self.assertEqual(MISHEARD, self.recognize(MISHEARD, second=None))

    def test_log_of_a_failure(self):
        with patch('avatar.daemon.streaming_stt_service.nlu_service.logger') as logger:
            self.recognize(MISHEARD, second=None)
            self.assertIn('is not installed', logger.warning.call_args.args[0])
            self.recognize(MISHEARD, second=CALL_LYUDMILA, chroma_fails=(None,))
            self.assertIn('The collection is empty', logger.warning.call_args.args[0])

    def test_second_model_is_not_asked(self):
        for case, kwargs in (
            ('typed', dict(found=None)),
            ('turned off', dict(second_model=None)),
        ):
            with self.subTest(case):
                self.assertEqual(MISHEARD, self.recognize(MISHEARD, second=CALL_LYUDMILA, **kwargs))
                self.assertHeardAgain(False)

    def test_long_recording_is_not_heard_again(self):
        with patch.object(NLUService, 'LONGEST_COMMAND', timedelta(seconds=0.5)):
            for duration, expected in ((0, True), (0.7, False)):
                self.recognize(MISHEARD, second=CALL_LYUDMILA, duration=duration, seconds_after_the_end=0)
                self.assertHeardAgain(expected)

    def test_second_model_is_late(self):
        self.assertEqual(MISHEARD, self.recognize(MISHEARD, second=CALL_LYUDMILA, delay=4, second_model_time_limit=2))
        self.assertHeardAgain(True)

    def test_meaning_of_the_second_text_is_late(self):
        recognition = self.recognize(MISHEARD, second=CALL_LYUDMILA, slow_text=CALL_LYUDMILA['text'], second_model_time_limit=2)
        self.assertEqual(MISHEARD, recognition)

    def test_time_is_counted_from_the_end_of_the_recording(self):
        self.assertEqual(MISHEARD, self.recognize(MISHEARD, second=CALL_LYUDMILA, seconds_after_the_end=1, second_model_time_limit=1))
        self.assertHeardAgain(False)
        self.assertCommand(CALL, dict(person='L'), self.recognize(MISHEARD, second=CALL_LYUDMILA, seconds_after_the_end=0))

    def test_cancelled_recording(self):
        service = NLUService()
        for success, expected in ((False, 0), (True, 1)):
            service.on_recording_started(SoundStreamingStartEvent('said.wav').ensure_envelop())
            service.on_recording_ended(SoundStreamingEndEvent('said.wav', success).ensure_envelop())
            self.assertEqual((expected, expected), (len(service.recordings_started), len(service.recordings_ended)))

    def test_other_variables_are_from_the_slots_model(self):
        text, found = 'Wake Lumila in 5 minutes', [_found('Lyudmila', 0.9, 'Wake', 'in 5 minutes')]
        scores = {'Wake person in 5 minutes': _scores(wake=0.5)}
        for slots, expected in (
            ('\nintent: Intents.wake\nperson: Lumila\ndelay: 5m', dict(person='L', delay=timedelta(minutes=5))),
            ('\nintent: Intents.wake\nperson: Lumila', None),
            ('\nintent: Intents.wake\nwhen: 5m', None),
            ('five minutes', None),
            (None, None),
        ):
            recognition = self.recognize(text, found, scores=scores, slots=slots and {text: slots}, second_model=None)
            self.assertEqual(expected, recognition.value if isinstance(recognition, Utterance) else None)

    def test_option_of_the_text(self):
        """If the options were not looked for in the sound, or Chroma does not know the phrases with them, they are from the slots model"""
        text, scores, slots = 'Call Lyudmila', {'Call Lyudmila': _scores(call=0.5, none=-0.5)}, {'Call Lyudmila': '\nperson: Lyudmila'}
        self.assertCommand(CALL, dict(person='L'), self.recognize(text, None, scores=scores, slots=slots))
        found = [_found('Oleg', 0.99, 'Call')]
        self.assertCommand(CALL, dict(person='L'), self.recognize(text, found, scores=scores, slots=slots, chroma_fails=(OPTION_COLLECTION,)))

    def test_option_in_another_language(self):
        text, scores = 'Позвони Лене', {'Позвони Лене': _scores(call=0.5, none=-0.5)}
        self.assertCommand(CALL, dict(person='L'), self.recognize(text, [], scores=scores, slots={text: '\nperson: Lyudmila'}, second_model=None))
        self.assertEqual(text, self.recognize(text, [], scores=scores, slots={text: '\nperson: Лене'}, second_model=None))

    def test_failed_chroma(self):
        found = [_found('Lyudmila', 0.9, 'Call')]
        self.assertEqual('Call Lumila', self.recognize('Call Lumila', found, chroma_fails=(None,)))

    def test_intent_sources(self):
        text, found = 'Call Lumila', [_found('Lyudmila', 0.9, 'Call')]
        call = CALL, dict(person='L')
        for source, template, scores, expected in (
            (IntentSource.LORA, CALL, {}, call),
            (IntentSource.LORA, WEATHER, SCORES, (WEATHER, {})),
            (IntentSource.AGREEMENT, CALL, {'Call person': _scores(call=-0.1, none=-0.5)}, call),
            (IntentSource.AGREEMENT, PHOTOS, SCORES, None),
            (IntentSource.AGREEMENT, CALL, {'Call person': _scores(call=-0.5, none=0.5)}, None),
            (IntentSource.CHROMA, PHOTOS, SCORES, call),
        ):
            with self.subTest(source=source, named=template.get_name()):
                slots = {text: f'\nintent: {intent_label(template.get_name())}'}
                recognition = self.recognize(text, found, None, scores, slots, intent_source=source, second_model=None)
                if expected is None:
                    self.assertEqual(text, recognition)
                else:
                    self.assertCommand(*expected, recognition)

    def test_name_that_is_not_in_the_list(self):
        """A name of the list is a little like it"""
        found, slots = [_found('Lyudmila', 0.05, 'Call')], {'Call mom': f'\nintent: {intent_label(CALL.get_name())}\nperson: mom'}
        scores = {'Call mom': _scores(call=0.6, none=-0.4), 'Call person': _scores(call=0.9, none=-0.4)}
        for source in IntentSource.ALL:
            with self.subTest(source=source):
                self.assertEqual('Call mom', self.recognize('Call mom', found, None, scores, slots, intent_source=source, second_model=None))


class LateSecondModelTestCase(TestCase):
    def test_text_is_not_lost(self):
        """STTIntegrationService gives the text in time, though the second model has not answered"""
        with Loc.create_test_folder() as folder:
            (folder/'said.wav').write_bytes(make_streamed_wav())
            with BrainBox.Api.serverless_test([NemotronMock(CALL_LYUDMILA, 4), ChromaMock({}), Collector()]) as api:
                proc = AvatarDaemon(AvatarClient.default(), timeout_in_pull_in_seconds=0, time_tick_interval_in_seconds=0.05)
                proc.rules.bind(STTIntegrationService(folder, results_timeout_in_seconds=3))
                proc.rules.bind(NLUService(second_model_time_limit=1))
                proc.rules.bind(BrainBoxService(api))
                result = _run(
                    proc, TextEvent, NLUService.TrainingCommand([IntentsPack(MAIN_CONTEXT, TEMPLATES)]),
                    SoundStreamingStartEvent('said.wav'), SoundStreamingEndEvent('said.wav', True),
                    NLUTextEvent('said.wav', MISHEARD, TemplatesRecognitionRequest(), found=[]),
                )
        self.assertEqual(MISHEARD, result.text)
