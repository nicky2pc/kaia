import re
from dataclasses import replace
from datetime import timedelta
from enum import Enum
from math import exp
from typing import Iterable
from unittest import TestCase
from brainbox import BrainBox, ISelfManagingDecider
from grammatron import Template, VariableDub, TimedeltaDub, CardinalDub, OptionsDub, PluralAgreement, Utterance
from avatar.daemon import (
    BrainBoxService, NLUService, NLUTextEvent, IntentsPack, RecognitionEvent, TemplatesRecognitionRequest, MAIN_CONTEXT,
)
from avatar.daemon.streaming_stt_service import IntentSource
from avatar.daemon.streaming_stt_service.nlu_hypotheses import (
    Candidate, VoiceCommand, VoiceCommands, needs_option, option_variable, share_options, template_options, template_phrases,
    template_words,
)
from avatar.daemon.streaming_stt_service.nlu_service import OPTION_COLLECTION
from avatar.daemon.streaming_stt_service.nlu_slots import intent_label, NO_INTENT
from avatar.daemon.streaming_stt_service.nlu_text_event import HeardOption, HeardText
from avatar.messaging import AvatarDaemon, AvatarClient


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
CALL_LYUDMILA, CALL_OLEG = VoiceCommand(CALL.get_name(), 'person', 'L'), VoiceCommand(CALL.get_name(), 'person', 'O')


class TemplateOptionsTestCase(TestCase):
    def test_options(self):
        self.assertEqual(('day', {'Today': Day.Today, 'Tomorrow': Day.Tomorrow}), (option_variable(DATE), template_options(DATE)))
        self.assertEqual({'Lyudmila': 'L', 'Людмила': 'L', 'Oleg': 'O'}, template_options(CALL))
        sleep = Template(f"Sleep for {VariableDub('delay', TimedeltaDub())}")
        for template in (WEATHER, sleep):
            self.assertEqual((None, {}), (option_variable(template), template_options(template)))

    def test_options_of_all_the_languages(self):
        template = Template(
            en=f"Play {VariableDub('style', OptionsDub(dict(Jazz=1, Blues=2)))}",
            ru=f"Поставь {VariableDub('style', OptionsDub(dict(Джаз=1, Блюз=2)))}",
        )
        self.assertEqual({'Jazz': 1, 'Blues': 2, 'Джаз': 1, 'Блюз': 2}, template_options(template))

    def test_list_in_one_language_only(self):
        template = Template(
            en=f"Play {VariableDub('song', OptionsDub(['Yesterday']))}", ru=f"Поставь песню {VariableDub('song', CardinalDub(1, 10))}",
        )
        self.assertEqual({'Yesterday': 'Yesterday'}, template_options(template))

    def test_several_variables_with_options(self):
        introduce = Template(f"Introduce {VariableDub('one', PEOPLE)} to {VariableDub('other', PEOPLE)}")
        self.assertEqual((None, {}, False), (option_variable(introduce), template_options(introduce), needs_option(introduce)))

    def test_option_inside_an_agreement(self):
        fruit = VariableDub('fruit', OptionsDub(['apple', 'pear']))
        buy = Template(f"Buy {PluralAgreement(VariableDub('amount', CardinalDub(1, 100)), fruit)}")
        self.assertEqual(({}, False), (template_options(buy), needs_option(buy)))

    def test_words(self):
        self.assertEqual({'what', 'is', 'the', 'date', 'today', 'tomorrow'}, template_words(DATE))
        self.assertEqual({'wake', 'in', 'lyudmila', 'людмила', 'oleg'}, template_words(WAKE))

    def test_needs_option(self):
        self.assertEqual([True, True, False, False], [needs_option(template) for template in (CALL, WAKE, DATE, WEATHER)])

    def test_phrases(self):
        """Those without variables, and with the option only"""
        self.assertEqual(['What is the date?', 'What date is *?'], template_phrases(DATE))
        self.assertEqual([], template_phrases(WAKE))
        room, minutes = VariableDub('room', OptionsDub(['kitchen', 'hall'])), VariableDub('minutes', CardinalDub(1, 60))
        light = Template(
            f'Turn on the light in the {room}, please', f'Turn on the light in the {room} for {minutes} minutes', f'{room}, then {room}'
        )
        self.assertEqual(['Turn on the light in the *, please'], template_phrases(light))
        in_two_languages = Template(en=f'Turn on the light in the {room}', de='Mach das Licht an')
        self.assertEqual(['Turn on the light in the *', 'Mach das Licht an'], template_phrases(in_two_languages))
        # Otherwise the command would be counted twice
        self.assertEqual(['Radio *'], template_phrases(Template(en=f'Radio {room}', de=f'Radio {room}')))


def _heard(text: str, *found: HeardOption, probability: float = 1) -> HeardText:
    return HeardText(text, probability, ['en'], list(found))


def _word(word: str | None, confidence: float, text: str, phrase: str | None = None) -> HeardOption:
    """As GigaAM gives it. `text` is what was heard, the word, or the phrase without a word, is instead of the part in the brackets"""
    before, heard, after = (part.strip(' ,.?') for part in re.fullmatch(r'(.*)\[(.*)\](.*)', text).groups())
    return HeardOption(word, phrase, confidence, before, heard, after)


def _scores(**by_name: float) -> dict[str, float]:
    return {NO_INTENT if name == 'none' else f'test.Intents.{name}': score for name, score in by_name.items()}


def _odds(confidence: float) -> float:
    return confidence / (1 - confidence)


class CommandsTestCase(TestCase):
    def compare(
            self, scores: dict[str, dict[str, float]], *heard: HeardText, templates=TEMPLATES, familiarity: Iterable[float] = ()
    ) -> dict[VoiceCommand, float]:
        """The probabilities of the commands, the first one is the best. `scores` are by the texts for Chroma"""
        commands = VoiceCommands(templates)
        hearings = [commands.read(text) for text in heard]
        for hearing, share in zip(hearings, familiarity):
            hearing.familiarity = share
        for hearing in hearings:
            for reading in hearing.readings:
                reading.scores = {} if reading.text is None else scores[reading.text]
        candidates = commands.compare(hearings)
        self.shares = {candidate.command: candidate.share for candidate in candidates}
        self.texts = {candidate.command: candidate.text for candidate in candidates}
        self.readings = {candidate.command: candidate.reading for candidate in candidates}
        return {candidate.command: candidate.probability for candidate in candidates}

    def assertBest(self, command: VoiceCommand, probabilities: dict[VoiceCommand, float], more_than: float = 0.5):
        best = next(iter(probabilities))
        self.assertEqual(command, best)
        self.assertGreater(probabilities[best], more_than)

    def test_text_alone(self):
        for scores, expected in (
            (_scores(weather=0.5), exp(3) / (1 + exp(3))),
            (_scores(weather=0.5, none=0.5), exp(3) / (1 + 2 * exp(3))),
            (_scores(weather=0.5, date=0.2, none=-0.5), exp(3) / (1 + exp(3) + exp(1.2) + exp(-3))),
        ):
            probabilities = self.compare({'What is the weather': scores}, _heard('What is the weather'))
            self.assertAlmostEqual(expected, probabilities[VoiceCommand(WEATHER.get_name())])
        # The commands of other contexts are not named
        self.assertEqual({VoiceCommand(NO_INTENT)}, set(self.compare({'Yes': {NO_INTENT: 0.9, 'other.Intents.yes': 0.9}}, _heard('Yes'))))

    def test_score_over_one(self):
        """The known phrases of a command have 1, so a greater score does not make it surer"""
        scores = {'Call Lyudmila': _scores(call=0.9), 'Call X': _scores(call=0.9), 'Call lewd mila': _scores(call=1.5)}
        heard = (
            _heard('Call Lyudmila', _word('Lyudmila', 0.98, 'Call [Lyudmila]'), probability=0.6),
            _heard('Call lewd mila', probability=0.4),
        )
        self.assertBest(CALL_LYUDMILA, self.compare(scores, *heard), 0.7)

    def test_option(self):
        scores = {'Call Lumila': _scores(none=0), 'Call X': _scores(call=0.5, photos=-0.5, none=-0.5)}
        probabilities = self.compare(scores, _heard('Call Lumila', _word('Lyudmila', 0.8, 'Call [Lumila]')))
        # There are 5 options, and 3 of them are people
        odds = _odds(0.8) * 5 / 3
        call, photos, wake = (odds / (1 + odds) * exp(6 * score) for score in (0.5, -0.5, -1))  # nothing is known about the last one
        none = (exp(0) + odds * exp(-3)) / (1 + odds)
        self.assertAlmostEqual(call / (1 + call + photos + wake + none), probabilities[CALL_LYUDMILA])
        self.assertAlmostEqual(none / (1 + call + photos + wake + none), probabilities[VoiceCommand(NO_INTENT)])

    def test_option_that_names_the_command(self):
        """"Play X from the beginning" may be about anything, and "Play Matrix from the beginning" is about a film"""
        film = Template(f"Play the film {VariableDub('film', OptionsDub(['Matrix']))}").with_name('test.Intents.film')
        radio = Template(f"Play the radio {VariableDub('station', OptionsDub(['Jazz']))}").with_name('test.Intents.radio')
        for with_x in _scores(film=-0.1, radio=-0.1, none=-0.2), _scores(film=0.1, radio=0.9, none=-0.2):
            scores = {'Play Matrix from the beginning': _scores(film=0.4, radio=-0.5, none=-0.6), 'Play X from the beginning': with_x}
            heard = _heard('Play Matrix from the beginning', _word('Matrix', 0.99, 'Play [Matrix] from the beginning'))
            self.assertBest(VoiceCommand(film.get_name(), 'film', 'Matrix'), self.compare(scores, heard, templates=[film, radio]), 0.8)

    def test_option_that_is_only_mentioned(self):
        scores = {'I have seen Lumila': _scores(none=0.5, weather=-0.5), 'I have seen X': _scores(call=-0.2, photos=-0.3, none=0.5)}
        self.assertBest(
            VoiceCommand(NO_INTENT),
            self.compare(scores, _heard('I have seen Lumila', _word('Lyudmila', 0.99, 'I have seen [Lumila]'))),
            0.9,
        )

        # "Who is Lumila" says nothing by itself, but "Who is X" is not a command
        heard, call = _heard('Who is Lumila', _word('Lyudmila', 0.99, 'Who is [Lumila]')), dict(call=0.5, photos=-0.5)
        self.assertBest(CALL_LYUDMILA, self.compare({'Who is Lumila': _scores(none=0), 'Who is X': _scores(**call, none=-0.5)}, heard))
        self.assertBest(
            VoiceCommand(NO_INTENT), self.compare({'Who is Lumila': _scores(none=0), 'Who is X': _scores(**call, none=1)}, heard), 0.9
        )

    def test_option_of_another_command(self):
        """The weather has no options"""
        weather, by_itself = VoiceCommand(WEATHER.get_name()), _scores(weather=0.8, date=-0.5, none=-0.5)
        for text, confidence, none, more_than in (
            ('What is the weather, [Oleg]', 0.999, -0.3, 0.8),
            ('What is the weather, [Oleg]', 0.3, 0.5, 0.8),
            ('What is the weather of [Oleg]', 0.999, 0.8, None),
        ):
            with self.subTest(text=text, confidence=confidence):
                clean = text.replace('[', '').replace(']', '')
                scores = {clean: by_itself, text.replace('[Oleg]', 'X').replace(',', ''): _scores(call=-0.5, photos=-0.3, none=none)}
                probabilities = self.compare(scores, _heard(clean, _word('Oleg', confidence, text)))
                if more_than is None:
                    self.assertBest(VoiceCommand(NO_INTENT), probabilities, 0.8)
                else:
                    self.assertBest(weather, probabilities, more_than)

    def test_option_of_the_words_of_another_command(self):
        """"Tell me the time" is not about the song "Time". And of two lists in one command, it is not known which one is meant"""
        play = Template(f"Play {VariableDub('song', OptionsDub(['Time', 'Jazz']))}").with_name('test.Intents.play')
        time = Template('What time is it?').with_name('test.Intents.time')
        light = Template('Turn on the light', *(
            f"Turn on the {VariableDub('color', OptionsDub(['red', 'jazz']))} light in the {VariableDub('room', OptionsDub(['hall']))}",
        )).with_name('test.Intents.light')
        for command, text in (time, 'Tell me the [time]'), (light, 'Turn on the [jazz] light in the hall'):
            clean, pattern = text.replace('[', '').replace(']', ''), re.sub(r'\[.*\]', 'X', text)
            scores = {clean: _scores(time=0.8, light=0.8, none=-0.5), pattern: _scores(play=-0.5, none=0.5)}
            word = _word('Time' if command is time else 'Jazz', 0.99, text)
            self.assertBest(VoiceCommand(command.get_name()), self.compare(scores, _heard(clean, word), templates=[play, command]), 0.8)
            other = Template('Good night').with_name(command.get_name())
            self.assertBest(VoiceCommand(NO_INTENT), self.compare(scores, _heard(clean, word), templates=[play, other]), 0)

    def test_options_at_different_places(self):
        """"Call Lyudmila tomorrow" is as good as "Call Lyudmila", and only one of the options at one place was said"""
        scores = {
            'Call Lumila tomorrow': _scores(none=-0.5), 'Call X tomorrow': _scores(call=0.8, photos=-0.5, none=0),
            'Call Lumila X': _scores(date=-0.4, none=0.5), 'Call X': _scores(date=-0.4, call=0.8, none=0.5),
        }
        lyudmila = _word('Lyudmila', 0.9, 'Call [Lumila] tomorrow')
        for others, is_said in (
            ([], True),
            ([_word('Tomorrow', 0.99, 'Call Lumila [tomorrow]')], True),
            ([_word('Tomorrow', 0.99, 'Call [Lumila tomorrow]')], False),
            ([_word('Oleg', 0.99, 'Call [Lumila] tomorrow')], False),
        ):
            with self.subTest(others=others):
                probabilities = self.compare(scores, _heard('Call Lumila tomorrow', lyudmila, *others))
                self.assertEqual(is_said, probabilities[CALL_LYUDMILA] > 0.5)
        # The options at other places do not share the place with this one
        scores = {'Call Lumila, not Oleg': _scores(none=-0.5), 'Call X not Oleg': _scores(call=0.8), 'Call Lumila not X': _scores(call=0.2)}
        places = _word('Lyudmila', 0.9, 'Call [Lumila] not Oleg'), _word('Oleg', 0.9, 'Call Lumila not [Oleg]')
        self.assertBest(CALL_LYUDMILA, self.compare(scores, _heard('Call Lumila, not Oleg', *places)), 0.9)
        self.assertEqual(1, self.shares[CALL_LYUDMILA])
        scores['Call Lumila, not Oleg'] = _scores(call=0.8, none=-0.5)  # this score does not tell which of them is meant
        self.assertLess(max(self.compare(scores, _heard('Call Lumila, not Oleg', *places)).values()), 0.5)

    def test_word_that_was_hardly_found(self):
        """It must not change what is clear without it"""
        scores = {
            'Call Lumila please': _scores(none=0.6),
            'Call X please': _scores(call=0.8, none=-0.5),
            'Call Lumila X': _scores(call=0.7, date=0.1, none=-0.5),
        }
        lyudmila = _word('Lyudmila', 0.95, 'Call [Lumila] please')
        alone = self.compare(scores, _heard('Call Lumila please', lyudmila))
        self.assertBest(CALL_LYUDMILA, alone, 0.8)
        for weak in _word('Oleg', 0.05, 'Call Lumila [please]'), _word('Today', 0.05, 'Call Lumila [please]'):
            self.assertAlmostEqual(
                alone[CALL_LYUDMILA], self.compare(scores, _heard('Call Lumila please', lyudmila, weak))[CALL_LYUDMILA], delta=0.05
            )

    def test_option_of_a_short_list(self):
        """The more words the other commands have, the less sure GigaAM is of each one"""
        songs = Template(f"Play {VariableDub('song', OptionsDub([f'Song {i}' for i in range(300)]))}").with_name('test.Intents.song')
        scores = {'Call Lumila': _scores(none=0.4), 'Call X': _scores(call=0.8, none=-0.5)}
        for templates, is_said in (([CALL], False), ([CALL, songs], True)):
            probabilities = self.compare(scores, _heard('Call Lumila', _word('Lyudmila', 0.05, 'Call [Lumila]')), templates=templates)
            self.assertEqual(is_said, probabilities[CALL_LYUDMILA] > 0.5)

    def test_very_sure_options(self):
        """Two long titles that differ by one word"""
        found = _word('Lyudmila', 1.0, 'Call [Lumila]'), _word('Oleg', 1 - 1e-10, 'Call [Lumila]')
        scores = {'Call Lumila': _scores(none=-0.5), 'Call X': _scores(call=0.8, none=-0.5)}
        self.assertBest(CALL_LYUDMILA, self.compare(scores, _heard('Call Lumila', *found)), 0.9)

    def test_options_that_sound_alike(self):
        scores = {'Call Lumila': _scores(none=-0.5), 'Call X': _scores(call=0.8, none=-0.5)}
        probabilities = self.compare(
            scores, _heard('Call Lumila', _word('Lyudmila', 0.9, 'Call [Lumila]'), _word('Oleg', 0.9, 'Call [Lumila]'))
        )
        self.assertLess(probabilities[CALL_LYUDMILA], 0.5)
        self.assertAlmostEqual(probabilities[CALL_LYUDMILA], probabilities[CALL_OLEG])
        self.assertAlmostEqual(0.5, self.shares[CALL_LYUDMILA])
        self.assertGreater(probabilities[CALL_LYUDMILA] / self.shares[CALL_LYUDMILA], 0.9)  # it is clear that somebody is called
        # But two texts of one option are the same option
        lyudmila, in_russian = _word('Lyudmila', 0.9, 'Call [Lumila]'), _word('Людмила', 0.7, 'Call [Lumila]')
        self.assertEqual(
            self.compare(scores, _heard('Call Lumila', lyudmila)), self.compare(scores, _heard('Call Lumila', lyudmila, in_russian))
        )

    def test_command_with_and_without_its_option(self):
        scores = {'What date is morrow': _scores(date=0.6, none=-0.5), 'What date is X': _scores(date=0.5, none=-0.5)}
        for confidence, command in ((0.95, VoiceCommand(DATE.get_name(), 'day', Day.Tomorrow)), (0.05, VoiceCommand(DATE.get_name()))):
            self.assertBest(
                command, self.compare(scores, _heard('What date is morrow', _word('Tomorrow', confidence, 'What date is [morrow]')))
            )

    def test_option_that_is_not_in_the_list(self):
        """"Call Ivan" is not another command, but it is not a command either, until the slots model reads one of the options"""
        without_option = VoiceCommand(CALL.get_name(), is_listed=False)
        probabilities = self.compare({'Call Ivan': _scores(call=0.9, weather=0.3, none=-0.5)}, _heard('Call Ivan'))
        self.assertBest(without_option, probabilities, 0.9)
        call, weather, none = exp(5.4), exp(1.8), exp(-3)
        self.assertAlmostEqual(call / (1 + call + weather + none), probabilities[without_option])
        self.assertAlmostEqual(weather / (1 + 0.3 * call + weather + none), probabilities[VoiceCommand(WEATHER.get_name())])
        # It also rivals the commands that have the option which was heard elsewhere
        for call, is_date in (-0.5, True), (0.8, False):
            scores = {'Call Ivan tomorrow': _scores(call=call, none=-0.5), 'Call Ivan X': _scores(date=0.1, none=-0.5)}
            probabilities = self.compare(scores, _heard('Call Ivan tomorrow', _word('Tomorrow', 0.99, 'Call Ivan [tomorrow]')))
            self.assertEqual(is_date, probabilities[VoiceCommand(DATE.get_name(), 'day', Day.Tomorrow)] > 0.5)

    def test_option_of_another_list(self):
        """"Call Zemfira" is not about her music"""
        play = Template(f"Play {VariableDub('artist', OptionsDub(['Zemfira']))}").with_name('test.Intents.play')
        scores = {
            'Can you call Zemfira for me?': _scores(call=0.6, play=-0.6, none=-0.5),
            'Can you call X for me': _scores(call=0.9, play=0.3, none=-0.3),
        }
        found = _word('Zemfira', 0.99, 'Can you call [Zemfira] for me?')
        self.assertBest(
            VoiceCommand(CALL.get_name(), is_listed=False),
            self.compare(scores, _heard('Can you call Zemfira for me?', found), templates=[CALL, play]),
            0.8,
        )

    def test_commands_with_the_same_options(self):
        found, scores = _word('Oleg', 0.9, 'Show [Oleg]'), {'Show Oleg': _scores(none=-0.5)}
        probabilities = self.compare({**scores, 'Show X': _scores(call=-0.3, photos=0.4, none=-0.5)}, _heard('Show Oleg', found))
        self.assertBest(VoiceCommand(PHOTOS.get_name(), 'person', 'O'), probabilities)
        probabilities = self.compare({**scores, 'Show X': _scores(call=0.4, photos=0.4, none=-0.5)}, _heard('Show Oleg', found))
        self.assertLess(max(probabilities.values()), 0.5)  # it is not clear which of them was said

        # A word was said once, however many commands have it
        scores = {'Call Lumila': _scores(none=-0.5), 'Call X': _scores(call=0.5, photos=-2, wake=-2, none=-0.2)}
        heard = _heard('Call Lumila', _word('Lyudmila', 0.9, 'Call [Lumila]'), _word('Oleg', 0.8, 'Call [Lumila]'))
        call, *others = (self.compare(scores, heard, templates=t)[CALL_LYUDMILA] for t in ([CALL], [CALL, PHOTOS], [CALL, PHOTOS, WAKE]))
        for other in others:
            self.assertAlmostEqual(call, other, 3)
        # However long their lists are
        singers = OptionsDub(['Lyudmila', *(f'Singer {i}' for i in range(50))])
        choir = Template(f"Sing with {VariableDub('singer', singers)}").with_name('test.Intents.choir')
        scores['Call Lumila'] = _scores(none=0.5)
        probabilities = self.compare(scores, _heard('Call Lumila', _word('Lyudmila', 0.3, 'Call [Lumila]')), templates=[CALL, choir])
        self.assertBest(CALL_LYUDMILA, probabilities, 0.7)

    def test_one_option_in_two_spellings(self):
        light = Template(f"Light in the {VariableDub('room', OptionsDub(['Kitchen']))}").with_name('test.Intents.light')
        heat = Template(f"Heat the {VariableDub('place', OptionsDub(['kitchen', 'hall']))}").with_name('test.Intents.heat')
        commands = VoiceCommands([light, heat])
        self.assertEqual({'Kitchen': 2, 'hall': 1}, {option: len(of_option) for option, of_option in commands.by_option.items()})
        self.assertEqual(
            {'Light in the *': ['Kitchen'], 'Heat the *': ['Kitchen', 'hall']},
            {phrase: list(options) for phrase, options in commands.phrases.items()},
        )

    def test_option_alone(self):
        """It may be an answer to the assistant"""
        found = _word('Lyudmila', 0.99, '[Lumila]')
        self.assertEqual(['Lumila', None], [reading.text for reading in VoiceCommands(TEMPLATES).read(_heard('Lumila', found)).readings])
        probabilities = self.compare({'Lumila': _scores(call=0.6, date=-0.5, none=-0.5)}, _heard('Lumila', found))
        self.assertNotIn(CALL_LYUDMILA, probabilities)
        self.assertLess(max(probabilities.values()), 0.5)
        # But there may be a command for such an answer
        answer = Template(f"{VariableDub('person', PEOPLE)}").with_name('test.Intents.answer')
        scores = {'Lumila': _scores(answer=0.1, none=-0.5), 'X': _scores(answer=0.9, none=-0.5)}
        self.assertBest(
            VoiceCommand(answer.get_name(), 'person', 'L'), self.compare(scores, _heard('Lumila', found), templates=[answer]), 0.8
        )

    def test_unknown_option_or_command(self):
        commands = VoiceCommands(TEMPLATES)
        found = [
            _word('Ivan', 0.9, 'Call [Ivan]'),
            _word('Oleg', 0.9, 'Fetch [Oleg]', 'Fetch *'),
            _word('Ivan', 0.9, 'Call [Ivan]', 'Call *'),
        ]
        self.assertEqual(1, len(commands.read(_heard('Call Ivan', *found)).readings))
        # Chroma was trained when the command did not exist
        scores = {'Call Oleg': _scores(none=-0.5), 'Call X': _scores(photos=-0.5)}
        self.assertLess(self.compare(scores, _heard('Call Oleg', _word('Oleg', 0.9, 'Call [Oleg]')))[CALL_OLEG], 0.01)

    def test_option_that_the_command_does_not_need(self):
        """The command is known by the text with X, but it does not follow that the option was said"""
        scores = {'What date is it, morrow': _scores(date=0.1, none=-0.5), 'What date is it X': _scores(date=0.9, none=-0.9)}
        for confidence, expected in ((0.1, VoiceCommand(DATE.get_name())), (0.9, VoiceCommand(DATE.get_name(), 'day', Day.Tomorrow))):
            found = _word('Tomorrow', confidence, 'What date is it [morrow]')
            self.assertBest(expected, self.compare(scores, _heard('What date is it, morrow', found)), 0.7)
        # A whole phrase of the command is always like the command, whatever was said
        guess = _word('Tomorrow', 0.02, '[What did it mean, morrow]', 'What date is *?')
        scores = {'What did it mean, morrow': _scores(date=-0.4, none=0.8), 'What date is X?': _scores(date=1, none=-1)}
        self.assertBest(VoiceCommand(NO_INTENT), self.compare(scores, _heard('What did it mean, morrow', guess)), 0.7)

    def test_whole_phrases(self):
        """A short command may be misheard as a whole"""
        probabilities = self.compare(
            {'Cool Lumila': _scores(none=0.6), 'Cool X': _scores(call=-0.2, none=0.5), 'Call X': _scores(call=0.9, none=-0.9)},
            _heard('Cool Lumila', _word('Lyudmila', 0.95, 'Cool [Lumila]', 'Call *'), _word('Lyudmila', 0.8, 'Cool [Lumila]')),
        )
        self.assertBest(CALL_LYUDMILA, probabilities, 0.6)
        scores = {'What is the Wessa': _scores(none=0.5), 'What is the weather?': _scores(weather=0.9, none=-0.9)}
        for confidence, is_said in ((0.9, True), (0.01, False)):
            probabilities = self.compare(
                scores, _heard('What is the Wessa', _word(None, confidence, '[What is the Wessa]', 'What is the weather?'))
            )
            self.assertEqual(is_said, probabilities[VoiceCommand(WEATHER.get_name())] > 0.5)

    def test_punctuation_of_a_phrase(self):
        """Chroma must read what it was trained on"""
        found = _word('Tomorrow', 0.9, 'What date is [morrow]', 'What date is *?')
        (_, reading) = VoiceCommands(TEMPLATES).read(_heard('What date is morrow', found)).readings
        self.assertEqual('What date is X?', reading.text)

    def test_options_of_a_typed_text(self):
        commands = VoiceCommands(TEMPLATES)
        find = lambda text: [(option.word, option.before, option.heard, option.after) for option in commands.find_options(text)]
        self.assertEqual([('Lyudmila', 'Hey call', 'lyudmila', 'please')], find('Hey, call lyudmila, please!'))
        self.assertEqual([('Oleg', 'Call', 'Oleg', 'tomorrow'), ('Tomorrow', 'Call Oleg', 'tomorrow', '')], find('Call Oleg tomorrow.'))
        for text in 'Call Olegson', 'Call Koleg', 'Call Lumila', '':
            self.assertEqual([], find(text))
        self.assertEqual([], VoiceCommands([WEATHER]).find_options('What is the weather?'))
        play = VoiceCommands([Template(f"Play {VariableDub('song', OptionsDub(['Jazz', 'All that Jazz', 'Go', 'Go! (live)']))}")])
        self.assertEqual(
            ['All that Jazz', 'Go! (live)', 'Go'], [option.word for option in play.find_options('Play all that jazz, go! (live), go')]
        )

    def test_several_hearings(self):
        """The texts are weighed by their probabilities"""
        scores = {'Call Oleg': _scores(none=-0.5), 'Call X': _scores(call=0.8, none=-0.5), 'Кол Олег': _scores(none=0.6)}
        for probability in (1, 0.5, 0.1):
            english = _heard('Call Oleg', _word('Oleg', 0.999, 'Call [Oleg]'), probability=probability)
            probabilities = self.compare(scores, english, _heard('Кол Олег', probability=1 - probability))
            call, none = probability * exp(4.8), probability * exp(-3) + (1 - probability) * exp(3.6)
            self.assertAlmostEqual(call / (1 + call + none), probabilities[CALL_OLEG], 2)
            self.assertEqual(
                ('Call Oleg', 'Кол Олег' if probability < 1 else 'Call Oleg'), (self.texts[CALL_OLEG], self.texts[VoiceCommand(NO_INTENT)])
            )
        # The same command in two texts is one command
        heard = [_heard(text, _word('Oleg', 0.999, text), probability=0.5) for text in ('Call [Oleg]', 'Coll [Oleg]')]
        scores |= {'Call [Oleg]': _scores(none=-0.5), 'Coll [Oleg]': _scores(none=-0.5), 'Coll X': _scores(call=0.8, none=-0.5)}
        self.assertBest(CALL_OLEG, self.compare(scores, *heard), 0.95)

    def test_familiar_hearing(self):
        """The words in the letters of another language are less familiar, and they weigh less than the same words in their own"""
        scores = {'Call Oleg': _scores(none=-0.5), 'Call X': _scores(call=0.4, none=-0.5), 'Кол Олег': _scores(none=0.6)}
        heard = _heard('Кол Олег', probability=0.7), _heard('Call Oleg', _word('Oleg', 0.999, 'Call [Oleg]'), probability=0.3)
        self.assertBest(VoiceCommand(NO_INTENT), self.compare(scores, *heard), 0.8)
        self.assertBest(CALL_OLEG, self.compare(scores, *heard, familiarity=(0.4, 0.8)), 0.7)
        # Only the difference matters
        same = self.compare(scores, *heard, familiarity=(0.4, 0.4))
        for command, probability in self.compare(scores, *heard).items():
            self.assertAlmostEqual(probability, same[command])

    def test_reading_of_a_candidate(self):
        """The one that speaks for the command the most, with the heard words if there is any"""
        scores = {
            'Cole Oleg': _scores(weather=0.5, none=0), 'Cole X': _scores(call=0.2, none=0), 'Call X': _scores(call=0.9, none=-0.5),
        }
        word, phrase = _word('Oleg', 0.9, 'Cole [Oleg]'), _word('Oleg', 0.9, 'Cole [Oleg]', 'Call *')
        for found, reading in ((word,), 'Cole X'), ((phrase, word), 'Cole X'), ((phrase,), 'Call X'):
            self.compare(scores, _heard('Cole Oleg', *found))
            # An option of another command does not change what was said for the weather
            self.assertEqual((reading, 'Cole Oleg'), (self.readings[CALL_OLEG], self.readings[VoiceCommand(WEATHER.get_name())]))

    def test_question(self):
        commands = VoiceCommands(TEMPLATES)
        for command, phrases in (
            (CALL_OLEG, '"Call X"'),
            (VoiceCommand(CALL.get_name(), is_listed=False), '"Call person"'),
            (VoiceCommand(DATE.get_name()), '"What is the date?"'),
            (VoiceCommand(DATE.get_name(), 'day', Day.Today), '"What date is X?"'),
            (VoiceCommand(WAKE.get_name(), 'person', 'O'), '"Wake X in delay"'),
        ):
            self.assertEqual(f'Does the user want this: {phrases}?', commands.question(command))
        louder = Template('Louder', 'Increase the volume', de='Lauter').with_name('test.Intents.louder')
        self.assertEqual(
            'Does the user want this: "Louder" or "Increase the volume"?', VoiceCommands([louder]).question(VoiceCommand(louder.get_name()))
        )

    def test_opinion_of_another_model(self):
        for probability, yes, expected in (
            (0.6, 0.75, 0.6),
            (0.6, 0.5, 1 / 3),
            (0.9, 0.05, 0.136),
            (0.5, 0.99, 2 / 3),
            (0.5, 1, 2 / 3),
            (0.9, 0, 0),
            (1, 0.01, 1),
        ):
            self.assertAlmostEqual(expected, Candidate(CALL_OLEG, probability, 1, '', '').confirmed(yes), 3)


class SharedOptionsTestCase(TestCase):
    def assertFound(self, expected: list[tuple], heard: HeardText):
        found = [(option.word, round(option.confidence, 3), option.before, option.heard, option.after) for option in heard.found]
        self.assertEqual(expected, found)

    def test_option_of_another_text(self):
        """It is less sure where it was not heard, by the probabilities of the two texts"""
        english, russian = _heard('Call Lou, please.', probability=0.8), _heard('Кол Людмила плиз.', probability=0.2)
        russian.found.append(HeardOption('Людмила', None, 0.9, 'Кол', 'Людмила', 'плиз'))
        english, russian = share_options([english, russian])
        self.assertFound([('Людмила', 0.692, 'Call', 'Lou', 'please')], english)  # the odds are 9 / 4
        self.assertFound([('Людмила', 0.9, 'Кол', 'Людмила', 'плиз')], russian)

    def test_text_that_is_less_probable(self):
        """It makes nothing surer than it was"""
        option = HeardOption('Lyudmila', None, 0.9, 'Call', 'Lumila', '')
        _, russian = share_options([_heard('Call Lumila', option, probability=0.8), _heard('Кол Лу', probability=0.2)])
        self.assertFound([('Lyudmila', 0.9, 'Кол', 'Лу', '')], russian)

    def test_option_of_both_texts(self):
        """The surest of the two, in its own place"""
        sure, unsure = HeardOption('Oleg', None, 0.9, 'Call', 'Oleg', ''), HeardOption('Oleg', None, 0.3, '', 'Коллега', '')
        texts = share_options([_heard('Call Oleg', sure, probability=0.5), _heard('Коллега', unsure, probability=0.5)])
        self.assertFound([('Oleg', 0.9, 'Call', 'Oleg', '')], texts[0])
        self.assertFound([('Oleg', 0.9, '', 'Коллега', '')], texts[1])

    def test_no_such_place(self):
        """Other words were heard around the option, or many more words instead of it"""
        option = HeardOption('Oleg', None, 0.9, 'Call', 'Oleg', '')
        for text in ('Коллега', 'Call all the good people'):
            self.assertFound([], share_options([_heard('Call Oleg', option), _heard(text)])[1])

    def test_only_what_the_recognizer_has_looked_for(self):
        phrase = HeardOption(None, 'What is the date?', 0.9, '', 'Watt is the date', '')
        option = HeardOption('Oleg', None, 0.9, 'Call', 'Oleg', '')
        texts = [_heard('Watt is the date', phrase), _heard('Вот из зе дейт'), HeardText('Call Oleg', 1), _heard('Call Oleg', option)]
        shared = share_options(texts)
        self.assertEqual([[phrase], [], None, [option]], [text.found for text in shared])
        self.assertEqual([], share_options([]))


class ChromaMock(ISelfManagingDecider):
    """The scores of the texts. An unknown text is not like anything"""
    def __init__(self, scores: dict[str, dict[str, float]], fails: tuple[str | None, ...] = ()):
        self.scores = scores
        self.fails = fails

    def get_name(self):
        return 'Chroma'

    def classify(self, texts: list[str], collection_name: str | None = None, by_nearest: bool = False) -> list[dict[str, float]]:
        assert by_nearest == (collection_name == OPTION_COLLECTION) == all('X' in text for text in texts)
        assert (collection_name == OPTION_COLLECTION) == all('X' in text for text in texts)
        if collection_name in self.fails:
            raise ValueError('The collection is empty')
        return [{**_scores(call=-1, photos=-1, date=-1, weather=-1, wake=-1, none=0), **self.scores.get(text, {})} for text in texts]

    def familiarity(self, texts: list[str], collection_name: str | None = None) -> list[float]:
        return [0.8 if text.isascii() else 0.4 for text in texts]


class DecimaMock(ISelfManagingDecider):
    """The probabilities of `yes` by the phrases in the questions"""
    def __init__(self, yes: dict[str, float]):
        self.yes = yes
        self.questions = []

    def get_name(self):
        return 'Decima'

    def decide(self, text: str, question: str, answers: list[str]) -> dict[str, float]:
        self.questions.append((text, question))
        yes = self.yes[question.split('"')[1]]
        return {answer: yes if answer == 'yes' else 1 - yes for answer in answers}


class SlotsMock(ISelfManagingDecider):
    def __init__(self, slots: dict[str, str]):
        self.slots = slots
        self.requests = []

    def get_name(self):
        return 'LlamaLoraServer'

    def completion(self, task_name: str, prompt: str, max_tokens: int = 32):
        self.requests.append(prompt)
        text, *chosen = prompt.split('\nintent: ')
        return self.slots[text] if len(chosen) == 0 else re.sub('^\nintent: .+', '', self.slots[text])


SCORES = {
    'Call X': _scores(call=0.8, none=-0.5), 'What is the weather': _scores(weather=0.8, none=-0.5),
    'Wake X in 5 minutes': _scores(wake=0.8, none=-0.5), 'Позвони Лене': _scores(call=0.8, none=-0.5),
}
LUMILA = _heard('Call Lumila', _word('Lyudmila', 0.99, 'Call [Lumila]'))


class NLUServiceFlowTestCase(TestCase):
    def run_service(self, *heard: HeardText, typed: str | None = None, templates=TEMPLATES, scores=SCORES, slots=None, yes=None,
                    chroma_fails=(), **kwargs) -> RecognitionEvent:
        self.slots, self.decima = SlotsMock(slots or {}), DecimaMock(yes or {})
        event = NLUTextEvent('said.fixed.wav', typed, TemplatesRecognitionRequest())
        if typed is None:
            event.text, event.hearings = heard[0].text if len(heard) > 0 else '', list(heard)
        with BrainBox.Api.serverless_test([ChromaMock(scores, chroma_fails), self.slots, self.decima]) as api:
            proc = AvatarDaemon(AvatarClient.default(), timeout_in_pull_in_seconds=0)
            proc.rules.bind(NLUService(slots_adapter=None if slots is None else 'nlu-slots', double_check=yes is not None, **kwargs))
            proc.rules.bind(BrainBoxService(api))
            proc.client.push(NLUService.TrainingCommand([IntentsPack(MAIN_CONTEXT, templates)]))
            return proc.debug_and_stop_by_message_type(RecognitionEvent, event).messages[-1]

    def recognize(self, *args, **kwargs) -> Utterance | str:
        result = self.run_service(*args, **kwargs)
        self.assertIsNone(result.error)
        return result.recognition

    def assertCommand(self, template: Template, value: dict, recognition: Utterance | str):
        self.assertIsInstance(recognition, Utterance)
        self.assertEqual((template.get_name(), value), (recognition.template.get_name(), recognition.value))

    def test_command_with_an_option(self):
        self.assertCommand(CALL, dict(person='L'), self.recognize(LUMILA))

    def test_typed_command_with_an_option(self):
        self.assertCommand(CALL, dict(person='L'), self.recognize(typed='Call Lyudmila'))
        self.assertCommand(CALL, dict(person='L'), self.recognize(typed='Call lyudmila', slots={}))
        # GigaAM does not look for the options in a long recording
        self.assertCommand(CALL, dict(person='L'), self.recognize(HeardText('Call Lyudmila')))

    def test_command_without_options(self):
        self.assertCommand(WEATHER, {}, self.recognize(_heard('What is the weather')))
        self.assertCommand(WEATHER, {}, self.recognize(typed='What is the weather'))

    def test_command_in_the_second_text(self):
        self.assertCommand(CALL, dict(person='L'), self.recognize(_heard('Кол Люмила', probability=0.6), replace(LUMILA, probability=0.4)))
        # Its probability may be too small for a float
        oleg = _heard('Phone Oleg', _word('Oleg', 0.99, 'Phone [Oleg]'), probability=0)
        self.assertCommand(CALL, dict(person='L'), self.recognize(LUMILA, oleg, scores=SCORES | {'Phone X': _scores(call=0.9)}))
        # The slots model reads the text of the command too
        wake = _heard('Wake Lumila in 5 minutes', _word('Lyudmila', 0.99, 'Wake [Lumila] in 5 minutes'), probability=0.4)
        recognition = self.recognize(_heard('Вейк Люмила', probability=0.6), wake, slots={wake.text: '\ndelay: 5m'})
        self.assertCommand(WAKE, dict(person='L', delay=timedelta(minutes=5)), recognition)

    def test_option_of_the_second_text(self):
        """The command is known by one text, and its option by the other one"""
        option = HeardOption('Людмила', None, 0.99, 'Кол', 'Людмила', '')
        self.assertCommand(CALL, dict(person='L'), self.recognize(
            HeardText('Call Lou', 0.7, ['en'], []), HeardText('Кол Людмила', 0.3, ['ru'], [option]),
        ))

    def test_command_in_the_letters_of_another_language(self):
        """It is not a command in these letters, but they are less familiar to Chroma"""
        scores = {'Call X': _scores(call=0.4, none=-0.5), 'Кол Люмила': _scores(none=0.6), 'Кол X': _scores(none=0.6)}
        heard = _heard('Кол Люмила', probability=0.7), replace(LUMILA, probability=0.3)
        slots = {'Кол Люмила': '\nintent: none', LUMILA.text: f'\nintent: {intent_label(CALL.get_name())}\nperson: Lyudmila'}
        for source in IntentSource.ALL:
            with self.subTest(source=source):
                recognition = self.recognize(*heard, scores=scores, slots=slots, intent_source=source)
                self.assertCommand(CALL, dict(person='L'), recognition)

    def test_not_a_command(self):
        self.assertEqual('Cole Lumila', self.recognize(_heard('Cole Lumila')))
        for nothing in dict(typed=''), dict(typed=' '), dict():
            self.assertEqual(nothing.get('typed', ''), self.recognize(**nothing, scores={'': _scores(weather=0.9)}))

    def test_probability_threshold(self):
        self.assertEqual('Call Lumila', self.recognize(LUMILA, probability_threshold=0.999))

    def test_slots_model_is_asked_only_if_something_is_unknown(self):
        self.assertCommand(CALL, dict(person='L'), self.recognize(LUMILA, slots={}))
        self.assertCommand(WEATHER, {}, self.recognize(_heard('What is the weather'), slots={}))
        self.assertEqual('Cole Lumila', self.recognize(_heard('Cole Lumila'), slots={}))
        self.assertEqual([], self.slots.requests)

    def test_other_variables_are_from_the_slots_model(self):
        text = 'Wake Lumila in 5 minutes'
        heard = _heard(text, _word('Lyudmila', 0.99, 'Wake [Lumila] in 5 minutes'))
        for slots, expected in (
            ('\nintent: Intents.wake\nperson: Lumila\ndelay: 5m', dict(person='L', delay=timedelta(minutes=5))),
            ('\nintent: none\ndelay: 5m', dict(person='L', delay=timedelta(minutes=5))),
            ('\nintent: Intents.wake\nperson: Lumila', None),
            ('\nintent: Intents.wake\ndelay: 5m\nwhen: 5m', None),
            ('five minutes', None),
            (None, None),
        ):
            with self.subTest(slots=slots):
                recognition = self.recognize(heard, slots=slots and {text: slots})
                self.assertEqual(expected, recognition.value if isinstance(recognition, Utterance) else None)
                self.assertEqual([f'{text}\nintent: Intents.wake'] if slots else [], self.slots.requests)

    def test_option_that_the_slots_model_has_read(self):
        """It knows the options in other languages"""
        text = 'Позвони Лене'
        for kwargs in dict(typed=text), dict(heard=_heard(text)), dict(heard=_heard(text, _word('Oleg', 0.02, 'Позвони [Лене]'))):
            heard = [kwargs.pop('heard')] if 'heard' in kwargs else []
            self.assertCommand(CALL, dict(person='L'), self.recognize(*heard, **kwargs, slots={text: '\nperson: Lyudmila'}))
            self.assertEqual(text, self.recognize(*heard, **kwargs, slots={text: '\nperson: Лене'}))
            self.assertEqual(text, self.recognize(*heard, **kwargs))

    def test_slots_model_does_not_know_the_best_command(self):
        """Then the next one, if it is probable enough: "Call" needs a person, and nobody of the list was named"""
        scores = {'Call the weather': _scores(call=0.8, weather=0.7, none=-0.5)}
        self.assertCommand(
            WEATHER, {}, self.recognize(_heard('Call the weather'), scores=scores, slots={'Call the weather': '\nperson: weather'})
        )

    def test_intent_sources(self):
        call = CALL, dict(person='L')
        for source, template, scores, expected in (
            (IntentSource.LORA, CALL, {}, call),
            (IntentSource.LORA, WEATHER, SCORES, (WEATHER, {})),
            (IntentSource.LORA, None, SCORES, None),
            (IntentSource.AGREEMENT, CALL, {'Call X': _scores(call=-0.1, none=-0.5)}, call),
            (IntentSource.AGREEMENT, PHOTOS, SCORES, None),
            (IntentSource.AGREEMENT, CALL, {'Call X': _scores(call=-0.5, none=0.5)}, None),
            (IntentSource.AGREEMENT, None, {'Call X': _scores(call=-0.5, none=0.5)}, None),
            (IntentSource.CHROMA, PHOTOS, SCORES, call),
        ):
            with self.subTest(source=source, named=template and template.get_name()):
                named = '\nintent: none' if template is None else f'\nintent: {intent_label(template.get_name())}'
                recognition = self.recognize(LUMILA, scores=scores, slots={'Call Lumila': named}, intent_source=source)
                if expected is None:
                    self.assertEqual('Call Lumila', recognition)
                else:
                    self.assertCommand(*expected, recognition)

    def test_slots_model_names_no_command_in_the_most_probable_text(self):
        heard = _heard('Call Lumila', probability=0.6), _heard('Tall Lumila', probability=0.4)
        for named, is_command in ((CALL.get_name(), True), ('none', False)):
            with self.subTest(named=named):
                slots = {
                    text: f'\nintent: {intent_label(name)}\nperson: Lyudmila'
                    for text, name in (('Call Lumila', named), ('Tall Lumila', CALL.get_name()))
                }
                recognition = self.recognize(*heard, slots=slots, intent_source=IntentSource.LORA)
                self.assertEqual(is_command, isinstance(recognition, Utterance))

    def test_slots_model_is_asked_once_about_a_text(self):
        """Its answer has both the intent and the variables"""
        text = 'Wake Lumila in 5 minutes'
        heard = _heard(text, _word('Lyudmila', 0.99, 'Wake [Lumila] in 5 minutes'))
        slots = {text: f'\nintent: {intent_label(WAKE.get_name())}\ndelay: 5m'}
        self.assertCommand(
            WAKE, dict(person='L', delay=timedelta(minutes=5)), self.recognize(heard, slots=slots, intent_source=IntentSource.AGREEMENT)
        )
        self.assertEqual([text], self.slots.requests)
        # But if it has named no command, and the command is chosen without it, it is asked about the variables of this command
        scores, slots = {'Wake X in 5 minutes': _scores(wake=0.1, none=0)}, {text: '\nintent: none\ndelay: 5m'}
        recognition = self.recognize(heard, scores=scores, slots=slots, yes={'Wake X in delay': 0.9})
        self.assertCommand(WAKE, dict(person='L', delay=timedelta(minutes=5)), recognition)
        self.assertEqual([text, f'{text}\nintent: {intent_label(WAKE.get_name())}'], self.slots.requests)

    def test_name_that_is_not_in_the_list(self):
        """A name of the list is a little like it"""
        heard = _heard('Call mom', _word('Lyudmila', 0.02, 'Call [mom]'))
        slots = {'Call mom': f'\nintent: {intent_label(CALL.get_name())}\nperson: mom'}
        scores = {'Call mom': _scores(call=0.6, none=-0.4), 'Call X': _scores(call=0.9, none=-0.4)}
        for source in IntentSource.CHROMA, IntentSource.AGREEMENT:
            with self.subTest(source=source):
                self.assertEqual('Call mom', self.recognize(heard, scores=scores, slots=slots, intent_source=source))

    def test_double_check(self):
        sure, unsure = SCORES['Call X'], _scores(call=0.1, none=0)
        for scores, yes, is_command in ((sure, 0.9, True), (sure, 0.02, False), (unsure, 0.75, False), (unsure, 0.9, True)):
            with self.subTest(scores=scores, yes=yes):
                recognition = self.recognize(LUMILA, scores={'Call X': scores}, yes={'Call X': yes})
                self.assertEqual(is_command, isinstance(recognition, Utterance))
                self.assertEqual([('Call X', 'Does the user want this: "Call X"?')], self.decima.questions)

    def test_double_check_reads_the_heard_words(self):
        """Not the phrase of the command that sounds like them, "Turn on the light" for "Turn off the light"."""
        heard = _heard('Recall Lumila', _word('Lyudmila', 0.9, 'Recall [Lumila]'), _word('Lyudmila', 0.9, 'Recall [Lumila]', 'Call *'))
        for yes, is_command in ((0.9, True), (0.02, False)):
            scores = {'Recall X': _scores(call=0.1, none=0), 'Call X': SCORES['Call X']}
            recognition = self.recognize(heard, scores=scores, yes={'Call X': yes})
            self.assertEqual(is_command, isinstance(recognition, Utterance))
            self.assertEqual(['Recall X'], [text for text, _ in self.decima.questions])

    def test_unsure_command_that_the_slots_model_names_too(self):
        """The double check decides"""
        call, photos, nothing = (f'\nintent: {intent_label(name)}' for name in (CALL.get_name(), PHOTOS.get_name(), 'none'))
        for scores, named, yes, is_command in (
            (_scores(call=-0.1, none=0), call, 0.9, True),
            (_scores(call=-0.1, none=0), call, 0.7, False),
            (_scores(call=-0.1, none=0), photos, 0.9, False),
            (_scores(call=-0.1, none=0), nothing, 0.9, False),
            (_scores(call=-0.1, none=0.4), call, 0.9, False),
        ):
            with self.subTest(scores=scores, named=named, yes=yes):
                self.assertEqual('Call Lumila', self.recognize(LUMILA, scores={'Call X': scores}, yes={'Call X': yes}))
                recognition = self.recognize(LUMILA, scores={'Call X': scores}, slots={'Call Lumila': named}, yes={'Call X': yes})
                self.assertEqual(is_command, isinstance(recognition, Utterance))
        # A command that is probable without it does not wait for it
        self.assertCommand(CALL, dict(person='L'), self.recognize(LUMILA, slots={}, yes={'Call X': 0.9}))
        # The slots model does not make a command less probable
        kwargs = dict(scores={'Call X': _scores(call=0.2, none=0)}, slots={'Call Lumila': call}, yes={'Call X': 0.9})
        self.assertCommand(CALL, dict(person='L'), self.recognize(LUMILA, probability_threshold=0.7, **kwargs))

    def test_options_that_sound_alike(self):
        """The other models tell that somebody is called, not which of them"""
        kwargs = dict(slots={'Call Lumila': f'\nintent: {intent_label(CALL.get_name())}'}, yes={'Call X': 0.99})
        for confidence, is_command in ((0.9, False), (0.5, True)):
            with self.subTest(confidence=confidence):
                heard = _heard('Call Lumila', *(_word(n, c, 'Call [Lumila]') for n, c in (('Lyudmila', 0.9), ('Oleg', confidence))))
                self.assertEqual(is_command, isinstance(self.recognize(heard, **kwargs), Utterance))
                self.assertEqual(is_command, len(self.decima.questions) > 0)  # its answer would change nothing
        # Even if one of them is heard as a word, and the other one in a phrase
        heard = _heard('Cole Lumila', _word('Oleg', 0.9, 'Cole [Lumila]'), _word('Lyudmila', 0.9, 'Cole [Lumila]', 'Call *'))
        call = _scores(call=0.8, none=-0.5)
        self.assertEqual(
            'Cole Lumila', self.recognize(heard, scores={'Cole X': call, 'Call X': call}, yes={'Cole X': 0.99, 'Call X': 0.99})
        )

    def test_double_check_chooses_the_command(self):
        scores = {'Call X': _scores(call=0.4, photos=0.35, none=-0.5)}
        self.assertCommand(CALL, dict(person='L'), self.recognize(LUMILA, scores=scores))
        for call, photos, expected in ((0.9, 0.05, CALL), (0.05, 0.9, PHOTOS), (0.76, 0.9, PHOTOS)):
            yes = {'Call X': call, 'Show the photos of X': photos}
            self.assertCommand(expected, dict(person='L'), self.recognize(LUMILA, scores=scores, yes=yes))

    def test_agreement_is_a_double_check_itself(self):
        slots = {'What is the weather': f'\nintent: {intent_label(WEATHER.get_name())}'}
        self.assertCommand(
            WEATHER, {}, self.recognize(_heard('What is the weather'), slots=slots, yes={}, intent_source=IntentSource.AGREEMENT)
        )
        self.assertEqual([], self.decima.questions)

    def test_variables_beside_the_option(self):
        """Without the slots model a command is rejected if something more could be said in it, and accepted if it could not"""
        minutes = VariableDub('minutes', CardinalDub(1, 60))
        person = VariableDub('person', PEOPLE)
        for template, is_command in (
            (Template(f'Call {person}', f'Call {person} in {minutes} minutes'), False),
            (Template(f'Call {person}', f'Call somebody in {minutes} minutes'), True),
        ):
            recognition = self.recognize(LUMILA, templates=[template.with_name(CALL.get_name())])
            self.assertEqual(is_command, isinstance(recognition, Utterance))

    def test_impossible_commands_are_not_checked(self):
        for scores in _scores(none=0.9), _scores(call=-0.2, none=0), _scores(none=-0.5):
            self.assertEqual('Call Lumila', self.recognize(LUMILA, scores={'Call X': scores}, yes={}))
            self.assertEqual([], self.decima.questions)

    def test_failures_are_not_hidden(self):
        wake = _heard('Wake Lumila in 5 minutes', _word('Lyudmila', 0.99, 'Wake [Lumila] in 5 minutes'))
        for heard, error, kwargs in (
            (LUMILA, 'The collection is empty', dict(chroma_fails=(None,))),
            (LUMILA, 'The collection is empty', dict(chroma_fails=(OPTION_COLLECTION,))),
            (LUMILA, 'KeyError', dict(yes={})),
            (wake, 'KeyError', dict(slots={})),
        ):
            result = self.run_service(heard, **kwargs)
            self.assertIsNone(result.recognition)
            self.assertIn(error, result.error)
