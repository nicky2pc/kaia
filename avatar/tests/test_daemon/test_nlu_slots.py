from datetime import timedelta
from enum import Enum
from unittest import TestCase
from grammatron import Template, VariableDub, TimedeltaDub, CardinalDub, OrdinalDub, OptionsDub, PluralAgreement
from avatar.daemon.streaming_stt_service.nlu_slots import (
    slots_to_text, text_to_slots, slots_to_values, needs_option, option_variable, template_options,
)


class Day(Enum):
    Today = 0
    Tomorrow = 1


SET_TIMER = Template(f"Set the timer for {VariableDub('duration', TimedeltaDub())}")
CANCEL_TIMER = Template('Cancel the timer', f"Cancel the {VariableDub('index', OrdinalDub(1, 10))} timer")
DATE = Template('What is the date?', f"What date is {VariableDub('delta', OptionsDub(Day))}?")
CHARACTER = Template(f"I want to talk with {VariableDub('character', OptionsDub(['Ocean', 'Forest']))}")


class SlotsFormatTestCase(TestCase):
    def test_intent_line(self):
        self.assertEqual('\nintent: TimerIntents.set\nduration: 5m', slots_to_text(dict(duration='5m'), 'kaia.skills.TimerIntents.set'))
        self.assertEqual(dict(intent='TimerIntents.set', duration='5m'), text_to_slots('\nintent: TimerIntents.set\nduration: 5m'))

    def test_round_trip(self):
        slots = dict(duration='5m', index='2')
        self.assertEqual('\nduration: 5m\nindex: 2', slots_to_text(slots))
        self.assertEqual(slots, text_to_slots(slots_to_text(slots)))

    def test_empty(self):
        self.assertEqual('\n-', slots_to_text({}))
        self.assertEqual({}, text_to_slots('\n-'))

    def test_not_slots(self):
        self.assertIsNone(text_to_slots('set the timer for five minutes'))

    def test_values(self):
        self.assertEqual(dict(duration=timedelta(hours=1, minutes=30)), slots_to_values(SET_TIMER, dict(duration='1h 30m')))
        self.assertEqual(dict(index=3), slots_to_values(CANCEL_TIMER, dict(index='3')))
        self.assertEqual(dict(delta=Day.Tomorrow), slots_to_values(DATE, dict(delta='tomorrow')))
        self.assertEqual(dict(character='Forest'), slots_to_values(CHARACTER, dict(character='forest')))

    def test_values_that_do_not_fit(self):
        self.assertIsNone(slots_to_values(SET_TIMER, dict(duration='five minutes')))
        self.assertIsNone(slots_to_values(SET_TIMER, dict(duration='0m')))
        self.assertIsNone(slots_to_values(CANCEL_TIMER, dict(index='11')))
        self.assertIsNone(slots_to_values(CHARACTER, dict(character='Cliff')))
        self.assertIsNone(slots_to_values(CHARACTER, dict(dish='tea')))


class TemplateOptionsTestCase(TestCase):
    def test_options(self):
        self.assertEqual(('delta', {'Today': Day.Today, 'Tomorrow': Day.Tomorrow}), (option_variable(DATE), template_options(DATE)))
        self.assertEqual({'Ocean': 'Ocean', 'Forest': 'Forest'}, template_options(CHARACTER))
        for template in (SET_TIMER, CANCEL_TIMER):
            self.assertEqual((None, {}), (option_variable(template), template_options(template)))

    def test_options_of_all_the_languages(self):
        template = Template(
            en=f"Play {VariableDub('style', OptionsDub(dict(Jazz=1, Blues=2)))}",
            ru=f"Поставь {VariableDub('style', OptionsDub(dict(Джаз=1, Блюз=2)))}",
        )
        self.assertEqual({'Jazz': 1, 'Blues': 2, 'Джаз': 1, 'Блюз': 2}, template_options(template))

    def test_several_variables_with_options(self):
        rooms = OptionsDub(['kitchen', 'hall'])
        walk = Template(f"From the {VariableDub('start', rooms)} to the {VariableDub('end', rooms)}")
        self.assertEqual((None, {}, False), (option_variable(walk), template_options(walk), needs_option(walk)))

    def test_option_inside_an_agreement(self):
        fruit = VariableDub('fruit', OptionsDub(['apple', 'pear']))
        buy = Template(f"Buy {PluralAgreement(VariableDub('amount', CardinalDub(1, 100)), fruit)}")
        self.assertEqual(({}, False), (template_options(buy), needs_option(buy)))

    def test_needs_option(self):
        self.assertEqual([True, False, False, False], [needs_option(template) for template in (CHARACTER, DATE, SET_TIMER, CANCEL_TIMER)])
