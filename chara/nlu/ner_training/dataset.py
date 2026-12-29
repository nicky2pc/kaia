import random
import re
from datetime import timedelta
from typing import Iterable
from grammatron import CardinalDub, OrdinalDub, DubParameters, TimedeltaDub
from grammatron.dubs.implementation.categorical_variable_dub import string_values_to_values
from avatar.daemon.streaming_stt_service.nlu_slots import slots_to_text, timedelta_to_text, no_command_text

# TextDatasetPipeline stores durations and ordinals as English words, whatever the language of the text
_CARDINALS = string_values_to_values(CardinalDub(0, 120), DubParameters())
_ORDINALS = string_values_to_values(OrdinalDub(1, 10), DubParameters())
_UNITS = {'hour': 'hours', 'hours': 'hours', 'minute': 'minutes', 'minutes': 'minutes', 'second': 'seconds', 'seconds': 'seconds'}


def _parse_duration(text: str) -> timedelta | None:
    parts = {}
    for chunk in re.split(r',\s*|\s+and\s+', text.strip().lower()):
        words = chunk.split()
        if len(words) < 2 or words[-1] not in _UNITS:
            return None
        number = ' '.join(words[:-1])
        if number not in _CARDINALS:
            return None
        parts[_UNITS[words[-1]]] = _CARDINALS[number]
    return timedelta(**parts) if parts else None


def record_to_slots(record: dict) -> dict[str, str] | None:
    """The target slots of a text-dataset record, None if a value cannot be read."""
    slots = {}
    for variable in record['values']:
        name, value = variable['name'], variable['value']
        if variable['type'] == 'TimedeltaDub':
            duration = _parse_duration(value)
            if duration is None:
                return None
            slots[name] = timedelta_to_text(duration)
        elif variable['type'] == 'OrdinalDub':
            if value.lower() not in _ORDINALS:
                return None
            slots[name] = str(_ORDINALS[value.lower()])
        elif variable['type'] == 'CardinalDub':
            # NLUService reads numbers only as digits
            if value.isdigit():
                slots[name] = value
            elif value.lower() in _CARDINALS:
                slots[name] = str(_CARDINALS[value.lower()])
            else:
                return None
        else:
            slots[name] = value
    return slots


def record_to_sample(record: dict) -> dict | None:
    slots = record_to_slots(record)
    if slots is None:
        return None
    return dict(INPUT=record['text'], OUTPUT=slots_to_text(slots, record['intent']))


def negative_to_sample(text: str) -> dict:
    """A phrase that is not a command: the model must answer `intent: none`"""
    return dict(INPUT=text, OUTPUT=no_command_text())


_NAMES = (
    'Kaia', 'Emma', 'Oliver', 'Grace', 'Jack', 'Sophie', 'Henry', 'Hannah', 'Lukas', 'Greta', 'Jonas', 'Felix',
    'Кайя', 'Анна', 'Максим', 'Полина', 'Тимур', 'Зоя', 'Егор', 'Нина',
)


def add_other_words(sample: dict, phrases: list[str], rnd: random.Random) -> dict:
    """
    The same sample with something beside it that means nothing for it: a name by which the assistant is called, "Hey Kaia, stop the
    alarm" or "Stop the alarm, Kaia", or one of `phrases`. Otherwise the model takes any name for a value
    """
    text = sample['INPUT']
    if len(phrases) == 0 or rnd.random() < 0.5:
        name = rnd.choice(_NAMES)
        if rnd.random() < 1 / 3:
            words, mark = re.fullmatch(r'(.*?)([.!?]*)', text, re.DOTALL).groups()
            text = f'{words}, {name}{mark}'
        else:
            text = text if text.startswith(('I ', "I'")) else text[:1].lower() + text[1:]
            text = f"{rnd.choice(['', 'Hey ' if name.isascii() else 'Эй, '])}{name}, {text}"
    else:
        both = rnd.sample([text, rnd.choice(phrases)], 2)
        text = ' '.join(t if t.endswith(('.', '!', '?')) else f'{t}.' for t in both)
    return dict(sample, INPUT=text)


_TIMER_PHRASES = {
    'en': ['Set the timer for {}', 'Set a timer for {}', 'Timer for {}', 'Can you set a timer for {}?', 'Start a timer for {}'],
    'de': ['Stell einen Timer auf {}', 'Stelle den Timer auf {}', 'Timer auf {}', 'Kannst du einen Timer für {} stellen?'],
    'ru': ['Поставь таймер на {}', 'Установи таймер на {}', 'Таймер на {}', 'Засеки {}', 'Можешь поставить таймер на {}?'],
}

# How durations are said, but TimedeltaDub does not render them. In minutes
_SAID_DURATIONS = {
    'en': {
        'half a minute': 0.5, 'a minute': 1, 'a minute and a half': 1.5, '1.5 minutes': 1.5, 'a quarter of an hour': 15,
        'half an hour': 30, 'three quarters of an hour': 45, 'an hour': 60, 'an hour and a half': 90, '1.5 hours': 90,
        'two and a half minutes': 2.5, '2.5 minutes': 2.5, 'three and a half minutes': 3.5, '3.5 minutes': 3.5,
        'two and a half hours': 150, '2.5 hours': 150, 'three and a half hours': 210, '3.5 hours': 210,
    },
    'de': {
        'eine halbe Minute': 0.5, 'anderthalb Minuten': 1.5, '1,5 Minuten': 1.5, 'eine Viertelstunde': 15,
        'eine halbe Stunde': 30, 'eine Dreiviertelstunde': 45, 'anderthalb Stunden': 90, 'eineinhalb Stunden': 90, '1,5 Stunden': 90,
        'zweieinhalb Minuten': 2.5, '2,5 Minuten': 2.5, 'dreieinhalb Minuten': 3.5, '3,5 Minuten': 3.5,
        'zweieinhalb Stunden': 150, '2,5 Stunden': 150, 'dreieinhalb Stunden': 210, '3,5 Stunden': 210,
    },
    'ru': {
        'полминуты': 0.5, 'минуту': 1, 'полторы минуты': 1.5, '1,5 минуты': 1.5, 'четверть часа': 15, 'полчаса': 30, 'час': 60,
        'полтора часа': 90, '1,5 часа': 90,
        'две с половиной минуты': 2.5, '2,5 минуты': 2.5, 'три с половиной минуты': 3.5, '3,5 минуты': 3.5,
        'два с половиной часа': 150, '2,5 часа': 150, 'три с половиной часа': 210, '3,5 часа': 210,
    },
}

# Russian timer phrases need the accusative: "на одну минуту", not "на одна минута"
_RU_ACCUSATIVE = [('одна ', 'одну '), ('минута', 'минуту'), ('секунда', 'секунду')]


def synthetic_timer_records(intent: str, languages: Iterable[str], per_language: int = 60, seed: int = 0) -> list[dict]:
    """
    Short timers, because the dataset has few of them. `per_language` of them have a random duration rendered by grammatron's
    TimedeltaDub. The durations that it cannot render, "half an hour", are added in each of the phrases.
    """
    rnd = random.Random(seed)
    dub = TimedeltaDub()
    records = []
    for language, phrases in _TIMER_PHRASES.items():
        if language not in languages:
            continue
        timers = []
        for i in range(per_language):
            kind = i % 4
            if kind == 0:
                duration = timedelta(minutes=rnd.randint(1, 59))
            elif kind == 1:
                duration = timedelta(seconds=rnd.choice([5, 10, 15, 20, 30, 40, 45, 50]))
            elif kind == 2:
                duration = timedelta(hours=rnd.randint(1, 12))
            else:
                duration = timedelta(minutes=rnd.randint(1, 59), seconds=rnd.choice([10, 15, 20, 30, 45]))
            said = dub.to_str(duration, DubParameters(language=language, spoken=i % 8 < 4))  # "18 minutes" as well as "eighteen minutes"
            if language == 'ru':
                for old, new in _RU_ACCUSATIVE:
                    said = said.replace(old, new)
            timers.append((rnd.choice(phrases), said, duration))
        for said, minutes in _SAID_DURATIONS[language].items():
            timers += [(phrase, said, timedelta(minutes=minutes)) for phrase in phrases]
        for phrase, said, duration in timers:
            records.append(dict(
                text=phrase.format(said),
                intent=intent,
                language=language,
                values=[dict(name='duration', type='TimedeltaDub', value=dub.to_str(duration, DubParameters()))],
            ))
    return records
