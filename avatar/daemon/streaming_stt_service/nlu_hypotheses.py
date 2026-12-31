"""Which command was said, by everything that may have been heard and by the scores that Chroma has given to it"""
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from math import exp
from typing import Any, Iterable
from grammatron import OptionsDub, Template, VariableDub
from .nlu_slots import template_variables, NO_INTENT
from .nlu_text_event import HeardOption, HeardText

# How fast the odds of an intent grow with its score
SHARPNESS = 6
# The odds that the option of a command is not in its list, about 1 to 3
NOT_LISTED = 0.3
# A command that needs no option is seldom said with one of another command: "Good night, Anna". "What time is it in Paris" is not a command
WITH_ALIEN_OPTION = 0.1
# How sure it is that an option is meant, if it is written in the text. "Tell me the time" is not about the song "Time"
WRITTEN = 0.9
# "No" of the double check is almost always right, but "yes" is also its answer to "I called Anna". So "yes" with these odds changes
# nothing, and a surer one multiplies the odds of the command by no more than MOST_SUPPORT
NEUTRAL_YES, MOST_SUPPORT = 3, 2
# How fast the odds of a heard text grow with its familiarity, see IChroma.familiarity. English words in Russian letters are as probable
# by the sound as in their own, but nobody says "Ай вона спик ту Анна"
SHARPNESS_OF_FAMILIARITY = 10
# It stands for any option in the texts for Chroma. The name of the variable would name the command: "Don't call artist"
ANY_OPTION = 'X'


def odds_of_score(score: float) -> float:
    """By the score of an intent from Chroma. Its known phrases have about 1, so a greater score does not make it surer"""
    return exp(SHARPNESS * min(score, 1))


@dataclass(frozen=True)
class VoiceCommand:
    intent: str  # `none` for a phrase that is not a command
    variable: str | None = None
    value: Any = None  # the option of the variable
    is_listed: bool = True  # False for a command that needs an option, if none of its options was heard


@dataclass
class Reading:
    """What may have been said if a text was heard: the text itself, or with an option or a phrase of the commands in it"""
    # For Chroma, with ANY_OPTION for the option. None for an option said alone, if there is no command for such an answer
    text: str | None
    odds: float = 1  # against the text itself
    commands: tuple[VoiceCommand, ...] = ()  # the ones that have this option
    option: str | None = None
    place: range = range(0)  # of the option in the heard text
    is_phrase: bool = False  # a phrase of the commands is instead of the heard words
    scores: dict[str, float] = field(default_factory=dict)  # that Chroma gives to the text, by intent


@dataclass
class Hearing:
    """One of the texts that were heard in the same sound"""
    text: str
    probability: float
    readings: list[Reading]  # the first one is the text itself
    familiarity: float = 0  # of the text to Chroma. Only the differences between the texts matter


@dataclass
class Candidate:
    command: VoiceCommand
    any_option: float  # the probability of the command with any of the options that were heard in the same place: "Call X"
    share: float  # of its option among them
    # The heard text and its reading that speak for this command the most. The readings with a phrase of the commands instead of
    # the heard words are the last: the double check would agree with the phrase, and "Turn off the light" sounds like "Turn on the light"
    text: str
    reading: str
    yes: float | None = None  # the answer of the double check, see `confirmed`

    @property
    def probability(self) -> float:
        return self.any_option * self.share

    def confirmed(self, yes: float) -> float:
        """
        `any_option`, if another model says with the probability `yes` that the user wants "Call X": the odds of two independent
        opinions are multiplied
        """
        odds = self.any_option / max(1 - self.any_option, 1e-15) * min(yes / max(1 - yes, 1e-15) / NEUTRAL_YES, MOST_SUPPORT)
        return odds / (1 + odds)


class VoiceCommands:
    """The commands that may be said in one context"""
    def __init__(self, templates: Iterable[Template]):
        self.templates = {template.get_name(): template for template in templates}
        self.by_option: dict[str, list[VoiceCommand]] = {}
        # The commands by the options in the place of `*`, see IGigaAM.transcribe
        self.phrases: dict[str, dict[str, list[VoiceCommand]]] = {}
        self.spelling: dict[str, str] = {}  # "Kitchen" of one command is "kitchen" of another one
        for name, template in self.templates.items():
            variable, options = option_variable(template), template_options(template)
            commands = {
                self.spelling.setdefault(text.casefold(), text): VoiceCommand(name, variable, value) for text, value in options.items()
            }
            for text, command in commands.items():
                self.by_option.setdefault(text, []).append(command)
            for phrase in template_phrases(template):
                of_phrase = self.phrases.setdefault(phrase, {})
                for text in commands if '*' in phrase else ():
                    of_phrase.setdefault(text, []).append(commands[text])
        self.options_count = Counter(command.intent for commands in self.by_option.values() for command in commands)
        self.needing_option = {name for name, template in self.templates.items() if needs_option(template)}
        self.words = {name: template_words(template) for name, template in self.templates.items()}

    def find_options(self, text: str) -> list[HeardOption]:
        """The options that are written in the text"""
        if len(self.by_option) == 0:
            return []
        options, result = '|'.join(re.escape(option) for option in sorted(self.by_option, key=len, reverse=True)), []
        for match in re.finditer(rf'(?<!\w)(?:{options})(?!\w)', text, re.IGNORECASE):
            before, after = (' '.join(re.findall(r"[\w'’-]+", part)) for part in (text[:match.start()], text[match.end():]))
            word = self.spelling.get(match.group().casefold())
            result.append(HeardOption(word, None, WRITTEN, before, match.group(), after))
        return result

    def read(self, heard: HeardText) -> Hearing:
        readings = {}
        # The surest first: an option may have several texts, and one is enough
        for option in heard.found if heard.found is not None else self.find_options(heard.text):
            known = self.by_option if option.phrase is None else self.phrases.get(option.phrase, {})
            commands = tuple(known.get(option.word, ()))
            if option.word is not None and len(commands) == 0:
                continue
            if option.phrase is not None:
                pattern = option.phrase.replace('*', ANY_OPTION)
            else:
                pattern = ' '.join(part for part in (option.before, ANY_OPTION, option.after) if part != '')
            start = len(option.before)
            readings.setdefault((pattern, commands), Reading(
                pattern if pattern != ANY_OPTION or '*' in self.phrases else None, self._odds(option.confidence, commands), commands,
                option.word, range(start, start + len(option.heard)), option.phrase is not None,
            ))
        return Hearing(heard.text, heard.probability, [Reading(heard.text), *readings.values()])

    def _odds(self, confidence: float, commands: tuple[VoiceCommand, ...]) -> float:
        odds = confidence / max(1 - confidence, 1e-15)
        if len(commands) == 0:
            return odds
        # For GigaAM, all the words that it looks for are equally probable, but only some of them are the options of the command
        return odds * len(self.by_option) / min(self.options_count[command.intent] for command in commands)

    def question(self, command: VoiceCommand) -> str:
        """
        Whether the user wants this command, for a model that reads `Candidate.reading`: ANY_OPTION stands for the option in both.
        The variables that were not heard are only named: "Set the timer for duration"
        """
        template = self.templates[command.intent]
        sequences = template.get_language_to_sequences()[template.get_default_parameters().language]
        # The phrases with the option if it was heard, otherwise those without variables. If there are none, all of them
        suitable = [s for s in sequences if command.variable in ([variable.name for variable in s.get_variables()] or [None])]
        phrases = [
            re.sub(r'{(\w+)}', lambda name: ANY_OPTION if name[1] == command.variable else name[1], s.get_human_readable_representation())
            for s in suitable or sequences
        ]
        return 'Does the user want this: ' + ' or '.join(f'"{phrase}"' for phrase in phrases) + '?'

    def compare(self, hearings: Iterable[Hearing]) -> list[Candidate]:
        """
        Everything that could have been said has a weight, and its probability is the share of this weight in the sum of all of them.
        A command weighs `odds_of_score`, and so does a phrase that is not a command. It is the average over the heard texts, by their
        probabilities and familiarity, and over the readings of each one, by their odds. Something unknown weighs 1.
        The most probable candidates are the first.
        """
        weights, best, hearings = Counter(), {}, list(hearings)
        odds = [hearing.probability * exp(SHARPNESS_OF_FAMILIARITY * hearing.familiarity) for hearing in hearings]
        for hearing, odds_of_hearing in zip(hearings, odds):
            for command, weight, reading in self._weigh(hearing, odds_of_hearing / sum(odds)):
                weights[command] += weight
                rank = not reading.is_phrase, weight
                if command not in best or rank > best[command][0]:
                    best[command] = rank, hearing, reading
        # If a command needs an option, and none of its list was heard, its own probability is still the one that it has if the slots
        # model reads the option: this model knows the options in the languages that the template does not have, "чай" for "tea"
        against_others = {command: weight * (1 if command.is_listed else NOT_LISTED) for command, weight in weights.items()}
        total, candidates = 1 + sum(against_others.values()), []
        for command, weight in weights.items():
            _, hearing, reading = best[command]
            others = total - against_others[command]
            rivals = {c for r in hearing.readings if _overlap(r.place, reading.place) for c in r.commands if c.intent == command.intent}
            alike = sum(against_others.get(c, 0) for c in rivals - {command})  # the same command with the other options
            share = weight / max(weight + alike, 1e-15)
            candidates.append(Candidate(command, (weight + alike) / (weight + others), share, hearing.text, reading.text))
        return sorted(candidates, key=lambda candidate: -candidate.probability)

    def _weigh(self, hearing: Hearing, probability: float) -> Iterable[tuple[VoiceCommand, float, Reading]]:
        itself = hearing.readings[0]
        all_odds = sum(reading.odds for reading in hearing.readings)

        def weight(share: float, score: float) -> float:
            return probability * share * odds_of_score(score)

        def without_option(intent: str) -> VoiceCommand:
            return VoiceCommand(intent, is_listed=intent not in self.needing_option)

        def best_score(intent: str, *others: Reading) -> float:
            """Of the text itself and the others: "Play X from the beginning" may be about a film or a radio station"""
            return max(reading.scores.get(intent, -1) for reading in (itself, *others))

        for reading in hearing.readings:
            share = reading.odds / all_odds
            if len(reading.commands) == 0:
                for intent, score in reading.scores.items():
                    if intent == NO_INTENT or intent in self.templates:
                        if reading is itself and intent not in self.needing_option:
                            # "It's a bit dark" is as much about the light as "It's a X dark", with the room "Bad" that was hardly heard
                            score = best_score(intent, *(
                                r for r in hearing.readings if not r.is_phrase and intent in {command.intent for command in r.commands}
                            ))
                        yield without_option(intent), weight(share, score), reading
                continue
            # Two options at different places were both said: "What is the weather in Paris tomorrow"
            rivals = 1 + sum(other.odds for other in hearing.readings if _overlap(reading.place, other.place))
            if reading.text is not None:  # an option said alone names no command
                for command in reading.commands:
                    yield command, weight(reading.odds / rivals, best_score(command.intent, reading)), reading
            scores = reading.scores if reading.text is not None else itself.scores
            yield VoiceCommand(NO_INTENT), weight(share, scores.get(NO_INTENT, -1)), reading
            # Another command is judged by the text itself: "Good night, Anna". The option says nothing against a command that has
            # its words: "Tell me the time", if there is the song "Time"
            for intent in self.templates.keys() & itself.scores.keys() - {command.intent for command in reading.commands}:
                command = without_option(intent)
                is_alien = command.is_listed and not _words(reading.option) <= self.words[intent]
                yield command, weight(share * (WITH_ALIEN_OPTION if is_alien else 1), itself.scores[intent]), itself


def share_options(hearings: list[HeardText]) -> list[HeardText]:
    """
    All the texts were heard in the same sound, so an option of one of them may have been said in the same place of the others:
    "Call Lou" and "Кол Людмила" are "Call Lyudmila". Its odds are as many times less as its own text is less probable
    """
    return [
        replace(heard, found=_with_others(heard, [other for other in hearings if other is not heard]))
        if heard.found is not None else heard for heard in hearings
    ]


def _with_others(heard: HeardText, others: list[HeardText]) -> list[HeardOption]:
    found = {(option.word, option.phrase): option for option in reversed(heard.found)}  # the surest of the same ones
    words = re.findall(r"[\w'’-]+", heard.text)
    for other in others:
        for option in other.found or ():
            if option.phrase is not None:
                continue
            odds = option.confidence / max(1 - option.confidence, 1e-15) * min(1, other.probability / max(heard.probability, 1e-15))
            confidence, own = odds / (1 + odds), found.get((option.word, None))
            if own is not None:
                found[option.word, None] = replace(own, confidence=max(own.confidence, confidence))
                continue
            start, stop = len(option.before.split()), len(words) - len(option.after.split())
            if 0 < stop - start <= len(option.heard.split()) + 1:
                before, instead, after = (' '.join(part) for part in (words[:start], words[start:stop], words[stop:]))
                found[option.word, None] = HeardOption(option.word, None, confidence, before, instead, after)
    return sorted(found.values(), key=lambda option: -option.confidence)


def _overlap(one: range, other: range) -> bool:
    return one.start < other.stop and other.start < one.stop


def _words(text: str) -> set[str]:
    return set(re.findall(r'\w+', text.casefold()))


def _sequences(template: Template) -> list[tuple[VariableDub, ...]]:
    """
    The variables of each sequence of the template, in all its languages. Those inside an agreement, "two apples", are not here:
    the dataset does not put the names of the variables in their places either
    """
    return [
        tuple(dub for dub in sequence.sequence if isinstance(dub, VariableDub))
        for sequences in template.get_language_to_sequences().values() for sequence in sequences
    ]


def option_variable(template: Template) -> str | None:
    """The name of the only variable with options. If there are several, it is not known which of them a heard option is for"""
    names = [name for name, variable in template_variables(template).items() if isinstance(variable.dub, OptionsDub)]
    return names[0] if len(names) == 1 else None


def template_options(template: Template) -> dict[str, Any]:
    """The value for each text of an option of `option_variable`, in all the languages of the template"""
    name, options = option_variable(template), {}
    for sequence in _sequences(template):
        for variable in sequence:
            if variable.name == name and isinstance(variable.dub, OptionsDub):
                for value, texts in variable.dub.value_to_strs.items():
                    options |= {text: value for text in texts if text not in options}
    return options


def template_phrases(template: Template) -> list[str]:
    """Its phrases without variables, and those where the only variable is `option_variable`, with `*` for it"""
    name = option_variable(template)
    phrases = [
        sequence.get_human_readable_representation().replace(f'{{{name}}}', '*')
        for sequences in template.get_language_to_sequences().values() for sequence in sequences
        if [variable.name for variable in sequence.get_variables()] in ([], [name])
    ]
    return list(dict.fromkeys(phrases))  # "Radio *" may be the same in two languages


def template_words(template: Template) -> set[str]:
    """The words of all its phrases, with all the options"""
    texts = []
    for part in (p for sequences in template.get_language_to_sequences().values() for s in sequences for p in s.get_leaves()):
        if not isinstance(part, VariableDub):
            texts.append(part.get_human_readable_representation())
        elif isinstance(part.dub, OptionsDub):
            texts += [text for of_value in part.dub.value_to_strs.values() for text in of_value]
    return _words(' '.join(texts))


def needs_option(template: Template) -> bool:
    """Whether the command cannot be said without an option"""
    name = option_variable(template)
    return name is not None and all(any(variable.name == name for variable in sequence) for sequence in _sequences(template))
