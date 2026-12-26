"""Which command was said, by what Nemotron has heard and by the scores that Chroma has given to it"""
from collections import Counter
from dataclasses import dataclass
from math import exp, inf
from typing import Any, Iterable
from grammatron import Template
from .nlu_slots import needs_option, option_variable, slots_to_values, template_options, NO_INTENT

# How fast the odds of an intent grow with its score, fitted on MASSIVE, a public dataset of voice commands
SHARPNESS = 6
# It is assumed that three times out of four the option of a command is in its list
NOT_LISTED = 0.3


@dataclass(frozen=True)
class Command:
    intent: str  # `none` for a phrase that is not a command
    variable: str | None = None
    value: Any = None  # the option of the variable
    is_listed: bool = True  # False for a command with something that is not in its list of options


@dataclass(frozen=True)
class FoundOption:
    """An option that Nemotron has found in the sound, with one of the commands that have it"""
    command: Command
    word: str
    place: range  # in the text
    odds: float  # that the word was said
    score: float  # of the command, for the text with the name of the variable instead of the option
    none_score: float  # of a phrase that is not a command, for the same text: "Who is person"

    def excludes(self, other: 'FoundOption') -> bool:
        """Only one option of a command is meant, and only one word was said at one place"""
        is_at_one_place = self.place.start < other.place.stop and other.place.start < self.place.stop
        return self.command.intent == other.command.intent or self.word != other.word and is_at_one_place


def command_probabilities(
        scores: dict[Command, float], found: Iterable[FoundOption] = (), incomplete: dict[str, float] | None = None,
) -> dict[Command, float]:
    """
    Everything that could have been said has a weight, and its probability is the share of this weight in the sum of all of them:

    - something unknown: 1
    - a command: e^(6 * its score), multiplied by the probability that its option was said, or that none of its options was
    - a command with something that is not in its list of options: 0.3 * e^(6 * its score), multiplied by the probability that none
      of its options was said. Of its scores for the text and for the texts with the variable, the one that gives the greatest weight
    - a phrase that is not a command: e^(6 * its score), the average for the text and for the texts with the variables, by the odds

    The odds of an option stand against 1 and the odds of the options that it excludes. The other words do not make its command
    less probable: "tomorrow" in "what is the weather in Paris tomorrow". A word that several commands have was said only once.

    `scores` are for the text. `incomplete` are the scores of the commands that need an option, by intent, if the text does not have it.
    The result has everything but something unknown.
    """
    found, none = sorted(found, key=lambda option: option.odds), Command(NO_INTENT)
    words = {option.word: option for option in found}.values()  # with the greatest odds, if several commands have the word
    weights = Counter({command: _weight(score) for command, score in scores.items()})
    not_listed = Counter({intent: _weight(score) for intent, score in (incomplete or {}).items()})

    weights[none] += sum(word.odds * _weight(word.none_score) for word in words)
    weights[none] /= 1 + sum(word.odds for word in words)
    for intent in {option.command.intent for option in found}:
        odds = sum(option.odds for option in found if option.command.intent == intent)
        not_listed[intent] /= 1 + odds
        for command in scores:
            if command.intent == intent:
                weights[command] /= 1 + odds
    for option in found:
        excluded = {other.word: other.odds for other in found if option.excludes(other)}
        weight = _weight(option.score) / (1 + sum(excluded.values()))
        weights[option.command] += option.odds * weight
        not_listed[option.command.intent] = max(not_listed[option.command.intent], weight)
    for intent, weight in not_listed.items():
        weights[Command(intent, is_listed=False)] = NOT_LISTED * weight

    total = 1 + weights.total()
    return {command: weight / total for command, weight in weights.items()}


def _weight(score: float) -> float:
    return exp(SHARPNESS * score)


class Commands:
    """The commands that may be said in one context"""
    def __init__(self, templates: Iterable[Template]):
        self.templates = {template.get_name(): template for template in templates}
        self.by_option: dict[str, list[Command]] = {}
        for name, template in self.templates.items():
            for text, value in template_options(template).items():
                self.by_option.setdefault(text, []).append(Command(name, option_variable(template), value))
        self.options_count = Counter(command.intent for commands in self.by_option.values() for command in commands)
        self.needing_option = {name for name, template in self.templates.items() if needs_option(template)}

    def patterns(self, found: list[dict]) -> list[str]:
        """
        The texts with the names of the variables instead of the found options, "Call person" for "Call Lumila".
        An option said alone has none: no other word names the command, and it may be an answer to the assistant.
        `found` is what Nemotron has found, see INemotron.transcribe.
        """
        options = [(word, commands) for word, commands in self._options(found) if word['before'] != '' or word['after'] != '']
        return list(dict.fromkeys(_pattern(word, command) for word, commands in options for command in commands))

    def read_options(self, slots: dict[str, str] | None) -> dict[str, Command]:
        """
        The commands with the options that the slots model has read in the text, by intent. It knows them in the languages
        that the template does not have, "чай" for "tea", while in the sound only the texts of the template are looked for.
        """
        commands = {}
        for intent, template in self.templates.items():
            variable, values = option_variable(template), slots_to_values(template, slots or {}) or {}
            if variable in values:
                commands[intent] = Command(intent, variable, values[variable])
        return commands

    def probabilities(
            self, scores: dict[str, float], found: list[dict] | None, pattern_scores: dict[str, dict[str, float]],
            slots: dict[str, str] | None = None,
    ) -> dict[Command, float]:
        """
        `scores` are for the text, by intent, and `pattern_scores` are the same for each of `patterns(found)`.
        A command that needs an option is not named by the text alone, unless the slots model has read the option,
        or the options were not looked for in the sound: then `found` is None.
        """
        read = self.read_options(slots)
        scores = {intent: score for intent, score in scores.items() if intent == NO_INTENT or intent in self.templates}
        incomplete = {
            intent: score for intent, score in scores.items()
            if found is not None and intent in self.needing_option and intent not in read
        }
        by_text = {read.get(intent, Command(intent)): score for intent, score in scores.items() if intent not in incomplete}
        return command_probabilities(by_text, [
            self._found_option(word, command, pattern_scores.get(_pattern(word, command), {}), scores)
            for word, commands in self._options(found or []) for command in commands
        ], incomplete)

    def _found_option(self, word: dict, command: Command, of_pattern: dict[str, float], of_text: dict[str, float]) -> FoundOption:
        place = range(len(word['before']), len(word['before']) + len(word['heard']))
        # For Nemotron, all the words that it looks for are equally probable, but only some of them are the options of the command
        odds = word['confidence'] / max(1 - word['confidence'], 1e-15) * len(self.by_option) / self.options_count[command.intent]
        # An option said alone has no pattern, and Chroma may have been trained without this command
        score, none_score = of_pattern.get(command.intent, -inf), of_pattern.get(NO_INTENT, of_text.get(NO_INTENT, -inf))
        return FoundOption(command, word['word'], place, odds, score, none_score)

    def _options(self, found: list[dict]) -> list[tuple[dict, tuple[Command, ...]]]:
        """The found options with their commands. If an option was found by several of its texts, only by the surest one"""
        options = {}
        for word in found:
            options.setdefault(tuple(self.by_option.get(word['word'], ())), word)
        return [(word, commands) for commands, word in options.items()]


def _pattern(word: dict, command: Command) -> str:
    return ' '.join(part for part in (word['before'], command.variable, word['after']) if part != '')
