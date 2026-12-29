from dataclasses import dataclass
from typing import Iterable
from grammatron import OptionsDub, Template
from chara.common import ICase
from chara.paraphrasing.common import ParsedTemplate

# What else a person may want in connection with an option of a command. Each request to the LLM is about one of these wishes,
# because for just "something else" it writes the commands themselves
OPTION_NEGATIVE_WISHES = (
    'to know a fact about it: what, who, where, when, how many, how much',
    'to find or to show something about it: photos, news, reviews, a phone number, the opening hours',
    'to buy, order, book or sell something in connection with it',
    'to write or to send a message with it',
    'to be reminded about it, or to put it into a list, a note or a calendar',
    'to switch, set, open, clean or repair something in connection with it',
    'nothing from the assistant: it is a memory, an opinion, a complaint, a plan, or a question to another person in the room',
    # The command itself, but not to be done: with a negation, or told in the past. The prompt has other words for these two
    'prohibition',
    'story',
)


@dataclass
class NegativeCase(ICase):
    language: str
    batch_index: int
    phrase: str | None = None


@dataclass
class OptionNegativeCase(ICase):
    """Phrases with an option of the commands, which are none of these commands"""
    variable: str  # with the braces, as in the commands
    description: str | None
    commands: list[str]  # all the commands that have this variable
    language: str
    wish: str  # one of OPTION_NEGATIVE_WISHES
    phrase: str | None = None

    @staticmethod
    def create(templates: Iterable[Template], languages: Iterable[str]) -> 'list[list[OptionNegativeCase]]':
        """The cases for each language and each variable with options that these commands have"""
        commands, descriptions = {}, {}
        for parsed in (alternative for t in templates for first in ParsedTemplate.parse(t) for alternative in first.all_alternatives):
            with_options = {
                f'{{{variable.name}}}': variable.description
                for variable in parsed.variables if isinstance(variable.dub, OptionsDub)
            }
            for fragment in parsed.fragments:
                if fragment.name in with_options:
                    commands.setdefault(fragment.name, set()).add(parsed.representation)
                    descriptions.setdefault(fragment.name, with_options[fragment.name])
        return [
            [
                OptionNegativeCase(variable, descriptions[variable], sorted(commands[variable]), language, wish)
                for wish in OPTION_NEGATIVE_WISHES
            ]
            for language in languages for variable in commands
        ]
