import itertools
from dataclasses import dataclass, field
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
# The same for the thing that a command is about: "Turn off the light" and "Dim the light" for "Turn on the light"
COMMAND_NEGATIVE_WISHES = (
    'the opposite of the command, or to set, change or cancel the same thing',
    'to change how strong, loud, bright, fast or long it is, or to go on to the next one',
    'to know something about it that the command does not tell',
    'to find, buy, repair or plan something in connection with it',
    'nothing from the assistant: it is a memory, an opinion, a complaint, a plan, or a question to another person in the room',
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
    """Phrases with an option of the commands, or about the same thing as one command, which are none of these commands"""
    variable: str | None  # with the braces, as in the commands. None for the phrases about the same thing as one command
    description: str | None
    commands: list[str]  # all the commands that have this variable, or all the phrases of one command
    language: str
    wish: str  # one of OPTION_NEGATIVE_WISHES, or of COMMAND_NEGATIVE_WISHES if there is no variable
    phrase: str | None = None
    other_commands: list[str] = field(default_factory=list)  # of the assistant, if there is no variable

    @staticmethod
    def create(templates: Iterable[Template], languages: Iterable[str]) -> 'list[list[OptionNegativeCase]]':
        """The cases for each language and each variable with options that these commands have, and for each command"""
        commands, descriptions = {}, {}
        by_template = [[alternative for first in ParsedTemplate.parse(t) for alternative in first.all_alternatives] for t in templates]
        for parsed in itertools.chain(*by_template):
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
        ] + [
            [
                OptionNegativeCase(
                    None, None, [parsed.representation for parsed in phrases], language, wish,
                    other_commands=[others[0].representation for others in by_template if others is not phrases],
                )
                for wish in COMMAND_NEGATIVE_WISHES
            ]
            for language in languages for phrases in by_template
        ]
