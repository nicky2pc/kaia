import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from grammatron import OptionsDub, Template, Utterance
from avatar.daemon import InitializationEvent
from avatar.daemon.common import AvatarService, IMessage, message_handler
from avatar.daemon.streaming_stt_service.nlu_slots import intent_label, slots_to_values, template_variables, NO_INTENT
from .reporting_nlu_service import NLUReportEvent

RECORDINGS = 'recordings.json'


@dataclass
class FeedbackCommandsEvent(IMessage):
    """The commands to choose the right answer from: `{intent: {variable: options}}`, with no options for the numbers and durations"""
    commands: dict[str, dict[str, list[str]]]


@dataclass
class FeedbackEvent(IMessage):
    """The page sends it. For a wrong answer, `intent` and `values` are the right one, if the user has given it"""
    file_id: str
    is_right: bool
    intent: str | None = None
    values: dict[str, str] = field(default_factory=dict)


@dataclass
class FeedbackSavedEvent(IMessage):
    """The answer that is right now, `intent` is None if it is not known. With `error`, nothing is saved"""
    file_id: str
    intent: str | None = None
    values: dict[str, str] = field(default_factory=dict)
    error: str | None = None


class FeedbackService(AvatarService):
    """
    Copies the recordings that the user has rated from `cache_folder` to `folder`, with the right answers in recordings.json,
    see evaluate_on_recordings. The last feedback for a recording replaces the previous one.
    """
    def __init__(self, templates: list[Template], cache_folder: Path, folder: Path):
        self.templates = {intent_label(template.get_name()): template for template in templates}
        self.cache_folder = cache_folder
        self.folder = folder
        self.reports: dict[str, NLUReportEvent] = {}

    def requires_brainbox(self):
        return False

    @message_handler
    def on_initialization(self, message: InitializationEvent) -> FeedbackCommandsEvent:
        return FeedbackCommandsEvent({
            intent: {name: _options(variable.dub) for name, variable in template_variables(template).items()}
            for intent, template in self.templates.items()
        })

    @message_handler
    def on_report(self, message: NLUReportEvent) -> None:
        self.reports[message.file_id] = message

    @message_handler
    def on_feedback(self, message: FeedbackEvent) -> FeedbackSavedEvent:
        report = self.reports[message.file_id]
        recognized = answer(report.recognition)
        try:
            expected = recognized if message.is_right else self._correction(message)
            if not message.is_right and expected == recognized:
                raise ValueError('This is what was recognized')
        except ValueError as error:
            return FeedbackSavedEvent(message.file_id, error=str(error))
        self._save(dict(file=message.file_id, **expected, recognized=dict(text=report.text, **recognized)))
        return FeedbackSavedEvent(message.file_id, **expected)

    def _correction(self, message: FeedbackEvent) -> dict:
        if message.intent is None or message.intent == NO_INTENT:
            return dict(intent=message.intent, values={})
        template = self.templates[message.intent]
        values = slots_to_values(template, message.values)
        if values is None:
            raise ValueError('These values do not fit the command. A number is 5, a duration is 1h 30m')
        return answer(template.utter(values))  # ValueError if the command has no phrase with these variables

    def _save(self, row: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder/RECORDINGS
        rows = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else []
        shutil.copy(self.cache_folder/row['file'], self.folder/row['file'])
        rows = [other for other in rows if other['file'] != row['file']] + [row]
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')


def answer(recognition: str | Utterance | None) -> dict:
    """The command and its values, as recordings.json has them"""
    if not isinstance(recognition, Utterance):
        return dict(intent=NO_INTENT, values={})
    values = {name: str(value) for name, value in recognition.value.items()}
    return dict(intent=intent_label(recognition.template.get_name()), values=values)


def _options(dub) -> list[str]:
    if not isinstance(dub, OptionsDub):
        return []
    return [dub.to_str(value) for value in dub.get_values()]
