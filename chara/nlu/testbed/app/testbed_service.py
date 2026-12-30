import uuid
from dataclasses import dataclass, field
from pathlib import Path
from grammatron import Template, Utterance, DubParameters
from loguru import logger
from avatar.daemon import (
    ChatCommand, ChatService, InitializationEvent, TextEvent, NLUTextEvent, STTTrainingCommand, IntentsPack,
    TemplatesRecognitionRequest, MAIN_CONTEXT, StreamingSTTService,
)
from avatar.daemon.common import AvatarService, IMessage, message_handler
from avatar.daemon.streaming_stt_service.nlu_slots import intent_label, values_to_slots
from .reporting_nlu_service import NLUReportEvent

TYPED_PREFIX = 'typed-'


class TestbedService(AvatarService):
    """
    Replaces the Kaia driver in the testbed: gives the templates to NLUService and sends the typed texts
    to NLUService without the speech recognition.
    """
    def __init__(self, templates: list[Template]):
        self.templates = templates

    def requires_brainbox(self):
        return False

    @message_handler
    def on_initialization(self, message: InitializationEvent) -> STTTrainingCommand:
        return STTTrainingCommand([IntentsPack(MAIN_CONTEXT, tuple(self.templates))])

    @message_handler
    def on_typed_text(self, message: TextEvent) -> NLUTextEvent | None:
        # The recognized speech also comes as TextEvent, but with the file of the recording
        if message.file_id is not None or not _is_typed(message):
            return None
        return NLUTextEvent(f'{TYPED_PREFIX}{uuid.uuid4()}', message.text, TemplatesRecognitionRequest())


@dataclass
class RecognitionCard(IMessage):
    """What the page shows for a recording or a typed text: first the decision, then what it was made of"""
    file_id: str
    is_recording: bool
    command: str | None  # in words: "Call Naruto"; None if there is no command
    intent: str | None
    values: dict[str, str] = field(default_factory=dict)
    heard: str | None = None
    seconds: float | None = None
    has_error: bool = False
    details: str = ''


class TestbedChatService(ChatService):
    """
    Shows the typed texts in the chat, and a card with the report of NLU for each recognition. The report also goes to the log.
    With `cache_folder`, the report of a recording has what Nemotron heard in each language.
    """
    def __init__(self, cache_folder: Path | None = None):
        super().__init__(None)
        self.cache_folder = cache_folder

    @message_handler
    def on_report(self, message: NLUReportEvent) -> RecognitionCard:
        logger.info(f'NLU report for {message.file_id}\n{message.to_str()}')
        is_recording = not message.file_id.startswith(TYPED_PREFIX)
        languages, details = self._languages(message), message.to_str()
        if languages is not None:
            details = languages + '\n' + details
        if is_recording:
            details += f'\nrecording: {message.file_id}'  # in the cache of BrainBox
        card = RecognitionCard(
            message.file_id, is_recording, None, None,
            heard=message.text,
            seconds=message.latency.seconds if message.latency is not None else None,
            has_error=message.error is not None,
            details=details,
        )
        if isinstance(message.recognition, Utterance):
            template, values = message.recognition.template, message.recognition.value
            card.command = message.recognition.to_str(DubParameters(False, template.get_default_parameters().language))
            card.intent, card.values = intent_label(template.get_name()), values_to_slots(template, values)
        return card

    @message_handler
    def on_event(self, message: TextEvent) -> ChatCommand | None:
        # The card shows the text of a recording
        return super().on_event(message) if message.file_id is None and _is_typed(message) else None

    def _languages(self, report: NLUReportEvent) -> str | None:
        # The result of Nemotron is in the cache under the name of the recording
        if self.cache_folder is None:
            return None
        files = list(Path(self.cache_folder).glob(f'{_recording(report.file_id)}.*transcribe_stream_languages*.jsonl'))
        if len(files) == 0:
            return None
        streams = StreamingSTTService.read_finals_by_stream(max(files, key=lambda f: f.stat().st_mtime).read_bytes())
        return _languages_line(streams, report.text)


def _is_typed(message: TextEvent) -> bool:
    # The Send button of the page sends an empty field too
    return isinstance(message.text, str) and message.text.strip() != ''


def _recording(file_id: str) -> str:
    # Streaming STT reports the recording itself, while STTIntegrationService sends its text with the fixed copy
    return file_id.split('.')[0]


def _languages_line(streams: dict[str, tuple[str, float]], chosen: str | None) -> str:
    heard = sorted(((language, text, confidence) for language, (text, confidence) in streams.items() if text != ''), key=lambda s: -s[2])
    parts, marked = [], False
    for language, text, confidence in heard:
        is_chosen = not marked and text == chosen
        marked = marked or is_chosen
        parts.append(f'{language} {confidence:.3f} {text!r}' + (' (chosen)' if is_chosen else ''))
    parts.extend(f'{language} nothing' for language, (text, _) in streams.items() if text == '')
    return 'languages: ' + ' | '.join(parts)
