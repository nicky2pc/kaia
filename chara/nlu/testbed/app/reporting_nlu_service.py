from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from brainbox import BrainBox
from grammatron import Utterance
from avatar.daemon import NLUService, NLUTextEvent, RecognitionEvent, BrainBoxService, STTIntegrationService
from avatar.daemon.common import IMessage, message_handler, SoundStreamingStartEvent, SoundStreamingEndEvent
from avatar.daemon.streaming_stt_service.nlu_hypotheses import VoiceCommand
from avatar.daemon.streaming_stt_service.nlu_service import Meaning
from avatar.daemon.streaming_stt_service.nlu_slots import intent_label
from avatar.daemon.streaming_stt_service.nlu_text_event import HeardText


def _local(timestamp: datetime | None) -> datetime | None:
    # The browser stamps its messages in UTC, the daemon and BrainBox in naive local time
    if timestamp is None or timestamp.tzinfo is None:
        return timestamp
    return timestamp.astimezone().replace(tzinfo=None)


def _time(timestamp: datetime) -> str:
    return timestamp.strftime('%H:%M:%S.%f')[:-3]


def _delta(name: str, start: datetime | None, end: datetime | None) -> str | None:
    if start is None or end is None:
        return None
    return f'{name} +{(end - start).total_seconds():.2f}s'


@dataclass
class NLULatency:
    """
    When each stage of the recognition of one text finished. The recording and the STT are the timestamps
    of the avatar messages, Chroma, Decima and NER are the finish of their BrainBox jobs.
    """
    recording_started: datetime | None = None
    recording_finished: datetime | None = None
    stt_finished: datetime | None = None
    chroma_finished: datetime | None = None
    decima_finished: datetime | None = None
    ner_finished: datetime | None = None
    emitted: datetime | None = None

    @property
    def seconds(self) -> float | None:
        """From the end of the recording, or from the typed text, to the decision"""
        start = self.recording_finished or self.stt_finished
        return None if start is None or self.emitted is None else (self.emitted - start).total_seconds()

    def to_str(self) -> str:
        parts = []
        if self.recording_started is not None and self.recording_finished is not None:
            duration = (self.recording_finished - self.recording_started).total_seconds()
            parts.append(f'recorded {_time(self.recording_started)}-{_time(self.recording_finished)} ({duration:.2f}s)')
        parts.append(_delta('stt', self.recording_finished, self.stt_finished))
        parts.append(_delta('chroma', self.stt_finished, self.chroma_finished))
        parts.append(_delta('decima', self.stt_finished, self.decima_finished))
        parts.append(_delta('ner', self.stt_finished, self.ner_finished))
        parts.append(_delta('emitted', self.recording_finished, self.emitted))
        return 'latency: ' + ' | '.join(part for part in parts if part is not None)


@dataclass
class NLUReportEvent(IMessage):
    """Everything NLUService saw while recognizing one text"""
    file_id: str
    text: str | None  # the most probable of the heard ones, or the one that has given the command
    hearings: list[HeardText] | None  # everything that may have been heard
    commands: list[tuple[str, float]]  # with their probabilities, the most probable first
    slots: dict[str, str]  # the raw outputs of the slots model by the texts it was asked about
    recognition: str | Utterance | None
    error: Any = None
    latency: NLULatency | None = None
    double_check: list[tuple[str, float]] = field(default_factory=list)  # the commands, and how sure Decima is that they are wanted

    def to_str(self, count: int = 3) -> str:
        lines = [f'text: {self.text}']
        if self.error is not None:
            lines.append(f'error: {self.error}')
        for hearing in self.hearings or []:
            lines.append(f"heard: {hearing.probability:.2f} {hearing.text!r} ({', '.join(hearing.languages)})")
            for option in (hearing.found or [])[:count]:
                said, heard = option.word, option.heard
                if option.phrase is not None:
                    said, heard = option.phrase.replace('*', option.word or ''), hearing.text
                lines.append(f'  {option.confidence:.2f} {said!r} instead of {heard!r}')
        if len(self.commands) > 0:
            lines.append('commands: ' + ' | '.join(f'{probability:.2f} {name}' for name, probability in self.commands[:count]))
        if len(self.double_check) > 0:
            lines.append('double check: ' + ' | '.join(f'{yes:.2f} {name}' for name, yes in self.double_check))
        for text, slots in self.slots.items():
            lines.append(f'slots of {text!r}: ' + ' | '.join(line for line in slots.strip().splitlines()))
        if isinstance(self.recognition, Utterance):
            lines.append(f'recognized: {intent_label(self.recognition.template.get_name())} {self.recognition.value}')
        else:
            lines.append('recognized: nothing')
        if self.latency is not None:
            lines.append(self.latency.to_str())
        return '\n'.join(lines)


def _name(command: VoiceCommand) -> str:
    """`Intents.call person=Lyudmila`"""
    if command.variable is not None:
        return f'{intent_label(command.intent)} {command.variable}={command.value}'
    return intent_label(command.intent) + ('' if command.is_listed else ' (no option of the list)')


def _recording(file_id: str) -> str:
    return file_id.split('.')[0]


class ReportingNLUService(NLUService):
    """
    NLUService that also reports everything that was heard, the probabilities of the commands, the raw output of the slots model
    and the latency. Without `brainbox_api`, the latency has no Chroma, Decima and NER.
    """
    def __init__(self, *args, brainbox_api: BrainBox.Api | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.brainbox_api = brainbox_api
        self._meaning = Meaning([])
        self._jobs: list[str] = []
        self.recording_started: dict[str, datetime] = {}
        self.recording_finished: dict[str, datetime] = {}

    @message_handler
    def on_streaming_start(self, event: SoundStreamingStartEvent) -> None:
        self.recording_started[_recording(event.file_id)] = _local(event.envelop.timestamp)

    @message_handler
    def on_streaming_end(self, event: SoundStreamingEndEvent) -> None:
        recording = _recording(event.file_id)
        if not event.success:
            self.recording_started.pop(recording, None)
            return
        self.recording_finished[recording] = _local(event.envelop.timestamp)

    def interpret(self, event):
        self._meaning = super().interpret(event)
        return self._meaning

    def execute(self, event, tasks):
        results = super().execute(event, tasks)
        self._jobs += [task.optionals.id for task in tasks]
        return results

    @message_handler.with_call(BrainBoxService.Command, BrainBoxService.Confirmation)
    def recognize(self, event: NLUTextEvent) -> tuple[RecognitionEvent | NLUReportEvent, ...]:
        self._meaning, self._jobs = Meaning([]), []
        recognition = super().recognize(event).ensure_envelop()
        file_id, recording = event.file_id, _recording(event.file_id)
        if recording in self.recording_started:
            # The page plays and saves this copy: the recording itself has no length in its header
            file_id = STTIntegrationService.get_fixed_file_id(recording)
        report = NLUReportEvent(
            file_id,
            self._meaning.text or event.text,
            event.hearings,
            [(_name(candidate.command), candidate.probability) for candidate in self._meaning.candidates],
            self._meaning.slots,
            recognition.recognition,
            recognition.error,
            self._latency(event, recognition),
            [(_name(candidate.command), candidate.yes) for candidate in self._meaning.candidates if candidate.yes is not None],
        )
        return recognition, report

    def _latency(self, event: NLUTextEvent, recognition: RecognitionEvent) -> NLULatency:
        recording = _recording(event.file_id)
        finished = {}
        if self.brainbox_api is not None and len(self._jobs) > 0:
            for id, summary in zip(self._jobs, self.brainbox_api.jobs.get_job_summaries(self._jobs)):
                stage = 'ner' if '.nlu-slots' in id else 'decima' if '.nlu-confirm' in id else 'chroma'
                finished[stage] = max(_local(summary.finished_timestamp), finished.get(stage, datetime.min))
        return NLULatency(
            recording_started=self.recording_started.pop(recording, None),
            recording_finished=self.recording_finished.pop(recording, None),
            stt_finished=_local(event.envelop.timestamp),
            chroma_finished=finished.get('chroma'),
            decima_finished=finished.get('decima'),
            ner_finished=finished.get('ner'),
            emitted=_local(recognition.envelop.timestamp),
        )
