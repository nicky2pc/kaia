from dataclasses import dataclass
from datetime import datetime
from typing import Any
from brainbox import BrainBox
from grammatron import Utterance
from avatar.daemon import NLUService, NLUTextEvent, RecognitionEvent, BrainBoxService
from avatar.daemon.streaming_stt_service.nlu_service import Hearing, recording_id
from avatar.daemon.common import IMessage, message_handler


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
    of the avatar messages, Chroma, NER and everything with the second model are the finish of their BrainBox jobs.
    """
    recording_started: datetime | None = None
    recording_finished: datetime | None = None
    stt_finished: datetime | None = None
    chroma_finished: datetime | None = None
    ner_finished: datetime | None = None
    second_model_finished: datetime | None = None
    emitted: datetime | None = None

    def to_str(self) -> str:
        parts = []
        if self.recording_started is not None and self.recording_finished is not None:
            duration = (self.recording_finished - self.recording_started).total_seconds()
            parts.append(f'recorded {_time(self.recording_started)}-{_time(self.recording_finished)} ({duration:.2f}s)')
        parts.append(_delta('stt', self.recording_finished, self.stt_finished))
        parts.append(_delta('chroma', self.stt_finished, self.chroma_finished))
        parts.append(_delta('ner', self.stt_finished, self.ner_finished))
        parts.append(_delta('second model', self.stt_finished, self.second_model_finished))
        parts.append(_delta('emitted', self.recording_finished, self.emitted))
        return 'latency: ' + ' | '.join(part for part in parts if part is not None)


@dataclass
class HearingReport:
    """What the report has of a `Hearing`"""
    text: str
    found: list[dict] | None  # the options in the sound, see INemotron.transcribe
    commands: dict[str, float]  # with their probabilities, the most probable first
    slots: str | None

    @staticmethod
    def create(hearing: Hearing) -> 'HearingReport':
        commands = {}
        for command, probability in sorted(hearing.probabilities.items(), key=lambda item: -item[1]):
            option = f' {command.value}' if command.variable is not None else '' if command.is_listed else ' (not in the list)'
            commands[_label(command.intent) + option] = probability
        return HearingReport(hearing.text, hearing.found, commands, hearing.slots)

    def to_lines(self, count: int) -> list[str]:
        lines = []
        if self.found:
            lines.append('options: ' + ' | '.join(f"{o['confidence']:.2f} {o['word']} (heard {o['heard']!r})" for o in self.found[:count]))
        if self.commands:
            lines.append('commands: ' + ' | '.join(f'{probability:.2f} {name}' for name, probability in list(self.commands.items())[:count]))
        if self.slots is not None:
            lines.append('slots: ' + ' | '.join(line for line in self.slots.strip().splitlines()))
        return lines


@dataclass
class NLUReportEvent(IMessage):
    """Everything NLUService saw while recognizing one text"""
    file_id: str
    text: str | None
    hearings: list[HearingReport]  # of the text, and of what the second model has heard, if it was asked
    recognition: str | Utterance | None
    error: Any = None
    latency: NLULatency | None = None

    def to_str(self, count: int = 3) -> str:
        lines = [f'text: {self.text}']
        if self.error is not None:
            lines.append(f'error: {self.error}')
        for index, hearing in enumerate(self.hearings):
            if index > 0:
                lines.append(f'second model: {hearing.text}')
            lines += hearing.to_lines(count)
        if isinstance(self.recognition, Utterance):
            lines.append(f'recognized: {_label(self.recognition.template.get_name())} {self.recognition.value}')
        else:
            lines.append('recognized: nothing')
        if self.latency is not None:
            lines.append(self.latency.to_str())
        return '\n'.join(lines)


def _label(intent: str) -> str:
    return '.'.join(intent.split('.')[-2:])


class ReportingNLUService(NLUService):
    """
    NLUService that also reports the options in the sound, the probabilities of the commands, the raw output of the slots model
    and the latency. Without `brainbox_api`, the latency has only the recording and the STT.
    """
    def __init__(self, *args, brainbox_api: BrainBox.Api | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.brainbox_api = brainbox_api
        self._hearings: list[HearingReport] = []
        self._jobs: list[str] = []

    def interpret(self, *args, **kwargs):
        hearing = super().interpret(*args, **kwargs)
        self._hearings.append(HearingReport.create(hearing))
        return hearing

    def execute(self, event, task, deadline=None):
        result = super().execute(event, task, deadline)
        self._jobs += [item['id'] for item in result] if isinstance(result, list) else [task.optionals.id]
        return result

    @message_handler.with_call(BrainBoxService.Command, BrainBoxService.Confirmation)
    def recognize(self, event: NLUTextEvent) -> tuple[RecognitionEvent | NLUReportEvent, ...]:
        self._hearings, self._jobs = [], []
        recording = recording_id(event.file_id)
        started, ended = self.recordings_started.get(recording), self.recordings_ended.get(recording)
        recognition = super().recognize(event).ensure_envelop()
        latency = self._latency(started, ended, event, recognition)
        return recognition, NLUReportEvent(event.file_id, event.text, self._hearings, recognition.recognition, recognition.error, latency)

    def _latency(self, started: datetime | None, ended: datetime | None, event: NLUTextEvent, recognition: RecognitionEvent) -> NLULatency:
        finished = {}
        if self.brainbox_api is not None and len(self._jobs) > 0:
            for id, summary in zip(self._jobs, self.brainbox_api.jobs.get_job_summaries(self._jobs)):
                stage = 'second model' if id.endswith('-again') else 'ner' if id.endswith('.nlu-slots') else 'chroma'
                finished[stage] = max(_local(summary.finished_timestamp), finished.get(stage, datetime.min))
        return NLULatency(
            recording_started=_local(started),
            recording_finished=_local(ended),
            stt_finished=_local(event.envelop.timestamp),
            chroma_finished=finished.get('chroma'),
            ner_finished=finished.get('ner'),
            second_model_finished=finished.get('second model'),
            emitted=_local(recognition.envelop.timestamp),
        )
