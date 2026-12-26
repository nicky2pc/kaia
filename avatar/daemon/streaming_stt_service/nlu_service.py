import traceback
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable
from brainbox import BrainBox
from brainbox.deciders import Chroma, Collector, LlamaLoraServer, Nemotron
from grammatron import Template, LanguageDispatchDub, Utterance
from loguru import logger
from ..common import message_handler, AvatarService, SoundStreamingStartEvent, SoundStreamingEndEvent
from ..brainbox_service import BrainBoxService
from ..stt_service import STTTrainingCommand, TemplatesRecognitionRequest, FreeSpeechRecognitionRequest, RecognitionEvent
from ..stt_service.stt.free_speech_recognition import FreeSpeechPostprocessor
from .nlu_hypotheses import Command, Commands
from .nlu_slots import template_variables, text_to_slots, slots_to_values, intent_label, INTENT, NO_INTENT
from .nlu_text_event import NLUTextEvent

# The Chroma collection that names the command of an option found in the sound. It has the phrases with the names of the variables
# instead of the options: "Call person" of the commands, and "Who is person?", which is not a command
OPTION_COLLECTION = 'nlu-options'


class IntentSource:
    """Who decides the intent in NLUService"""
    CHROMA = 'chroma'  # the classifier that Chroma trains on the phrases of the commands
    LORA = 'lora'  # the slots model (LoRA): its `intent` line; Chroma is not used
    AGREEMENT = 'agreement'  # the command is accepted only if Chroma and the slots model name the same intent
    ALL = (CHROMA, LORA, AGREEMENT)


@dataclass
class Hearing:
    """What a model of Nemotron has heard, and what it means"""
    text: str
    found: list[dict] | None  # the options in the sound, see INemotron.transcribe; None if they were not looked for
    slots: str | None = None  # the output of the slots model
    probabilities: dict[Command, float] = field(default_factory=dict)
    utterance: Utterance | None = None


def _has_variables(template: Template, besides: Iterable[str] = ()) -> bool:
    dub = template.dub
    dubs = dub.dispatch.values() if isinstance(dub, LanguageDispatchDub) else [dub]
    if any(getattr(d, 'sequences', None) is None for d in dubs):
        return True
    return len(template_variables(template).keys() - set(besides)) > 0


class NLUService(AvatarService):
    """
    Turns what Nemotron has heard into a command.

    Nemotron misspells the names it does not know, "Call Lumila" for "Call Lyudmila", so it also looks for the options of the commands
    in the sound. The meaning of the text as it is and its meanings with the found options are compared in one table, see `Commands`.
    If there is no command, the second model of Nemotron hears the whole recording, and the same is done with what it has heard.
    """
    TrainingCommand = STTTrainingCommand
    # A longer recording is not a command, and the second model would hear it for several seconds
    LONGEST_COMMAND = timedelta(seconds=12)

    def __init__(self,
                 # A command is accepted if it is more probable than this. IntentSource.AGREEMENT does not use it
                 least_probability: float = 0.5,
                 collection_name: str | None = None,
                 # The LoRA adapter of LlamaLoraServer that extracts the variables, see chara/nlu/ner_training. Without it, the commands
                 # with variables are recognized only if their only variable is an option, and it was found in the sound
                 slots_adapter: str | None = None,
                 slots_model: str = 'gemma-3-270m-it',
                 # Who decides the intent, see IntentSource; `lora` and `agreement` need the slots adapter trained with intents
                 intent_source: str = IntentSource.CHROMA,
                 # It makes fewer mistakes than the model of StreamingSTTService, but takes about a second, and meanwhile Nemotron
                 # does not hear the next recording. None turns it off
                 second_model: str | None = 'offline',
                 # In seconds after the end of the recording. STTIntegrationService waits for 5 seconds, and then even the text is lost.
                 # Nemotron cannot be stopped, so the next recording waits until it is done
                 second_model_time_limit: float = 4.5,
                 ):
        if intent_source not in IntentSource.ALL:
            raise ValueError(f"Unknown intent source `{intent_source}`, expected one of {IntentSource.ALL}")
        if intent_source != IntentSource.CHROMA and slots_adapter is None:
            raise ValueError(f"The intent source `{intent_source}` needs `slots_adapter`")
        self.least_probability = least_probability
        self.collection_name = collection_name
        self.slots_adapter = slots_adapter
        self.slots_model = slots_model
        self.intent_source = intent_source
        self.second_model = second_model
        self.second_model_time_limit = timedelta(seconds=second_model_time_limit)
        self.contexts: dict[str, Commands] = {}
        self.recordings_started: dict[str, datetime] = {}
        self.recordings_ended: dict[str, datetime] = {}
        self.last_recording: str | None = None

    def requires_brainbox(self):
        return True

    @message_handler
    def train(self, message: STTTrainingCommand) -> BrainBoxService.Command | None:
        for pack in message.packs:
            self.contexts[pack.context] = Commands(pack.templates)
        if self.second_model is None:
            return None
        # Otherwise the first recording that needs the model would wait for the loading
        return BrainBoxService.Command(Nemotron.new_task().load_model(self.second_model))

    @message_handler
    def on_recording_started(self, event: SoundStreamingStartEvent) -> None:
        self.last_recording = recording_id(event.file_id)
        self.recordings_started[self.last_recording] = event.envelop.timestamp

    @message_handler
    def on_recording_ended(self, event: SoundStreamingEndEvent) -> None:
        if event.success:
            self.recordings_ended[recording_id(event.file_id)] = event.envelop.timestamp
        else:  # nobody will recognize it
            self.recordings_started.pop(recording_id(event.file_id), None)

    @message_handler.with_call(BrainBoxService.Command, BrainBoxService.Confirmation)
    def recognize(self, event: NLUTextEvent) -> RecognitionEvent:
        ended = self.recordings_ended.pop(recording_id(event.file_id), event.envelop.timestamp)
        started = self.recordings_started.pop(recording_id(event.file_id), ended)
        if event.error is not None:
            return RecognitionEvent(event.file_id, None, event.error)
        try:
            if isinstance(event.request, FreeSpeechRecognitionRequest):
                result = FreeSpeechPostprocessor(event.request.template).postprocess(event.text)
                return RecognitionEvent(event.file_id, result.recognition, result.error)
            if isinstance(event.request, TemplatesRecognitionRequest):
                return RecognitionEvent(event.file_id, self.recognize_templates(event, started, ended))
            raise TypeError(f"Unknown recognition request {event.request}")
        except Exception:
            return RecognitionEvent(event.file_id, None, traceback.format_exc())

    def recognize_templates(self, event: NLUTextEvent, started: datetime, ended: datetime) -> str | Utterance:
        utterance = self.interpret(event, event.text, event.found).utterance
        if utterance is None and self.can_hear_again(event, ended - started):
            try:
                utterance = self.hear_again(event, ended + self.second_model_time_limit).utterance
            except Exception as error:
                logger.warning(f'The second model has not heard {event.file_id}: {error}')
        # Unrecognized speech is returned as plain text: the assistant answers it with
        # AutomatonNotFoundSkill, and skills waiting for a free-text reply still receive it.
        return utterance if utterance is not None else event.text

    def can_hear_again(self, event: NLUTextEvent, duration: timedelta) -> bool:
        if event.text.strip() == '' and self.last_recording != recording_id(event.file_id):
            # Most likely it was a noise. The second model would wait for the end of the next recording, and delay its recognition
            return False
        # If the options were not looked for in the sound, there is no recording, or it was not heard by Nemotron
        return self.second_model is not None and event.found is not None and duration <= self.LONGEST_COMMAND

    def hear_again(self, event: NLUTextEvent, deadline: datetime) -> Hearing:
        options = list(self.contexts[event.request.context].by_option)
        task = (
            Nemotron
            .new_task(id=_job_id(event, 'nemotron-again'))
            .transcribe(event.file_id, model=self.second_model, expected_words=options)
        )
        heard = self.execute(event, task, deadline)
        return self.interpret(event, heard['text'], heard['found'], deadline, '-again')

    def interpret(self, event: NLUTextEvent, text: str, found: list[dict] | None, deadline: datetime | None = None, job_suffix: str = '') -> Hearing:
        if text.strip() == '':  # Chroma would find some command in it too
            return Hearing(text, found)
        commands = self.contexts[event.request.context]
        answers = self._ask(event, text, commands.patterns(found or []), deadline, job_suffix)
        return self.read_answers(commands, text, found, answers)

    def _ask(self, event: NLUTextEvent, text: str, patterns: list[str], deadline: datetime | None, job_suffix: str) -> dict[str, Any]:
        """The answers of Chroma, `intent` for the text and `options` for the patterns, and `slots` of the slots model. A failed one is None"""
        builder = Collector.TaskBuilder()
        if self.intent_source != IntentSource.LORA:
            task = Chroma.new_task(id=_job_id(event, 'nlu-intent' + job_suffix)).classify([text], self.collection_name)
            builder.append(task, dict(kind='intent'))
            if len(patterns) > 0:
                task = Chroma.new_task(id=_job_id(event, 'nlu-options' + job_suffix)).classify(patterns, OPTION_COLLECTION, by_nearest=True)
                builder.append(task, dict(kind='options'))
        if self.slots_adapter is not None:
            task = (
                LlamaLoraServer
                .new_task(id=_job_id(event, 'nlu-slots' + job_suffix), parameter=self.slots_model)
                .completion(task_name=self.slots_adapter, prompt=text, max_tokens=32)
            )
            builder.append(task, dict(kind='slots'))
        answers = {}
        for item in self.execute(event, builder.to_collector_pack('to_array'), deadline):
            if item['error'] is not None:
                logger.warning(f"The job {item['id']} has failed: {item['error']}")
            answers[item['tags']['kind']] = item['result']
        return answers

    def read_answers(self, commands: Commands, text: str, found: list[dict] | None, answers: dict[str, Any]) -> Hearing:
        hearing, patterns = Hearing(text, found, answers.get('slots')), commands.patterns(found or [])
        slots = text_to_slots(hearing.slots) if hearing.slots is not None else None
        model_intent = slots.pop(INTENT, None) if slots is not None else None
        if self.intent_source == IntentSource.LORA:
            by_model = {intent: 1 if intent_label(intent) == model_intent else -1 for intent in (*commands.templates, NO_INTENT)}
            of_text, of_patterns = by_model, [by_model] * len(patterns)
        elif answers.get('intent') is None:
            return hearing
        else:
            (of_text,), of_patterns = answers['intent'], answers.get('options') or []
        if len(of_patterns) < len(patterns):  # Chroma does not have the phrases with the options, so only the text is known
            found, patterns = None, []
        hearing.probabilities = commands.probabilities(of_text, found, dict(zip(patterns, of_patterns)), slots)

        command = max(hearing.probabilities, key=hearing.probabilities.get)
        if command.intent == NO_INTENT or not command.is_listed:
            return hearing
        if self.intent_source == IntentSource.AGREEMENT:
            # On misrecognized speech the two rarely agree, which rejects better than the threshold
            is_accepted = intent_label(command.intent) == model_intent
        else:
            is_accepted = hearing.probabilities[command] > self.least_probability
        if is_accepted:
            hearing.utterance = self._utter(commands.templates[command.intent], command, slots)
        return hearing

    def execute(self, event: NLUTextEvent, task: BrainBox.Task, deadline: datetime | None = None) -> Any:
        seconds_left = None if deadline is None else (deadline - datetime.now()).total_seconds()
        if seconds_left is not None and seconds_left <= 0:
            raise TimeoutError('no time is left')
        command = BrainBoxService.Command(task).as_reply_to(event)
        result = self.client.run_synchronously(command, BrainBoxService.Confirmation, seconds_left)
        if result.result is None:
            raise ValueError(f"Expected result, error\n{result.error}")
        return result.result

    @staticmethod
    def _utter(template: Template, command: Command, slots: dict[str, str] | None) -> Utterance | None:
        values = {} if command.variable is None else {command.variable: command.value}
        if _has_variables(template, besides=values):
            # Without the slots model, templates with variables are rejected: uttering them without values
            # would silently drop what the user said, e.g. "the date tomorrow" would be answered with today's date.
            if slots is None:
                return None
            other_values = slots_to_values(template, {name: text for name, text in slots.items() if name not in values})
            if other_values is None:
                return None
            values |= other_values
        try:
            return template.utter(values)
        except Exception:
            # e.g. the model has seen no value, but the template has no sequence without variables
            return None


def recording_id(file_id: str) -> str:
    # WhisperKenLMSTTService gives the text with the fixed copy of the recording, see STTIntegrationService
    return file_id.split('.')[0]


def _job_id(event: NLUTextEvent, name: str) -> str:
    """The report of the testbed finds the jobs by the ends of their ids"""
    return f'{recording_id(event.file_id)}.{name}'
