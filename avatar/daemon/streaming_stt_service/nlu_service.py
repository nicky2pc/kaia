import traceback
from dataclasses import dataclass, field
from brainbox import BrainBox
from brainbox.deciders import Chroma, Decima, LlamaLoraServer
from grammatron import Template, LanguageDispatchDub, Utterance
from ..common import message_handler, AvatarService
from ..brainbox_service import BrainBoxService
from ..stt_service import STTTrainingCommand, TemplatesRecognitionRequest, FreeSpeechRecognitionRequest, RecognitionEvent
from ..stt_service.stt.free_speech_recognition import FreeSpeechPostprocessor
from .nlu_hypotheses import Candidate, Hearing, VoiceCommands, share_options
from .nlu_slots import numbers_to_digits, text_to_slots, slots_to_text, slots_to_values, intent_label, INTENT, NO_INTENT
from .nlu_text_event import HeardText, NLUTextEvent

# The Chroma collection that names the command of an option. It has the phrases with ANY_OPTION instead of the options: "Call X" of
# the commands, and "Who is X?", which is not a command
OPTION_COLLECTION = 'nlu-options'

# The slots model is not asked about a command that is less probable than this
POSSIBLE = 0.1


class IntentSource:
    """Who decides the intent in NLUService"""
    CHROMA = 'chroma'  # the classifier that Chroma trains on the phrases of the commands
    LORA = 'lora'  # the slots model (LoRA): its `intent` line; Chroma only tells which of the heard texts is more familiar
    AGREEMENT = 'agreement'  # the command is accepted only if Chroma and the slots model name the same intent
    ALL = (CHROMA, LORA, AGREEMENT)


def _has_variables(template: Template, beside: str | None) -> bool:
    """Whether the template has variables that may be said together with this one. If it is None, whether it has any"""
    dub = template.dub
    dubs = dub.dispatch.values() if isinstance(dub, LanguageDispatchDub) else [dub]
    if any(getattr(d, 'sequences', None) is None for d in dubs):
        return True
    of_sequences = [{variable.name for variable in sequence.get_variables()} for d in dubs for sequence in d.sequences]
    return any(len(names - {beside}) > 0 for names in of_sequences if beside is None or beside in names)


@dataclass
class Meaning:
    """What was heard, and what it means"""
    hearings: list[Hearing]
    candidates: list[Candidate] = field(default_factory=list)
    slots: dict[str, str] = field(default_factory=dict)  # the outputs of the slots model by its inputs
    utterance: Utterance | None = None
    text: str | None = None  # the one of the heard texts that has given the utterance


class NLUService(AvatarService):
    """
    Turns what was heard into a command.

    One sound may be heard as several texts, and the names that the recognizer does not know are misspelled in them: "Call Lumila". So
    all the texts, and the options of the commands that sound like a part of them, are weighed together, see `VoiceCommands.compare`.
    The slots model reads the variables that are still unknown. With `double_check`, it also has a say if no command is probable
    enough, see `_support`.
    """
    TrainingCommand = STTTrainingCommand

    def __init__(self,
                 # A command is accepted if it is more probable than this. IntentSource.AGREEMENT does not use it
                 probability_threshold: float = 0.5,
                 collection_name: str | None = None,
                 # The LoRA adapter of LlamaLoraServer that extracts the variables, see chara/nlu/ner_training. Without it, the commands
                 # with variables are recognized only if their only variable is an option, and it was heard
                 slots_adapter: str | None = None,
                 slots_model: str = 'gemma-3-270m-it',
                 # Who decides the intent, see IntentSource; `lora` and `agreement` need the slots adapter trained with intents
                 intent_source: str = IntentSource.CHROMA,
                 # Whether to ask Decima if the user wants the command. Chroma only compares the text with the known phrases, and
                 # "I called Anna" is close to "Call Anna". IntentSource.AGREEMENT is a double check itself, so Decima is not asked
                 double_check: bool = False,
                 ):
        if intent_source not in IntentSource.ALL:
            raise ValueError(f"Unknown intent source `{intent_source}`, expected one of {IntentSource.ALL}")
        if intent_source != IntentSource.CHROMA and slots_adapter is None:
            raise ValueError(f"The intent source `{intent_source}` needs `slots_adapter`")
        self.probability_threshold = probability_threshold
        self.collection_name = collection_name
        self.slots_adapter = slots_adapter
        self.slots_model = slots_model
        self.intent_source = intent_source
        self.double_check = double_check
        self.contexts: dict[str, VoiceCommands] = {}

    def requires_brainbox(self):
        return True

    @message_handler
    def train(self, message: STTTrainingCommand) -> None:
        for pack in message.packs:
            self.contexts[pack.context] = VoiceCommands(pack.templates)

    @message_handler.with_call(BrainBoxService.Command, BrainBoxService.Confirmation)
    def recognize(self, event: NLUTextEvent) -> RecognitionEvent:
        if event.error is not None:
            return RecognitionEvent(event.file_id, None, event.error)
        try:
            if isinstance(event.request, FreeSpeechRecognitionRequest):
                result = FreeSpeechPostprocessor(event.request.template).postprocess(event.text)
                return RecognitionEvent(event.file_id, result.recognition, result.error)
            if isinstance(event.request, TemplatesRecognitionRequest):
                return RecognitionEvent(event.file_id, self.recognize_templates(event))
            raise TypeError(f"Unknown recognition request {event.request}")
        except Exception:
            return RecognitionEvent(event.file_id, None, traceback.format_exc())

    def recognize_templates(self, event: NLUTextEvent) -> str|Utterance:
        utterance = self.interpret(event).utterance
        # Unrecognized speech is returned as plain text: the assistant answers it with
        # AutomatonNotFoundSkill, and skills waiting for a free-text reply still receive it.
        return utterance if utterance is not None else event.text

    def interpret(self, event: NLUTextEvent) -> Meaning:
        commands = self.contexts[event.request.context]
        hearings = event.hearings if event.hearings is not None else [HeardText(event.text)]
        meaning = Meaning([commands.read(heard) for heard in share_options(hearings) if heard.text.strip() != ''])
        if len(meaning.hearings) == 0:
            return meaning
        if self.intent_source == IntentSource.LORA:
            self._score_by_slots_model(event, commands, meaning)
        else:
            self._score_by_chroma(event, meaning)
        meaning.candidates = commands.compare(meaning.hearings)
        if self.double_check and self.intent_source != IntentSource.AGREEMENT:
            self._confirm(event, commands, meaning)
        for candidate in self._accept(event, meaning):
            meaning.utterance = self._utter(event, commands, candidate, meaning)
            if meaning.utterance is not None:
                meaning.text = candidate.text
                break
        return meaning

    def _score_by_chroma(self, event: NLUTextEvent, meaning: Meaning) -> None:
        readings = [reading for hearing in meaning.hearings for reading in hearing.readings if reading.text is not None]
        plain = [reading for reading in readings if len(reading.commands) == 0]
        with_option = [reading for reading in readings if len(reading.commands) > 0]
        tasks = [Chroma.new_task(id=_job_id(event, 'nlu-intent')).classify([reading.text for reading in plain], self.collection_name)]
        if len(with_option) > 0:
            tasks.append(
                Chroma.new_task(id=_job_id(event, 'nlu-options'))
                .classify([reading.text for reading in with_option], OPTION_COLLECTION, by_nearest=True)
            )
        for group, results in zip((plain, with_option), self._execute_with_familiarity(event, meaning, tasks)):
            for reading, scores in zip(group, results):
                reading.scores = scores

    def _execute_with_familiarity(self, event: NLUTextEvent, meaning: Meaning, tasks: list[BrainBox.Task]) -> list:
        texts = [hearing.text for hearing in meaning.hearings]
        task = Chroma.new_task(id=_job_id(event, 'nlu-familiarity')).familiarity(texts, self.collection_name)
        familiarity, *results = self.execute(event, [task, *tasks])
        for hearing, share in zip(meaning.hearings, familiarity):
            hearing.familiarity = share
        return results

    def _score_by_slots_model(self, event: NLUTextEvent, commands: VoiceCommands, meaning: Meaning) -> None:
        self._execute_with_familiarity(event, meaning, [])
        for hearing in meaning.hearings:
            intent, _ = self._read_slots(event, hearing.text, meaning)
            scores = {name: 1 if intent_label(name) == intent else -1 for name in (*commands.templates, NO_INTENT)}
            for reading in hearing.readings:
                reading.scores = scores

    def _support(self, event: NLUTextEvent, meaning: Meaning) -> None:
        """
        If no command is accepted, the slots model is asked too: the best of the possible commands that it reads in the text gets
        even chances, so the double check decides
        """
        possible = [c for c in meaning.candidates if c.command.intent != NO_INTENT and c.probability > POSSIBLE]
        if self.slots_adapter is None or any(c.probability > self.probability_threshold for c in possible):
            return
        for candidate in possible:
            if self._read_slots(event, candidate.text, meaning)[0] == intent_label(candidate.command.intent):
                candidate.any_option = max(candidate.any_option, 0.5)
                return

    def _confirm(self, event: NLUTextEvent, commands: VoiceCommands, meaning: Meaning) -> None:
        self._support(event, meaning)
        candidates = [
            c for c in meaning.candidates
            if c.command.intent != NO_INTENT and c.confirmed(1) * c.share > self.probability_threshold
        ]
        answers = self.execute(event, [
            Decima.new_task(id=_job_id(event, f'nlu-confirm-{i}')).decide(
                candidate.reading, commands.question(candidate.command), ['no', 'yes'],
            )
            for i, candidate in enumerate(candidates)
        ])
        for candidate, answer in zip(candidates, answers):
            candidate.yes = answer['yes']
            candidate.any_option = candidate.confirmed(candidate.yes)
        meaning.candidates.sort(key=lambda candidate: -candidate.probability)

    def _accept(self, event: NLUTextEvent, meaning: Meaning) -> list[Candidate]:
        if self.intent_source == IntentSource.AGREEMENT:
            # On misrecognized speech the two rarely agree, which rejects better than the threshold
            accepted = [c for c in meaning.candidates[:1] if self._read_slots(event, c.text, meaning)[0] == intent_label(c.command.intent)]
        else:
            accepted = [candidate for candidate in meaning.candidates if candidate.probability > self.probability_threshold]
        return [candidate for candidate in accepted if candidate.command.intent != NO_INTENT]

    def _utter(self, event: NLUTextEvent, commands: VoiceCommands, candidate: Candidate, meaning: Meaning) -> Utterance|None:
        command, template = candidate.command, commands.templates[candidate.command.intent]
        values = {} if command.variable is None else {command.variable: command.value}
        if _has_variables(template, beside=command.variable):
            # Without the slots model, templates with variables are rejected: uttering them without values
            # would silently drop what the user said, e.g. "the date tomorrow" would be answered with today's date.
            if self.slots_adapter is None:
                return None
            _, slots = self._read_slots(event, candidate.text, meaning, command.intent)
            if slots is None:
                return None
            others = slots_to_values(template, {name: text for name, text in slots.items() if name not in values})
            if others is None:
                return None
            values |= others
        try:
            return template.utter(values)
        except Exception:
            # e.g. the model has seen no value, but the template has no sequence without variables
            return None

    def _read_slots(
            self, event: NLUTextEvent, text: str, meaning: Meaning, intent: str|None = None
    ) -> tuple[str|None, dict[str, str]|None]:
        """
        The intent and the variables that the slots model reads in the text. If the `intent` is already chosen, the model gets it and
        adds only the variables. By itself it could answer "not a command", and "stop the seventh alarm" would stop all the alarms
        """
        text = numbers_to_digits(text)
        if intent is not None and f'{INTENT}: {intent_label(intent)}' not in meaning.slots.get(text, '').splitlines():
            text += slots_to_text({}, intent)
        if text not in meaning.slots:
            task = (
                LlamaLoraServer
                .new_task(id=_job_id(event, f'nlu-slots-{len(meaning.slots)}'), parameter=self.slots_model)
                .completion(task_name=self.slots_adapter, prompt=text, max_tokens=32)
            )
            meaning.slots[text], = self.execute(event, [task])
        slots = text_to_slots(meaning.slots[text])
        return (slots.pop(INTENT, None), slots) if slots is not None else (None, None)

    def execute(self, event: NLUTextEvent, tasks: list[BrainBox.Task]) -> list:
        """The results of the tasks, in their order"""
        if len(tasks) == 0:
            return []
        result = self.client.run_synchronously(BrainBoxService.Command(tasks).as_reply_to(event), BrainBoxService.Confirmation)
        if result.result is None:
            raise ValueError(f"Expected result, error\n{result.error}")
        return [result.result] if len(tasks) == 1 else result.result  # BrainBox returns the only result as it is


def _job_id(event: NLUTextEvent, name: str) -> str:
    return event.file_id.split('.')[0] + '.' + name
