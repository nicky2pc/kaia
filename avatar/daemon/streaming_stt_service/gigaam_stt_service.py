import traceback
from brainbox.deciders import GigaAM
from ..common import message_handler, AvatarService, State, SoundStreamingStartEvent
from ..brainbox_service import BrainBoxService
from ..stt_service import IRecognitionRequest, STTTrainingCommand, TemplatesRecognitionRequest, FreeSpeechRecognitionRequest
from .nlu_hypotheses import VoiceCommands
from .nlu_text_event import HeardOption, HeardText, NLUTextEvent


class GigaAMSTTService(AvatarService):
    """
    Recognizes a recording while it goes on: GigaAM listens to it in the pauses, and the result is there when the recording ends.
    It gives the texts in all the languages, and the options and phrases of the commands that sound like them: NLUService
    compares them all.
    """
    def __init__(self,
                 state: State,
                 default_request: IRecognitionRequest|None = None,
                 languages: tuple[str, ...] = ('en', 'de', 'ru'),
                 model: str = 'multilingual',
                 ):
        self.state = state
        self.default_request = default_request if default_request is not None else TemplatesRecognitionRequest()
        self.languages = languages
        self.model = model
        self.requested: IRecognitionRequest|None = None
        self.contexts: dict[str, VoiceCommands] = {}

    def requires_brainbox(self):
        return True

    @message_handler
    def train(self, message: STTTrainingCommand) -> None:
        for pack in message.packs:
            self.contexts[pack.context] = VoiceCommands(pack.templates)

    @message_handler
    def request(self, message: IRecognitionRequest) -> None:
        self.requested = message

    @message_handler.with_call(BrainBoxService.Command, BrainBoxService.Confirmation)
    def transcribe(self, event: SoundStreamingStartEvent) -> NLUTextEvent:
        request = self.default_request
        if self.requested is not None:
            request = self.requested
            self.requested = None
        languages, expected = list(self.languages), {}
        if isinstance(request, FreeSpeechRecognitionRequest):
            language = request.language or self.state.language
            if language is not None:
                languages = [language]
        if isinstance(request, TemplatesRecognitionRequest) and request.context in self.contexts:
            commands = self.contexts[request.context]
            expected = dict(
                expected_words=list(commands.by_option),
                expected_phrases={phrase: list(options) for phrase, options in commands.phrases.items()},
            )
        task_id = event.file_id.split('.')[0] + '.gigaam'
        task = GigaAM.new_task(id=task_id).transcribe_stream(event.file_id, languages, model=self.model, **expected)
        try:
            result = self.client.run_synchronously(BrainBoxService.Command(task).as_reply_to(event), BrainBoxService.Confirmation)
            if result.result is None:
                raise ValueError(f"Expected result, error\n{result.error}")
        except Exception:
            # A cancelled recording is deleted while it is read, and the job fails: the request is still pending
            if self.requested is None and request is not self.default_request:
                self.requested = request
            return NLUTextEvent(event.file_id, None, request, traceback.format_exc())
        hearings = [HeardText(**heard) for heard in result.result]
        for hearing in hearings:
            hearing.found = [HeardOption(**option) for option in hearing.found] if hearing.found is not None else None
        return NLUTextEvent(event.file_id, hearings[0].text if len(hearings) > 0 else '', request, hearings=hearings)
