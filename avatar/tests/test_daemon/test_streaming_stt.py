import json
import re
from datetime import timedelta
from enum import Enum
from unittest import TestCase
from brainbox import BrainBox, ISelfManagingDecider
from brainbox.deciders import Collector
from foundation_kaia.misc import Loc
from grammatron import Template, VariableDub, TimedeltaDub, OrdinalDub, OptionsDub, Utterance
from avatar.daemon import (
    BrainBoxService, StreamingSTTService, WhisperKenLMSTTService, GigaAMSTTService, NLUService, NLUTextEvent, IntentsPack, State,
    SoundStreamingStartEvent, SoundEvent, RecognitionEvent, TemplatesRecognitionRequest, FreeSpeechRecognitionRequest,
    MAIN_CONTEXT, STTTrainingCommand,
)
from avatar.daemon.streaming_stt_service import IntentSource
from avatar.daemon.streaming_stt_service.nlu_slots import NO_INTENT
from avatar.daemon.streaming_stt_service.nlu_text_event import HeardText
from avatar.messaging import AvatarDaemon, AvatarClient


class Day(Enum):
    Today = 0
    Tomorrow = 1


SET_TIMER = Template(f"Set the timer for {VariableDub('duration', TimedeltaDub())}")
CANCEL_TIMER = Template('Cancel the timer', f"Cancel the {VariableDub('index', OrdinalDub(1, 10))} timer")
DATE = Template('What is the date?', f"What date is {VariableDub('delta', OptionsDub(Day))}?")
CHARACTER = Template(f"I want to talk with {VariableDub('character', OptionsDub(['Ocean', 'Forest']))}")
TIME = Template('What time is it?')
YES = Template('Yes')

# Files of the tests are named after their text
TEXTS = {'time.wav': 'What time is it', 'yes.wav': 'Yes', 'free.wav': 'Hello there', 'long.wav': 'Tell me a long story'}
# The text and the confidence of each stream forced to a language, as Nemotron gives them on the testbed recordings
STREAMS = {
    'time.wav': {'en': ('What time is it', 0.99), 'ru': ('Уот тайм', 0.90)},
    'privet.wav': {'en': ('priviet', 0.958), 'ru': ('Привет', 0.997)},
    'light.wav': {'en': ('', None), 'ru': ('Включи свет', 0.95)},
    'night.wav': {'en': ('', None), 'ru': ('', None)},
    # A decider without the confidence
    'da.wav': {'en': ('yeah', None), 'ru': ('Да', None)},
}


class NemotronMock(ISelfManagingDecider):
    def __init__(self, folder):
        self.folder = folder
        self.languages = []

    def get_name(self):
        return 'Nemotron'

    def transcribe_stream(self, audio, language: str = 'auto', sample_rate: int = 16000, model: str | None = None):
        self.languages.append(language)
        if audio not in TEXTS:
            raise ValueError("Upstream job aborted")
        text = TEXTS[audio]
        lines = [dict(text=text[:3], is_final=False), dict(text=text, is_final=True)]
        name = audio + '.jsonl'
        (self.folder / name).write_text(''.join(json.dumps(line) + '\n' for line in lines))
        return name

    def transcribe_stream_languages(self, audio, languages: list[str], sample_rate: int = 16000, model: str | None = None):
        self.languages.append(languages)
        lines = []
        for stream in languages:
            text, confidence = STREAMS[audio][stream]
            final = dict(text=text, is_final=True, stream=stream)
            if confidence is not None:
                final['confidence'] = confidence
            lines += [dict(text=text[:3], is_final=False, stream=stream), final]
        name = audio + '.jsonl'
        (self.folder / name).write_text(''.join(json.dumps(line) + '\n' for line in lines))
        return name


class WhisperKenLMMock(ISelfManagingDecider):
    def __init__(self):
        self.languages = []

    def get_name(self):
        return 'WhisperKenLM'

    def transcribe(self, file, weight: float = 0.5, beams: int = 5, languages: list[str] | None = None) -> str:
        self.languages.append(languages)
        return TEXTS[file]


class GigaAMMock(ISelfManagingDecider):
    def __init__(self):
        self.requests = []

    def get_name(self):
        return 'GigaAM'

    def transcribe_stream(self, audio, languages: list[str] | None = None, expected_words: list[str] | None = None,
                          expected_phrases: dict[str, list[str]] | None = None, model: str | None = None) -> list[dict]:
        self.requests.append(dict(languages=languages, words=expected_words, phrases=expected_phrases, model=model))
        if audio == 'silence.wav':
            return []
        found = [dict(word=word, phrase=None, confidence=0.5, before='', heard=TEXTS[audio], after='') for word in expected_words or []]
        if audio == 'long.wav':
            found = None
        return [dict(text=TEXTS[audio], languages=languages, probability=1, found=found)]


class ChromaMock(ISelfManagingDecider):
    def __init__(self, scores: dict[str, float] | None = None):
        # The most probable command is always from another context
        self.scores = scores or {YES.get_name(): 0.9, TIME.get_name(): 0.5, NO_INTENT: -0.8}

    def get_name(self):
        return 'Chroma'

    def classify(self, texts: list[str], collection_name: str | None = None, by_nearest: bool = False) -> list[dict[str, float]]:
        return [self.scores for _ in texts]

    def familiarity(self, texts: list[str], collection_name: str | None = None) -> list[float]:
        return [1 for _ in texts]


class LlamaLoraServerMock(ISelfManagingDecider):
    def __init__(self, answer: str = f'\nintent: {YES.get_name()}'):
        self.answer = answer

    def get_name(self):
        return 'LlamaLoraServer'

    def completion(self, task_name: str, prompt: str, max_tokens: int = 32):
        return self.answer if '\nintent: ' not in prompt else re.sub('^\nintent: .+', '', self.answer)


class TranscriptionTestCase(TestCase):
    def setUp(self):
        self.temp_folder = Loc.create_test_folder()
        self.folder = self.temp_folder.__enter__()
        self.nemotron = NemotronMock(self.folder)
        self.whisper = WhisperKenLMMock()
        self.gigaam = GigaAMMock()

    def tearDown(self):
        self.temp_folder.__exit__(None, None, None)

    def run_service(self, service, *messages):
        self.service = service
        with BrainBox.Api.serverless_test([self.nemotron, self.whisper, self.gigaam]) as api:
            proc = AvatarDaemon(AvatarClient.default(), timeout_in_pull_in_seconds=0)
            proc.rules.bind(service)
            proc.rules.bind(BrainBoxService(api))
            return proc.debug_and_stop_by_message_type(NLUTextEvent, *messages).messages[-1]

    def test_nemotron_free_speech(self):
        request = FreeSpeechRecognitionRequest()
        result = self.run_service(StreamingSTTService(State(language='de'), self.folder), request, SoundStreamingStartEvent('free.wav'))
        self.assertEqual('free.wav', result.file_id)
        self.assertEqual('Hello there', result.text)
        self.assertEqual(request, result.request)
        self.assertIsNone(result.error)
        self.assertEqual(['de'], self.nemotron.languages)

    def test_nemotron_templates(self):
        result = self.run_service(StreamingSTTService(State(language='de'), self.folder), SoundStreamingStartEvent('time.wav'))
        self.assertEqual('What time is it', result.text)
        self.assertEqual(TemplatesRecognitionRequest(), result.request)
        self.assertEqual(['auto'], self.nemotron.languages)

    def test_nemotron_error_restores_the_request(self):
        request = FreeSpeechRecognitionRequest()
        result = self.run_service(StreamingSTTService(State(), self.folder), request, SoundStreamingStartEvent('cancelled.wav'))
        self.assertIsNone(result.text)
        self.assertIsNotNone(result.error)
        self.assertEqual(request, self.service.requested)

    def run_languages(self, file, state=None, *messages):
        service = StreamingSTTService(state or State(), self.folder, languages=('en', 'ru'))
        return self.run_service(service, *messages, SoundStreamingStartEvent(file))

    def test_nemotron_languages_most_confident(self):
        self.assertEqual('What time is it', self.run_languages('time.wav').text)
        self.assertEqual([['en', 'ru']], self.nemotron.languages)
        self.assertEqual('Привет', self.run_languages('privet.wav', State(language='en')).text)

    def test_nemotron_languages_only_stream_with_text(self):
        self.assertEqual('Включи свет', self.run_languages('light.wav').text)

    def test_nemotron_languages_nothing_heard(self):
        self.assertEqual('', self.run_languages('night.wav').text)

    def test_nemotron_languages_without_confidence(self):
        self.assertEqual('yeah', self.run_languages('da.wav').text)
        self.assertEqual('Да', self.run_languages('da.wav', State(language='ru')).text)

    def test_nemotron_languages_free_speech_is_one_stream(self):
        result = self.run_languages('free.wav', State(language='de'), FreeSpeechRecognitionRequest())
        self.assertEqual('Hello there', result.text)
        self.assertEqual(['de'], self.nemotron.languages)

    def test_read_final_text(self):
        lines = [dict(text='Hel', is_final=False), dict(text='Hello', is_final=True), dict(text=' there ', is_final=True)]
        content = ''.join(json.dumps(line) + '\n' for line in lines).encode()
        self.assertEqual('Hello there', StreamingSTTService.read_final_text(content))
        self.assertEqual('Hel', StreamingSTTService.read_final_text(content.split(b'\n')[0]))

    def test_whisper_kenlm_templates(self):
        result = self.run_service(WhisperKenLMSTTService(State(language='de')), SoundEvent('time.wav'))
        self.assertEqual('time.wav', result.file_id)
        self.assertEqual('What time is it', result.text)
        self.assertEqual(TemplatesRecognitionRequest(), result.request)
        self.assertEqual([['en', 'de', 'ru']], self.whisper.languages)

    def test_whisper_kenlm_free_speech(self):
        request = FreeSpeechRecognitionRequest()
        result = self.run_service(WhisperKenLMSTTService(State(language='de')), request, SoundEvent('free.wav'))
        self.assertEqual('Hello there', result.text)
        self.assertEqual(request, result.request)
        self.assertEqual([['de']], self.whisper.languages)

    def test_gigaam_templates(self):
        training = STTTrainingCommand([IntentsPack(MAIN_CONTEXT, (DATE, CHARACTER, SET_TIMER, TIME)), IntentsPack('Confirmation', (YES,))])
        words = ['Today', 'Tomorrow', 'Ocean', 'Forest']
        phrases = {
            'What is the date?': [],
            'What date is *?': ['Today', 'Tomorrow'],
            'I want to talk with *': ['Ocean', 'Forest'],
            'What time is it?': [],
        }
        for request, words, phrases in (
            (TemplatesRecognitionRequest(), words, phrases),
            (TemplatesRecognitionRequest('Confirmation'), [], {'Yes': []}),
        ):
            result = self.run_service(GigaAMSTTService(State(language='de')), training, request, SoundStreamingStartEvent('time.wav'))
            self.assertEqual(('time.wav', 'What time is it', request, None), (result.file_id, result.text, result.request, result.error))
            self.assertEqual(words, [option.word for option in result.hearings[0].found])
            self.assertEqual(
                dict(languages=['en', 'de', 'ru'], words=words, phrases=phrases, model='multilingual'), self.gigaam.requests[-1]
            )

    def test_gigaam_free_speech(self):
        for request, state, languages in (
            (FreeSpeechRecognitionRequest(), State(language='de'), ['de']),
            (FreeSpeechRecognitionRequest(language='ru'), State(language='de'), ['ru']),
            (FreeSpeechRecognitionRequest(), State(language=None), ['en', 'de', 'ru']),
        ):
            result = self.run_service(
                GigaAMSTTService(state), STTTrainingCommand([IntentsPack(MAIN_CONTEXT, (DATE,))]), request,
                SoundStreamingStartEvent('free.wav'),
            )
            self.assertEqual(('Hello there', request), (result.text, result.request))
            self.assertEqual(dict(languages=languages, words=None, phrases=None, model='multilingual'), self.gigaam.requests[-1])

    def test_gigaam_long_recording(self):
        result = self.run_service(GigaAMSTTService(State()), SoundStreamingStartEvent('long.wav'))
        self.assertEqual([HeardText(TEXTS['long.wav'], 1, ['en', 'de', 'ru'], None)], result.hearings)

    def test_gigaam_nothing_heard(self):
        result = self.run_service(GigaAMSTTService(State()), SoundStreamingStartEvent('silence.wav'))
        self.assertEqual(('', [], None), (result.text, result.hearings, result.error))

    def test_gigaam_error_restores_the_request(self):
        request = FreeSpeechRecognitionRequest()
        result = self.run_service(GigaAMSTTService(State()), request, SoundStreamingStartEvent('cancelled.wav'))
        self.assertIsNone(result.text)
        self.assertIn('KeyError', result.error)
        self.assertEqual(request, self.service.requested)


class NLUServiceTestCase(TestCase):
    def run_service(self, *messages, **kwargs):
        with BrainBox.Api.serverless_test([ChromaMock(), LlamaLoraServerMock(), Collector()]) as api:
            proc = AvatarDaemon(AvatarClient.default(), timeout_in_pull_in_seconds=0)
            proc.rules.bind(NLUService(**kwargs))
            proc.rules.bind(BrainBoxService(api))
            proc.client.push(NLUService.TrainingCommand([
                IntentsPack(MAIN_CONTEXT, (TIME,)),
                IntentsPack('Confirmation', (YES,)),
            ]))
            return proc.debug_and_stop_by_message_type(RecognitionEvent, *messages).messages[-1]

    def test_free_speech(self):
        result = self.run_service(NLUTextEvent('free.wav', 'Hello there', FreeSpeechRecognitionRequest()))
        self.assertEqual('free.wav', result.file_id)
        self.assertEqual('Hello there', result.recognition)
        self.assertIsNone(result.error)

    def test_templates(self):
        result = self.run_service(NLUTextEvent('time.wav', 'What time is it', TemplatesRecognitionRequest()))
        self.assertIsInstance(result.recognition, Utterance)
        self.assertEqual(TIME.get_name(), result.recognition.template.get_name())

    def test_templates_of_another_context(self):
        result = self.run_service(NLUTextEvent('yes.wav', 'Yes', TemplatesRecognitionRequest('Confirmation')))
        self.assertEqual(YES.get_name(), result.recognition.template.get_name())

    def test_lora_intent_outside_the_context(self):
        result = self.run_service(NLUTextEvent('time.wav', 'What time is it', TemplatesRecognitionRequest()),
                                  slots_adapter='nlu-slots', intent_source=IntentSource.LORA)
        self.assertEqual('What time is it', result.recognition)

    def test_unknown_context(self):
        result = self.run_service(NLUTextEvent('time.wav', 'What time is it', TemplatesRecognitionRequest('Unknown')))
        self.assertIsNone(result.recognition)
        self.assertIsNotNone(result.error)

    def test_transcription_error_is_passed(self):
        result = self.run_service(NLUTextEvent('time.wav', None, TemplatesRecognitionRequest(), 'error'))
        self.assertIsNone(result.recognition)
        self.assertEqual('error', result.error)


class PipelineTestCase(TestCase):
    def test_nemotron_to_nlu(self):
        with Loc.create_test_folder() as folder:
            with BrainBox.Api.serverless_test([NemotronMock(folder), ChromaMock(), Collector()]) as api:
                proc = AvatarDaemon(AvatarClient.default(), timeout_in_pull_in_seconds=0)
                proc.rules.bind(StreamingSTTService(State(), folder))
                proc.rules.bind(NLUService())
                proc.rules.bind(BrainBoxService(api))
                proc.client.push(NLUService.TrainingCommand([IntentsPack(MAIN_CONTEXT, (TIME,))]))
                result = proc.debug_and_stop_by_message_type(RecognitionEvent, SoundStreamingStartEvent('time.wav')).messages[-1]
                self.assertEqual('time.wav', result.file_id)
                self.assertEqual(TIME.get_name(), result.recognition.template.get_name())


class NluResultsTestCase(TestCase):
    def setUp(self):
        self.with_slots = NLUService(slots_adapter='nlu-slots')
        self.without_slots = NLUService()
        self.agreement = NLUService(slots_adapter='nlu-slots', intent_source=IntentSource.AGREEMENT)
        self.lora = NLUService(slots_adapter='nlu-slots', intent_source=IntentSource.LORA)

    def recognize(self, service, text, intent, slots=None, score=0.5):
        chroma = ChromaMock({intent.get_name(): score, NO_INTENT: -0.8})
        with BrainBox.Api.serverless_test([chroma, LlamaLoraServerMock(slots)]) as api:
            proc = AvatarDaemon(AvatarClient.default(), timeout_in_pull_in_seconds=0)
            proc.rules.bind(service)
            proc.rules.bind(BrainBoxService(api))
            proc.client.push(NLUService.TrainingCommand([IntentsPack(MAIN_CONTEXT, (SET_TIMER, CANCEL_TIMER, DATE, CHARACTER, TIME))]))
            event = NLUTextEvent('said.wav', text, TemplatesRecognitionRequest())
            result = proc.debug_and_stop_by_message_type(RecognitionEvent, event).messages[-1]
        self.assertIsNone(result.error)
        return result.recognition if isinstance(result.recognition, Utterance) else None

    def label(self, template):
        return '.'.join(template.get_name().split('.')[-2:])

    def test_slot_free_intent(self):
        self.assertIsInstance(self.recognize(self.with_slots, 'What time is it', TIME, '\n-'), Utterance)

    def test_values_are_extracted(self):
        recognition = self.recognize(self.with_slots, 'Поставь таймер на пять минут', SET_TIMER, '\nduration: 5m')
        self.assertEqual(timedelta(minutes=5), recognition.value['duration'])

    def test_no_value_said(self):
        recognition = self.recognize(self.with_slots, 'Cancel the timer', CANCEL_TIMER, '\n-')
        self.assertEqual({}, recognition.value)

    def test_missing_required_value_is_rejected(self):
        self.assertIsNone(self.recognize(self.with_slots, 'Set a timer', SET_TIMER, '\n-'))

    def test_unknown_option_is_rejected(self):
        self.assertIsNone(self.recognize(self.with_slots, 'Talk to Cliff', CHARACTER, '\ncharacter: Cliff'))

    def test_garbage_from_model_is_rejected(self):
        self.assertIsNone(self.recognize(self.with_slots, 'Set a timer', SET_TIMER, 'five minutes'))

    def test_chroma_ignores_the_intent_of_the_model(self):
        recognition = self.recognize(self.with_slots, 'Cancel the second timer', CANCEL_TIMER, f'\nintent: {self.label(TIME)}\nindex: 2')
        self.assertEqual({'index': 2}, recognition.value)
        self.assertIsNone(self.recognize(self.with_slots, 'Cancel', CANCEL_TIMER, f'\nintent: {self.label(CANCEL_TIMER)}', score=-0.5))

    def test_agreement_accepts_beyond_the_threshold(self):
        recognition = self.recognize(self.agreement, 'Cancel the second timer', CANCEL_TIMER,
                                     f'\nintent: {self.label(CANCEL_TIMER)}\nindex: 2', score=-0.5)
        self.assertEqual({'index': 2}, recognition.value)

    def test_disagreement_rejects_below_the_threshold(self):
        self.assertIsNone(self.recognize(self.agreement, 'What time is it', TIME, f'\nintent: {self.label(SET_TIMER)}', score=0.9))

    def test_lora_decides_without_chroma(self):
        recognition = self.recognize(self.lora, 'Cancel the second timer', TIME, f'\nintent: {self.label(CANCEL_TIMER)}\nindex: 2')
        self.assertEqual({'index': 2}, recognition.value)
        self.assertEqual(CANCEL_TIMER.get_name(), recognition.template.get_name())

    def test_lora_not_a_command(self):
        self.assertIsNone(self.recognize(self.lora, 'Pass the salt', TIME, '\nintent: none'))
        self.assertIsNone(self.recognize(self.lora, 'Pass the salt', TIME, '\nintent: unknown_intent'))

    def test_lora_needs_the_adapter(self):
        with self.assertRaises(ValueError):
            NLUService(intent_source=IntentSource.LORA)

    def test_without_slots_model_variables_are_rejected(self):
        self.assertIsNone(self.recognize(self.without_slots, 'Cancel the timer', CANCEL_TIMER))
