import json
import tempfile
import time
import wave
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
import numpy as np
from brainbox import BrainBox, ISelfManagingDecider
from brainbox.deciders import Collector
from grammatron import Template, Utterance
from avatar.daemon import (
    BrainBoxService, ChatCommand, InitializationEvent, TextEvent, NLUTextEvent, RecognitionEvent, STTTrainingCommand,
    TemplatesRecognitionRequest, State, SoundEvent, StreamingSTTService, WhisperKenLMSTTService, GigaAMSTTService,
    IntentsPack, MAIN_CONTEXT,
)
from avatar.daemon.common import SoundStreamingStartEvent, SoundStreamingEndEvent
from avatar.daemon.streaming_stt_service.nlu_text_event import HeardOption, HeardText
from avatar.messaging import AvatarDaemon, AvatarClient
from avatar.messaging.processing.filters import IProcessingFilter, ExceptionFilter, MaxTimeFilter
from chara.nlu.testbed import (
    TestbedIntents, TestbedService, TestbedChatService, ReportingNLUService, NLUReportEvent,
    SilenceSkippingWhisperKenLMSTTService, loudest_window_level, TestbedDaemonSettings, Stt, NLULatency, evaluate_on_recordings,
    RecognitionCard, FeedbackService, FeedbackEvent,
)

CALL = TestbedIntents.call
WEATHER = TestbedIntents.weather


def _last(messages, type):
    return [m for m in messages if isinstance(m, type)][-1]


def _label(template):
    return '.'.join(template.get_name().split('.')[-2:])


class ChromaMock(ISelfManagingDecider):
    def get_name(self):
        return 'Chroma'

    def classify(self, texts: list[str], collection_name: str | None = None, by_nearest: bool = False) -> list[dict[str, float]]:
        return [{CALL.get_name(): 0.8 if text.startswith('Call') else -0.8, WEATHER.get_name(): -0.8, 'none': -0.8} for text in texts]

    def familiarity(self, texts: list[str], collection_name: str | None = None) -> list[float]:
        return [1 for _ in texts]


class DecimaMock(ISelfManagingDecider):
    def get_name(self):
        return 'Decima'

    def decide(self, text: str, question: str, answers: list[str]) -> dict[str, float]:
        return {answer: 0.9 if answer == 'yes' else 0.1 for answer in answers}


class LlamaLoraServerMock(ISelfManagingDecider):
    def get_name(self):
        return 'LlamaLoraServer'

    def completion(self, task_name: str, prompt: str, max_tokens: int = 32):
        intent = f'\nintent: {_label(CALL)}'
        return ('' if prompt.endswith(intent) else intent) + '\nperson: Naruto'


class GigaAMMock(ISelfManagingDecider):
    """The recordings of the test are their texts"""
    def get_name(self):
        return 'GigaAM'

    def transcribe_stream(self, audio, languages: list[str] | None = None, expected_words: list[str] | None = None,
                          expected_phrases: dict[str, list[str]] | None = None, model: str | None = None) -> list[dict]:
        text = self.api.cache.read(audio).decode()
        if text == 'broken':
            raise ValueError('This is not a recording')
        if text == 'Nice weather':
            time.sleep(1.1)  # a real one may take even longer
        return [dict(text=text, languages=languages, probability=1, found=None)]


class CardFilter(IProcessingFilter):
    """The queue is empty while BrainBoxService is working, so the daemon must wait for the card itself"""
    def should_stop_on_queue(self, messages):
        return any(isinstance(m, RecognitionCard) for m in messages)


class TestbedTestCase(TestCase):
    def run_testbed(self, stop, *messages):
        """Runs until a message of type `stop`, until the filter `stop` fires, or until the queue is empty if it is None"""
        with BrainBox.Api.serverless_test([ChromaMock(), DecimaMock(), LlamaLoraServerMock(), Collector()]) as api:
            proc = AvatarDaemon(AvatarClient.default(), timeout_in_pull_in_seconds=0)
            proc.rules.bind(TestbedService(TestbedIntents.get_templates()))
            proc.rules.bind(TestbedChatService())
            proc.rules.bind(ReportingNLUService(slots_adapter='nlu-slots', double_check=True, brainbox_api=api))
            proc.rules.bind(BrainBoxService(api))
            if stop is None:
                return proc.debug_and_stop_by_empty_queue(InitializationEvent(), *messages).messages
            if isinstance(stop, IProcessingFilter):
                return proc.debug((InitializationEvent(), *messages), [stop, ExceptionFilter(), MaxTimeFilter(10)]).messages
            return proc.debug_and_stop_by_message_type(stop, InitializationEvent(), *messages).messages

    def test_initialization_trains_nlu(self):
        messages = self.run_testbed(STTTrainingCommand)
        templates = _last(messages, STTTrainingCommand).packs[0].templates
        self.assertEqual(len(TestbedIntents.get_templates()), len(templates))

    def test_typed_text_is_reported(self):
        messages = self.run_testbed(NLUReportEvent, TextEvent('Call the ninja'))
        report = _last(messages, NLUReportEvent)
        self.assertEqual('Call the ninja', report.text)
        self.assertIsNone(report.hearings)
        self.assertEqual({f'{_label(CALL)} (no option of the list)', _label(WEATHER), 'none'}, {name for name, _ in report.commands})
        self.assertEqual([(f'{_label(CALL)} (no option of the list)', 0.9)], report.double_check)
        self.assertEqual({f'Call the ninja\nintent: {_label(CALL)}': '\nperson: Naruto'}, report.slots)
        self.assertIn(f"slots of 'Call the ninja': intent: {_label(CALL)} | person: Naruto\n", report.to_str())
        self.assertIsInstance(report.recognition, Utterance)
        self.assertEqual({'person': 'Naruto'}, report.recognition.value)
        self.assertEqual(report.file_id, _last(messages, RecognitionEvent).file_id)

    def test_typed_text_comes_before_its_card(self):
        messages = self.run_testbed(CardFilter(), TextEvent('Call Naruto'))
        text, card = [m for m in messages if isinstance(m, (ChatCommand, RecognitionCard))]
        self.assertEqual((ChatCommand.MessageType.from_user, 'Call Naruto.'), (text.type, text.text))
        self.assertEqual(('Call Naruto', _label(CALL), {'person': 'Naruto'}), (card.command, card.intent, card.values))
        self.assertFalse(card.is_recording)
        self.assertGreater(card.seconds, 0)

    def test_latency_of_recording(self):
        messages = self.run_testbed(
            NLUReportEvent,
            STTTrainingCommand([IntentsPack(MAIN_CONTEXT, tuple(TestbedIntents.get_templates()))]),
            SoundStreamingStartEvent('recording.wav'),
            SoundStreamingEndEvent('recording.wav', True),
            NLUTextEvent('recording.wav', 'Call Yuki', TemplatesRecognitionRequest()),
        )
        report = _last(messages, NLUReportEvent)
        self.assertEqual('recording.fixed.wav', report.file_id)  # the page can play this one
        latency = report.latency
        self.assertLessEqual(latency.recording_started, latency.recording_finished)
        self.assertLessEqual(latency.recording_finished, latency.stt_finished)
        self.assertGreater(min(latency.chroma, latency.decima, latency.ner), 0)
        of_jobs = timedelta(seconds=latency.chroma + latency.decima + latency.ner)
        self.assertLessEqual(latency.stt_finished + of_jobs, latency.emitted)

    def test_everything_heard_is_reported(self):
        found = HeardOption('Todoroki', None, 0.99, 'Call', 'Todoraki', '')
        hearings = [
            HeardText('Кол Тодораки', 0.6, ['ru'], []),
            HeardText('Call Todoraki', 0.4, ['en', 'de'], [found]),
        ]
        messages = self.run_testbed(
            NLUReportEvent,
            STTTrainingCommand([IntentsPack(MAIN_CONTEXT, tuple(TestbedIntents.get_templates()))]),
            NLUTextEvent('recording.wav', 'Кол Тодораки', TemplatesRecognitionRequest(), hearings=hearings),
        )
        report = _last(messages, NLUReportEvent)
        self.assertEqual({'person': 'Todoroki'}, report.recognition.value)
        self.assertEqual('Call Todoraki', report.text)  # not the most probable text, but the one that is the command
        self.assertEqual((hearings, {}), (report.hearings, report.slots))
        self.assertEqual(f'{_label(CALL)} person=Todoroki', report.commands[0][0])
        self.assertIsNone(report.latency.ner)

    def test_recognized_speech_is_not_sent_again(self):
        messages = self.run_testbed(None, TextEvent('Call Naruto', file_id='recording.wav'))
        self.assertFalse(any(isinstance(m, NLUTextEvent) for m in messages))


class EvaluationTestCase(TestCase):
    def test_own_recordings(self):
        call = dict(intent=_label(CALL), values=dict(person='Naruto'))
        recordings = [
            dict(file='Call Naruto.wav', language='en', **call),
            dict(file='Call Kagami.wav', language='en', **call),
            dict(file='Nice weather.wav', language='en', intent='none'),
            dict(file='Schönes Wetter.wav', language='de', **call),
        ]
        output, gigaam = StringIO(), GigaAMMock()
        with (
            tempfile.TemporaryDirectory() as folder, redirect_stdout(output),
            BrainBox.Api.serverless_test([gigaam, ChromaMock(), DecimaMock(), LlamaLoraServerMock(), Collector()]) as api,
        ):
            gigaam.api = api
            for recording in recordings:
                (Path(folder)/recording['file']).write_text(Path(recording['file']).stem)
            (Path(folder)/'recordings.json').write_text(json.dumps(recordings), encoding='utf-8')
            for _ in range(2):  # BrainBox remembers the jobs of the first time
                results = evaluate_on_recordings(api, TestbedIntents.get_templates(), Path(folder))
                self.assertEqual([True, False, True, False], [result['is_right'] for result in results])
            recordings = [dict(file='Call Naruto.wav', **call), dict(file='Call Kagami.wav', intent=None)]
            (Path(folder)/'recordings.json').write_text(json.dumps(recordings), encoding='utf-8')
            self.assertEqual(1, len(evaluate_on_recordings(api, TestbedIntents.get_templates(), Path(folder))))
            (Path(folder)/'recordings.json').write_text(json.dumps([dict(file='broken.wav', language='en', intent='none')]))
            (Path(folder)/'broken.wav').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'broken.wav is not recognized'):
                evaluate_on_recordings(api, TestbedIntents.get_templates(), Path(folder))
        self.assertTrue(output.getvalue().startswith("Call Kagami.wav: expected TestbedIntents.call {'person': 'Naruto'}\ntext: Call Kagami\n"))
        self.assertIn('de: 0 of 1 are right\nen: 2 of 3 are right\nall: 2 of 4 are right\n', output.getvalue())
        self.assertTrue(output.getvalue().endswith('all: 1 of 1 are right\n1 more without the right answer\n'))


class NLUReportTestCase(TestCase):
    def test_to_str(self):
        found = [
            HeardOption('Naruto', None, 0.934, 'Coal', 'Narota', ''),
            HeardOption('Naruto', 'Call *', 0.9, 'Coal', 'Narota', ''),
            HeardOption(None, 'Good night', 0.01, '', 'Coal Narota', ''),
        ]
        report = NLUReportEvent(
            'file', 'Coal Narota',
            [HeardText('Coal Narota', 0.957, ['en', 'de'], found), HeardText('Кол Нарота', 0.043, ['ru'])],
            [('TestbedIntents.call person=Naruto', 0.912), ('none', 0.01)],
            {'Coal Narota': '\nintent: TestbedIntents.call\nperson: Narota'},
            CALL.utter(dict(person='Naruto')),
            double_check=[('TestbedIntents.call person=Naruto', 0.973)],
        )
        self.assertEqual(
            "text: Coal Narota\n"
            "heard: 0.96 'Coal Narota' (en, de)\n"
            "  0.93 'Naruto' instead of 'Narota'\n"
            "  0.90 'Call Naruto' instead of 'Coal Narota'\n"
            "  0.01 'Good night' instead of 'Coal Narota'\n"
            "heard: 0.04 'Кол Нарота' (ru)\n"
            "commands: 0.91 TestbedIntents.call person=Naruto | 0.01 none\n"
            "double check: 0.97 TestbedIntents.call person=Naruto\n"
            "slots of 'Coal Narota': intent: TestbedIntents.call | person: Narota\n"
            "recognized: TestbedIntents.call {'person': 'Naruto'}",
            report.to_str(),
        )

    def test_not_recognized(self):
        report = NLUReportEvent('file', 'Pass the salt', None, [('none', 0.9)], {}, 'Pass the salt')
        self.assertEqual('text: Pass the salt\ncommands: 0.90 none\nrecognized: nothing', report.to_str())

    def test_latency_to_str(self):
        t = datetime(2026, 11, 1, 12, 0, 0)
        latency = NLULatency(t, t + timedelta(seconds=2), t + timedelta(seconds=2.5), 0.1, 0.05, 0.3, t + timedelta(seconds=3))
        self.assertEqual(
            'latency: recorded 12:00:00.000-12:00:02.000 (2.00s) | stt +0.50s | chroma 0.10s | decima 0.05s'
            ' | ner 0.30s | emitted +1.00s',
            latency.to_str(),
        )

    def test_latency_without_recording(self):
        t = datetime(2026, 11, 1, 12, 0, 0)
        latency = NLULatency(stt_finished=t, chroma=0.1, emitted=t)
        self.assertEqual('latency: chroma 0.10s', latency.to_str())

    def test_typed_text_request(self):
        event = TestbedService([]).on_typed_text(TextEvent('Call Naruto'))
        self.assertEqual(TemplatesRecognitionRequest(), event.request)
        self.assertTrue(event.file_id.startswith('typed-'))


class SttTestCase(TestCase):
    def test_each_stt_creates_its_service(self):
        app = SimpleNamespace(brainbox_cache_folder='cache')
        services = {stt: TestbedDaemonSettings(stt=stt).create_stt_service(app, State()) for stt in Stt.ALL}
        self.assertIsNone(services[Stt.NEMOTRON].languages)
        self.assertEqual(Stt.LANGUAGES, services[Stt.NEMOTRON_LANGUAGES].languages)
        self.assertIsInstance(services[Stt.NEMOTRON_LANGUAGES], StreamingSTTService)
        self.assertIsInstance(services[Stt.WHISPER_KENLM], WhisperKenLMSTTService)
        self.assertIsInstance(services[Stt.GIGAAM], GigaAMSTTService)

    def test_unknown_stt(self):
        with self.assertRaises(ValueError):
            TestbedDaemonSettings(stt='vosk').create_stt_service(SimpleNamespace(brainbox_cache_folder='cache'), State())


def _report(file_id: str, text: str) -> NLUReportEvent:
    return NLUReportEvent(file_id, text, None, [('TestbedIntents.call person=Naruto', 0.9)], {}, CALL.utter(dict(person='Naruto')))


class TestbedChatServiceTestCase(TestCase):
    def test_card_of_recording(self):
        t = datetime(2026, 11, 1, 12, 0, 0)
        report = _report('recording.wav', 'Coal Narota')
        report.latency = NLULatency(t, t + timedelta(seconds=2), t + timedelta(seconds=2.5), emitted=t + timedelta(seconds=3))
        details = report.to_str() + '\nrecording: recording.wav'
        self.assertEqual(
            RecognitionCard(
                'recording.wav', True, 'Call Naruto', 'TestbedIntents.call', {'person': 'Naruto'}, 'Coal Narota', 1.0, False, details,
            ),
            TestbedChatService().on_report(report),
        )
        self.assertIsNone(TestbedChatService().on_event(TextEvent(report.recognition, file_id='recording.fixed.wav')))

    def test_no_command(self):
        for recognition, error in (('Pass the salt', None), (None, 'Traceback')):
            card = TestbedChatService().on_report(NLUReportEvent('recording.wav', 'Pass the salt', None, [], {}, recognition, error))
            self.assertEqual((None, None, error is not None), (card.command, card.intent, card.has_error))

    def test_values_are_in_words_of_the_template(self):
        report = _report('recording.wav', 'Stop the fifth')
        report.recognition = TestbedIntents.stop_alarm.utter(dict(index=5))
        card = TestbedChatService().on_report(report)
        self.assertEqual(('Stop the 5th alarm', {'index': '5'}), (card.command, card.values))

    def test_command_without_english(self):
        report = _report('recording.wav', 'Включи свет')
        report.recognition = Template(ru='Включи свет').with_name('Intents.light').utter()
        self.assertEqual('Включи свет', TestbedChatService().on_report(report).command)

    def test_languages_of_recording_are_shown(self):
        events = [
            dict(text='Позвони Наруто', confidence=0.99, is_final=True, stream='ru'),
            dict(text='pozvoni naruto', confidence=0.95, is_final=True, stream='en'),
            dict(text='', confidence=1.0, is_final=True, stream='de'),
        ]
        with tempfile.TemporaryDirectory() as folder:
            name = 'recording.nemotron-stream.nemotron.transcribe_stream_languages.1.jsonl'
            (Path(folder)/name).write_text('\n'.join(json.dumps(e) for e in events))
            service = TestbedChatService(Path(folder))
            for file_id, text, expected in (
                ('recording.wav', 'Позвони Наруто',
                 "languages: ru 0.990 'Позвони Наруто' (chosen) | en 0.950 'pozvoni naruto' | de nothing\ntext:"),
                ('recording.wav', '', "languages: ru 0.990 'Позвони Наруто' | en 0.950 'pozvoni naruto' | de nothing\ntext:"),
                ('typed-1', 'Call Naruto', 'text:'),
            ):
                self.assertTrue(service.on_report(_report(file_id, text)).details.startswith(expected))

    def test_empty_typed_text_is_ignored(self):
        self.assertIsNone(TestbedService([]).on_typed_text(TextEvent('  ')))
        self.assertIsNone(TestbedChatService().on_event(TextEvent('')))


class FeedbackServiceTestCase(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache, self.folder = Path(folder.name)/'cache', Path(folder.name)/'recordings'
        self.cache.mkdir()
        self.service = FeedbackService(TestbedIntents.get_templates(), self.cache, self.folder)
        for file_id in ('1.wav', '2.wav'):
            (self.cache/file_id).write_text(file_id)
            self.service.on_report(_report(file_id, 'Coal Narota'))

    def send(self, *args, **kwargs):
        return self.service.on_feedback(FeedbackEvent(*args, **kwargs)).error

    def answers(self):
        rows = json.loads((self.folder/'recordings.json').read_text(encoding='utf-8'))
        return [(row['file'], row['intent'], row['values']) for row in rows]

    def test_commands(self):
        commands = self.service.on_initialization(InitializationEvent()).commands
        self.assertEqual(len(TestbedIntents.get_templates()), len(commands))
        self.assertEqual({}, commands['TestbedIntents.weather'])
        self.assertIn('Kagami', commands['TestbedIntents.call']['person'])
        self.assertEqual({'minutes': []}, commands['TestbedIntents.remind'])

    def test_right_answer(self):
        self.assertIsNone(self.send('1.wav', True))
        call = dict(intent='TestbedIntents.call', values=dict(person='Naruto'))
        self.assertEqual(
            [dict(file='1.wav', **call, recognized=dict(text='Coal Narota', **call))],
            json.loads((self.folder/'recordings.json').read_text(encoding='utf-8')),
        )
        self.assertEqual('1.wav', (self.folder/'1.wav').read_text())

    def test_last_feedback_is_kept(self):
        self.send('1.wav', True)
        self.send('2.wav', False)
        self.assertEqual([('1.wav', 'TestbedIntents.call', {'person': 'Naruto'}), ('2.wav', None, {})], self.answers())
        self.assertIsNone(self.send('1.wav', False, 'TestbedIntents.remind', {'minutes': '15'}))
        self.assertIsNone(self.send('2.wav', False, 'none'))
        self.assertEqual([('1.wav', 'TestbedIntents.remind', {'minutes': '15'}), ('2.wav', 'none', {})], self.answers())

    def test_impossible_correction_is_not_saved(self):
        self.send('1.wav', True)
        for intent, values in (
            ('TestbedIntents.call', {'person': 'Nobody'}),
            ('TestbedIntents.call', {}),
            ('TestbedIntents.remind', {'minutes': '90'}),
            ('TestbedIntents.weather', {'person': 'Naruto'}),
            ('TestbedIntents.call', {'person': 'Naruto'}),  # the same as recognized
        ):
            self.assertIsNotNone(self.send('1.wav', False, intent, values))
        self.assertEqual([('1.wav', 'TestbedIntents.call', {'person': 'Naruto'})], self.answers())


def _write_wav(path: Path, samples: np.ndarray):
    with wave.open(str(path), 'wb') as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes((samples * 32767).astype(np.int16).tobytes())


class SilenceSkippingTestCase(TestCase):
    def test_loudest_window_level(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'a.wav'
            samples = np.zeros(16000)
            samples[8192:8704] = 0.5
            _write_wav(path, samples)
            self.assertAlmostEqual(0.5, loudest_window_level(path), places=2)

    def test_silence_is_not_sent_to_whisper(self):
        with tempfile.TemporaryDirectory() as folder:
            _write_wav(Path(folder) / 'silence.wav', np.full(8000, 0.001))
            service = SilenceSkippingWhisperKenLMSTTService(State(), folder)
            event = service.transcribe(SoundEvent('silence.wav'))
            self.assertEqual('', event.text)
            self.assertEqual('silence.wav', event.file_id)
            self.assertEqual(TemplatesRecognitionRequest(), event.request)
