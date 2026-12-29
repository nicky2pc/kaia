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
from grammatron import Utterance
from avatar.daemon import (
    BrainBoxService, ChatCommand, InitializationEvent, TextEvent, NLUTextEvent, RecognitionEvent, STTTrainingCommand,
    TemplatesRecognitionRequest, State, SoundEvent, StreamingSTTService, WhisperKenLMSTTService, GigaAMSTTService,
    IntentsPack, MAIN_CONTEXT,
)
from avatar.daemon.common import TickEvent, SoundStreamingStartEvent, SoundStreamingEndEvent
from avatar.daemon.streaming_stt_service.nlu_text_event import HeardOption, HeardText
from avatar.messaging import AvatarDaemon, AvatarClient
from avatar.messaging.processing.filters import IProcessingFilter, ExceptionFilter, MaxTimeFilter
from chara.nlu.testbed import (
    TestbedIntents, TestbedService, TestbedChatService, ReportingNLUService, NLUReportEvent,
    SilenceSkippingWhisperKenLMSTTService, loudest_window_level, TestbedDaemonSettings, Stt, NLULatency, evaluate_on_recordings,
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


class DecimaMock(ISelfManagingDecider):
    def get_name(self):
        return 'Decima'

    def decide(self, text: str, question: str, answers: list[str]) -> dict[str, float]:
        return {answer: 0.9 if answer == 'yes' else 0.1 for answer in answers}


class LlamaLoraServerMock(ISelfManagingDecider):
    def get_name(self):
        return 'LlamaLoraServer'

    def completion(self, task_name: str, prompt: str, max_tokens: int = 32):
        return f'\nintent: {_label(CALL)}\nperson: Naruto'


class GigaAMMock(ISelfManagingDecider):
    """The recordings of the test are their texts"""
    def get_name(self):
        return 'GigaAM'

    def transcribe(self, file, languages: list[str] | None = None, expected_words: list[str] | None = None,
                   expected_phrases: dict[str, list[str]] | None = None, model: str | None = None) -> list[dict]:
        text = self.api.cache.read(file).decode()
        if text == 'broken':
            raise ValueError('This is not a recording')
        if text == 'Nice weather':
            time.sleep(1.1)  # a real one may take even longer
        return [dict(text=text, languages=languages, probability=1, found=None)]


class ReportInChatFilter(IProcessingFilter):
    """The queue is empty while BrainBoxService is working, so the daemon must wait for the report itself"""
    def should_stop_on_queue(self, messages):
        return any(isinstance(m, ChatCommand) and m.type == ChatCommand.MessageType.system for m in messages)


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
        self.assertEqual({'Call the ninja': f'\nintent: {_label(CALL)}\nperson: Naruto'}, report.slots)
        self.assertIsInstance(report.recognition, Utterance)
        self.assertEqual({'person': 'Naruto'}, report.recognition.value)
        self.assertEqual(report.file_id, _last(messages, RecognitionEvent).file_id)

    def test_report_is_shown_in_chat(self):
        messages = self.run_testbed(ReportInChatFilter(), TextEvent('Call Naruto'))
        self.assertIn('recognized: TestbedIntents.call', _last(messages, ChatCommand).text)

    def test_typed_text_comes_before_its_report(self):
        messages = self.run_testbed(ReportInChatFilter(), TextEvent('Call Naruto'))
        chat = [m for m in messages if isinstance(m, ChatCommand)]
        self.assertEqual([ChatCommand.MessageType.from_user, ChatCommand.MessageType.system], [m.type for m in chat])

    def test_latency_of_recording(self):
        messages = self.run_testbed(
            NLUReportEvent,
            STTTrainingCommand([IntentsPack(MAIN_CONTEXT, tuple(TestbedIntents.get_templates()))]),
            SoundStreamingStartEvent('recording.wav'),
            SoundStreamingEndEvent('recording.wav', True),
            NLUTextEvent('recording.wav', 'Call Yuki', TemplatesRecognitionRequest()),
        )
        latency = _last(messages, NLUReportEvent).latency
        self.assertLessEqual(latency.recording_started, latency.recording_finished)
        self.assertLessEqual(latency.recording_finished, latency.stt_finished)
        self.assertLessEqual(latency.stt_finished, latency.chroma_finished)
        self.assertLessEqual(latency.chroma_finished, latency.decima_finished)
        self.assertLessEqual(latency.decima_finished, latency.ner_finished)
        self.assertLessEqual(latency.ner_finished, latency.emitted)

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
        self.assertIsNone(report.latency.ner_finished)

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
            (Path(folder)/'recordings.json').write_text(json.dumps([dict(file='broken.wav', language='en', intent='none')]))
            (Path(folder)/'broken.wav').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'broken.wav is not recognized'):
                evaluate_on_recordings(api, TestbedIntents.get_templates(), Path(folder))
        self.assertTrue(output.getvalue().startswith("Call Kagami.wav: expected TestbedIntents.call {'person': 'Naruto'}\ntext: Call Kagami\n"))
        self.assertTrue(output.getvalue().endswith('de: 0 of 1 are right\nen: 2 of 3 are right\n'))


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
        latency = NLULatency(
            t, t + timedelta(seconds=2), t + timedelta(seconds=2.5),
            t + timedelta(seconds=2.6), t + timedelta(seconds=2.7), t + timedelta(seconds=2.8), t + timedelta(seconds=3),
        )
        self.assertEqual(
            'latency: recorded 12:00:00.000-12:00:02.000 (2.00s) | stt +0.50s | chroma +0.10s | decima +0.20s'
            ' | ner +0.30s | emitted +1.00s',
            latency.to_str(),
        )

    def test_latency_without_recording(self):
        t = datetime(2026, 11, 1, 12, 0, 0)
        latency = NLULatency(stt_finished=t, chroma_finished=t + timedelta(seconds=0.1), emitted=t)
        self.assertEqual('latency: chroma +0.10s', latency.to_str())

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
    def test_report_of_recording_waits_for_its_text(self):
        service = TestbedChatService()
        self.assertEqual((), service.on_report(_report('recording.wav', 'Позвони Наруто')))
        message, report = service.on_event(TextEvent(CALL.utter(dict(person='Naruto')), file_id='recording.wav'))
        self.assertEqual(ChatCommand.MessageType.from_user, message.type)
        self.assertEqual('Позвони Наруто', message.text)
        self.assertEqual(ChatCommand.MessageType.system, report.type)
        self.assertIn("recognized: TestbedIntents.call {'person': 'Naruto'}", report.text)
        self.assertTrue(report.text.endswith('\nrecording: recording.wav'))
        self.assertEqual({}, service.held_reports)

    def test_text_of_recording_waits_for_its_report(self):
        service = TestbedChatService()
        self.assertEqual((), service.on_event(TextEvent(CALL.utter(dict(person='Naruto')), file_id='recording.fixed.wav')))
        message, report = service.on_report(_report('recording.wav', 'Позвони Наруто'))
        self.assertEqual('Позвони Наруто', message.text)
        self.assertIn("recognized: TestbedIntents.call {'person': 'Naruto'}", report.text)
        self.assertEqual({}, service.held_texts)

    def test_streamed_recording_and_its_fixed_copy_are_paired(self):
        service = TestbedChatService()
        service.on_report(_report('recording.wav', 'Позвони Наруто'))
        message, report = service.on_event(TextEvent(CALL.utter(dict(person='Naruto')), file_id='recording.fixed.wav'))
        self.assertEqual('Позвони Наруто', message.text)

    def test_languages_of_recording_are_shown(self):
        events = [
            dict(text='Позвони Наруто', confidence=0.99, is_final=True, stream='ru'),
            dict(text='pozvoni naruto', confidence=0.95, is_final=True, stream='en'),
            dict(text='', confidence=1.0, is_final=True, stream='de'),
        ]
        line = "languages: ru 0.990 'Позвони Наруто' (chosen) | en 0.950 'pozvoni naruto' | de nothing\ntext:"
        with tempfile.TemporaryDirectory() as folder:
            name = 'recording.nemotron-stream.nemotron.transcribe_stream_languages.1.jsonl'
            (Path(folder)/name).write_text('\n'.join(json.dumps(e) for e in events))
            service = TestbedChatService(Path(folder))
            service.on_report(_report('recording.wav', 'Позвони Наруто'))
            message, report = service.on_event(TextEvent(CALL.utter(dict(person='Naruto')), file_id='recording.fixed.wav'))
            self.assertTrue(report.text.startswith(line))
            service.on_event(TextEvent(CALL.utter(dict(person='Naruto')), file_id='recording.fixed.wav'))
            message, report = service.on_report(_report('recording.wav', 'Позвони Наруто'))
            self.assertTrue(report.text.startswith(line))
            (report,) = service.on_report(_report('recording.wav', ''))
            self.assertTrue(report.text.startswith("languages: ru 0.990 'Позвони Наруто' | en 0.950 'pozvoni naruto' | de nothing\ntext:"))
            (report,) = service.on_report(_report('typed-1', 'Call Naruto'))
            self.assertTrue(report.text.startswith('text:'))

    def test_report_of_typed_text_is_shown_at_once(self):
        (command,) = TestbedChatService().on_report(_report('typed-1', 'Call Naruto'))
        self.assertEqual(ChatCommand.MessageType.system, command.type)

    def test_typed_text_is_shown_at_once(self):
        (message,) = TestbedChatService().on_event(TextEvent('Call Naruto'))
        self.assertEqual(ChatCommand.MessageType.from_user, message.type)

    def test_empty_recording_is_shown_at_once(self):
        service = TestbedChatService()
        (command,) = service.on_report(_report('recording.wav', ''))
        self.assertEqual(ChatCommand.MessageType.system, command.type)
        self.assertEqual({}, service.held_reports)

    def test_report_without_text_is_shown_after_a_while(self):
        service = TestbedChatService()
        service.on_report(_report('recording.wav', 'Позвони Наруто'))
        self.assertEqual((), service.on_tick(TickEvent(datetime.now())))
        (report,) = service.on_tick(TickEvent(datetime.now() + timedelta(seconds=10)))
        self.assertEqual(ChatCommand.MessageType.system, report.type)
        self.assertEqual({}, service.held_reports)

    def test_text_without_report_is_shown_after_a_while(self):
        service = TestbedChatService()
        service.on_event(TextEvent('Hello', file_id='recording.fixed.wav'))
        self.assertEqual((), service.on_tick(TickEvent(datetime.now())))
        (message,) = service.on_tick(TickEvent(datetime.now() + timedelta(seconds=10)))
        self.assertEqual(ChatCommand.MessageType.from_user, message.type)
        self.assertEqual({}, service.held_texts)

    def test_empty_typed_text_is_ignored(self):
        self.assertIsNone(TestbedService([]).on_typed_text(TextEvent('  ')))
        self.assertEqual((), TestbedChatService().on_event(TextEvent('')))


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
