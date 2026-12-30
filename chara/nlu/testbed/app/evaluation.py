import json
import uuid
from pathlib import Path
from brainbox import BrainBox
from grammatron import Template
from avatar.daemon import BrainBoxService, InitializationEvent, SoundStreamingStartEvent, State
from avatar.messaging import AvatarClient, AvatarDaemon
from avatar.messaging.processing.filters import ExceptionFilter, MessageFoundFilter, QueueEmptyFilter
from kaia.app import KaiaApp
from .app import Stt, TestbedDaemonSettings
from .feedback_service import RECORDINGS, answer
from .reporting_nlu_service import NLUReportEvent


def evaluate_on_recordings(api: BrainBox.Api, templates: list[Template], folder: Path) -> list[dict]:
    """
    Recognizes your own recordings with the deployed models, as the testbed does it with Stt.GIGAAM. Prints the report of NLU for each
    mistake, then the number of the right answers.

    `folder` has the recordings and `recordings.json`, see FeedbackService: `[{"file": "1.wav", "intent": "TestbedIntents.call",
    "values": {"person": "Naruto"}}]`. `intent` is `none` for the speech that is not a command, and null if the right answer
    is not known: these recordings are skipped. With `language`, the right answers are also counted in each language.
    """
    app = KaiaApp(folder, brainbox_api=api)
    settings, state = TestbedDaemonSettings(templates=templates, stt=Stt.GIGAAM), State()
    daemon = AvatarDaemon(AvatarClient.default(), timeout_in_pull_in_seconds=0)
    for service in (settings.create_testbed_service, settings.create_stt_service, settings.create_nlu_service):
        daemon.rules.bind(service(app, state))
    daemon.rules.bind(BrainBoxService(api))
    daemon.debug([InitializationEvent()], [QueueEmptyFilter(), ExceptionFilter()])

    results = []
    recordings = json.loads((folder/RECORDINGS).read_text(encoding='utf-8'))
    for recording in recordings:
        if recording['intent'] is None:
            continue
        file_id = f'{uuid.uuid4()}.wav'  # the jobs of BrainBox are named after it, and each name can be used only once
        api.cache.upload(file_id, folder/recording['file'])
        report = daemon.debug([SoundStreamingStartEvent(file_id)], [MessageFoundFilter(NLUReportEvent), ExceptionFilter()]).messages[-1]
        if report.error is not None:
            raise ValueError(f"{recording['file']} is not recognized:\n{report.error}")
        expected = dict(intent=recording['intent'], values={name: str(value) for name, value in recording.get('values', {}).items()})
        is_right = answer(report.recognition) == expected
        results.append(dict(recording, is_right=is_right, report=report))
        if not is_right:
            print(f"{recording['file']}: expected {expected['intent']} {expected['values']}\n{report.to_str()}\n")
    for language in sorted({result['language'] for result in results if 'language' in result}):
        _print_right(language, [result for result in results if result.get('language') == language])
    _print_right('all', results)
    if len(results) < len(recordings):
        print(f'{len(recordings) - len(results)} more without the right answer')
    return results


def _print_right(name: str, results: list[dict]) -> None:
    print(f"{name}: {sum(result['is_right'] for result in results)} of {len(results)} are right")
