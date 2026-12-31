from typing import Iterable
from pathlib import Path

from ....framework import (
    RunConfiguration, SelfTestCase, BrainboxImageBuilder, IImageBuilder,
    DockerMarshallingController,
)
from .settings import ChromaSettings
from .app.model import ChromaInstaller


class ChromaController(DockerMarshallingController[ChromaSettings]):
    def get_image_builder(self) -> IImageBuilder | None:
        return BrainboxImageBuilder(
            Path(__file__).parent,
            '3.11.11',
            allow_arm64=True,
            dependencies=(
                BrainboxImageBuilder.RequirementsLockTxt(),
                BrainboxImageBuilder.KaiaFoundationDependencies(),
            ),
        )

    def get_installer(self):
        return ChromaInstaller(self.resource_folder())

    def get_service_run_configuration(self, port: int, parameter: str | None) -> RunConfiguration:
        if parameter is not None:
            raise ValueError(f"`parameter` must be None for {self.get_name()}")
        return RunConfiguration(
            publish_ports={port: 8080},
            mount_resource_folders={
                'chroma': '/chroma',
                'models': '/home/app/fastembed_cache',
            },
        )

    def get_default_settings(self):
        return ChromaSettings()

    def create_api(self, base_url: str):
        from .api import ChromaApi
        return ChromaApi(base_url)

    def self_test_cases(self) -> Iterable[SelfTestCase]:
        from .api import Chroma
        utterances = [
            {'text': 'set timer for 5 minutes', 'intent': 'set_timer', 'language': 'en'},
            {'text': 'cancel the timer please', 'intent': 'cancel_timer', 'language': 'en'},
            {'text': 'how much time is left', 'intent': 'time_left', 'language': 'en'},
        ]
        yield SelfTestCase(Chroma.new_task().train(utterances), None)
        yield SelfTestCase(
            Chroma.new_task().find_neighbors('please set a timer for 5 minutes', k=1),
            lambda result, api, tc: tc.assertEqual('set_timer', result[0]['intent']),
        )
        # A new training of the collection is a new training of the classifier
        for known in ([*utterances[:2], {'text': 'my old timer is broken', 'intent': 'none', 'language': 'en'}], utterances):
            yield SelfTestCase(Chroma.new_task().train(known), None)
            yield SelfTestCase(
                Chroma.new_task().classify(['would you set the timer for 7 minutes', 'cancel my timer']),
                lambda result, api, tc, known=known: tc.assertEqual(
                    [('set_timer', {u['intent'] for u in known}), ('cancel_timer', {u['intent'] for u in known})],
                    [(max(scores, key=scores.get), set(scores)) for scores in result],
                ),
            )
        yield SelfTestCase(
            Chroma.new_task().classify([utterances[0]['text'], 'nothing similar'], by_nearest=True),
            lambda result, api, tc: tc.assertTrue(
                result[0]['set_timer'] > 0.999 and max(result[0]['cancel_timer'], *result[1].values()) < 0.5, str(result)
            ),
        )
        yield SelfTestCase(
            Chroma.new_task().familiarity([utterances[0]['text'], 'сет зе таймер']),
            lambda result, api, tc: tc.assertEqual([1, 0], result),
        )
        yield SelfTestCase(
            Chroma.new_task().export_collection(),
            lambda result, api, tc: tc.assertEqual([u['text'] for u in utterances], [r['text'] for r in result]),
        )
        yield SelfTestCase(
            Chroma.new_task().import_collection([
                {'text': 'turn on the light', 'intent': 'light_on', 'language': 'en', 'embedding': [1.0] + [0.0]*383},
            ], collection_name='import_self_test'),
            None,
        )
        yield SelfTestCase(
            Chroma.new_task().export_collection(collection_name='import_self_test'),
            lambda result, api, tc: tc.assertEqual('light_on', result[0]['intent']),
        )
        yield SelfTestCase(
            Chroma.new_task().get_vector('hello world'),
            lambda result, api, tc: tc.assertEqual(384, len(result)),
        )
