from pathlib import Path
from typing import Iterable
from foundation_kaia.brainbox_utils import Installer
from ....framework import (
    File, RunConfiguration, SelfTestCase, BrainboxImageBuilder, IImageBuilder, DockerMarshallingController,
)
from .settings import GigaAMSettings
from .app.model import GigaAMInstaller


class GigaAMController(DockerMarshallingController[GigaAMSettings]):
    def get_image_builder(self) -> IImageBuilder | None:
        return BrainboxImageBuilder(
            Path(__file__).parent,
            '3.11.11',
            allow_arm64=True,
            dependencies=(
                BrainboxImageBuilder.RequirementsLockTxt(),
                BrainboxImageBuilder.KaiaFoundationDependencies()
            )
        )

    def get_service_run_configuration(self, port: int, parameter: str | None) -> RunConfiguration:
        if parameter is not None:
            raise ValueError(f"`parameter` must be None for {self.get_name()}")
        return RunConfiguration(
            publish_ports={port: 8080},
            # The matrices of the search are small: more threads only wait for each other
            set_env_variables={'OPENBLAS_NUM_THREADS': '1'},
        )

    def get_installer(self) -> Installer | None:
        return GigaAMInstaller(self.resource_folder())

    def get_default_settings(self):
        return GigaAMSettings()

    def get_loading_time_in_seconds(self) -> int:
        return 30

    def create_api(self, base_url: str):
        from .api import GigaAMApi
        return GigaAMApi(base_url)

    def self_test_cases(self) -> Iterable[SelfTestCase]:
        from .api import GigaAM
        english, german = (File.read(Path(__file__).parent / 'files' / name) for name in ('timer_en.wav', 'timer_de.wav'))

        def check_text(result, api, tc):
            tc.assertEqual('Set the timer for 5 minutes.', result[0]['text'])
            tc.assertEqual([], result[0]['found'])
        yield SelfTestCase(GigaAM.new_task().transcribe(english), check_text)

        def check_languages(result, api, tc):
            tc.assertEqual('Stelle den Timer auf 5 Minuten.', result[0]['text'])
            tc.assertAlmostEqual(1, sum(heard['probability'] for heard in result))
        yield SelfTestCase(GigaAM.new_task().transcribe(german, ['en', 'de', 'ru']), check_languages)

        def check_word(result, api, tc):
            (found,) = result[0]['found']
            tc.assertEqual(('Таймер', None, 'Set the', 'timer', 'for 5 minutes'), _what_is_found(found))
        yield SelfTestCase(GigaAM.new_task().transcribe(english, ['en'], ['Таймер', 'Berlin']), check_word)

        def check_phrase(result, api, tc):
            tc.assertEqual(('5 minutes', 'Set a timer for *', 'Set the timer for', '5 minutes', ''), _what_is_found(result[0]['found'][0]))
        phrases = {'Set a timer for *': ['5 minutes', '6 minutes'], 'Good night': []}
        yield SelfTestCase(GigaAM.new_task().transcribe(english, ['en'], expected_phrases=phrases), check_phrase)

        chunks = [german.content[i:i + 9600] for i in range(0, len(german.content), 9600)]
        yield SelfTestCase(GigaAM.new_task().transcribe_stream(chunks, ['en', 'de', 'ru']), check_languages)


def _what_is_found(found: dict) -> tuple:
    return tuple(found[key] for key in ('word', 'phrase', 'before', 'heard', 'after'))
