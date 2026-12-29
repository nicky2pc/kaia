from pathlib import Path
from typing import Iterable
from foundation_kaia.brainbox_utils import Installer
from ....framework import (
    RunConfiguration, SelfTestCase, BrainboxImageBuilder, IImageBuilder, DockerMarshallingController,
)
from .settings import DecimaSettings
from .app.model import DecimaInstaller


class DecimaController(DockerMarshallingController[DecimaSettings]):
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
        return RunConfiguration(publish_ports={port: 8080})

    def get_installer(self) -> Installer | None:
        return DecimaInstaller(self.resource_folder())

    def get_default_settings(self):
        return DecimaSettings()

    def create_api(self, base_url: str):
        from .api import DecimaApi
        return DecimaApi(base_url)

    def self_test_cases(self) -> Iterable[SelfTestCase]:
        from .api import Decima
        question = 'Does the user want this: "Turn on the light"?'
        for text, answer in (('Lights on!', 'yes'), ('Зажги свет, пожалуйста', 'yes'), ('Schalte das Licht aus', 'no')):
            yield SelfTestCase(
                Decima.new_task().decide(text, question, ['no', 'yes']),
                lambda result, api, tc, answer=answer: tc.assertGreater(result[answer], 0.9, str(result)),
            )
