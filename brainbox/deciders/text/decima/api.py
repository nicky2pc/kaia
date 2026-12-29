from foundation_kaia.brainbox_utils import IModelInstallingSupport, IModelLoadingSupport
from ....framework import DockerMarshallingApi, EntryPoint, TaskBuilder
from .settings import DecimaSettings, DecimaModels
from .controller import DecimaController
from .app.interface import IDecima
from .app.model import DecimaModelSpec


class DecimaApi(
    DockerMarshallingApi[DecimaSettings, DecimaController],
    IDecima,
    IModelLoadingSupport,
    IModelInstallingSupport[DecimaModelSpec],
):
    def __init__(self, base_url: str):
        super().__init__(base_url)


class DecimaTaskBuilder(
    TaskBuilder,
    IDecima,
    IModelLoadingSupport,
    IModelInstallingSupport[DecimaModelSpec],
):
    pass


class DecimaEntryPoint(EntryPoint[DecimaTaskBuilder]):
    def __init__(self):
        super().__init__()
        self.Api = DecimaApi
        self.Models = DecimaModels
        self.Settings = DecimaSettings
        self.Controller = DecimaController

Decima = DecimaEntryPoint()
