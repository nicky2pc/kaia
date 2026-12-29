from foundation_kaia.brainbox_utils import IModelInstallingSupport, IModelLoadingSupport
from ....framework import DockerMarshallingApi, EntryPoint, TaskBuilder
from .settings import GigaAMSettings, GigaAMModels
from .controller import GigaAMController
from .app.interface import IGigaAM
from .app.model import GigaAMModelSpec


class GigaAMApi(
    DockerMarshallingApi[GigaAMSettings, GigaAMController],
    IGigaAM,
    IModelLoadingSupport,
    IModelInstallingSupport[GigaAMModelSpec],
):
    def __init__(self, base_url: str):
        super().__init__(base_url)


class GigaAMTaskBuilder(
    TaskBuilder,
    IGigaAM,
    IModelLoadingSupport,
    IModelInstallingSupport[GigaAMModelSpec],
):
    pass


class GigaAMEntryPoint(EntryPoint[GigaAMTaskBuilder]):
    def __init__(self):
        super().__init__()
        self.Api = GigaAMApi
        self.Models = GigaAMModels
        self.Settings = GigaAMSettings
        self.Controller = GigaAMController

GigaAM = GigaAMEntryPoint()
