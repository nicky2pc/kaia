from foundation_kaia.brainbox_utils import run_brainbox_app, ModelLoadingSupport, ModelInstallingSupport, SingleModelStorage
from model import GigaAMModelSpec, GigaAMInstaller
from service import GigaAMService


if __name__ == '__main__':
    installer = GigaAMInstaller()
    storage = SingleModelStorage(installer)
    service = GigaAMService(storage)
    run_brainbox_app([
        service,
        ModelLoadingSupport(storage),
        ModelInstallingSupport[GigaAMModelSpec](installer),
    ])
