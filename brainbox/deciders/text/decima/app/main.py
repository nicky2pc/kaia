from foundation_kaia.brainbox_utils import run_brainbox_app, ModelLoadingSupport, ModelInstallingSupport, SingleModelStorage
from model import DecimaModelSpec, DecimaInstaller
from service import DecimaService


if __name__ == '__main__':
    installer = DecimaInstaller()
    storage = SingleModelStorage(installer)
    service = DecimaService(storage)
    run_brainbox_app([
        service,
        ModelLoadingSupport(storage),
        ModelInstallingSupport[DecimaModelSpec](installer),
    ])
