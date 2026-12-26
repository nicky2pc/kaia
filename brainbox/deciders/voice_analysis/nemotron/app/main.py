import os

cores = max(1, len(os.sched_getaffinity(0)) - 1)
# The threads of the engine and of numpy wait for each other in a loop. When another program takes the core of one of them,
# a phrase is recognized for minutes, so one core is left free. These variables are read when the libraries are loaded
os.environ['OMP_THREAD_LIMIT'] = str(cores)  # the engine
os.environ['OPENBLAS_NUM_THREADS'] = str(min(4, cores))  # the search of the expected words is not faster with more

from foundation_kaia.brainbox_utils import run_brainbox_app, ModelLoadingSupport, ModelInstallingSupport, MultiModelStorage
from model import NemotronModelSpec, NemotronInstaller
from service import NemotronService


if __name__ == '__main__':
    installer = NemotronInstaller()
    storage = MultiModelStorage(installer, limit=2)  # NLUService uses two by turns
    service = NemotronService(storage)
    run_brainbox_app([
        service,
        ModelLoadingSupport(storage),
        ModelInstallingSupport[NemotronModelSpec](installer),
    ])
