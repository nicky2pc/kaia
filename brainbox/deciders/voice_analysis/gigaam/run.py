from brainbox.deciders import GigaAM
from brainbox.utils.compatibility import *

if __name__ == '__main__':
    controller = GigaAM.Controller()
    #resolve_dependencies(controller)
    controller.install()
    controller.self_test()
