from brainbox.deciders import Decima
from brainbox.utils.compatibility import *

if __name__ == '__main__':
    controller = Decima.Controller()
    #resolve_dependencies(controller)
    controller.install()
    controller.self_test()
