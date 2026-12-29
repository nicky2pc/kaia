from brainbox import BrainBox
from chara.common import Chara
from chara.nlu.testbed import TestbedIntents, evaluate_on_recordings, BRAINBOX_PORT


if __name__ == '__main__':
    evaluate_on_recordings(
        BrainBox.Api(f'http://127.0.0.1:{BRAINBOX_PORT}'),
        TestbedIntents.get_templates(),
        Chara.Apis.content_folder/'nlu_testbed'/'recordings'
    )
