from dataclasses import dataclass
from enum import Enum
from foundation_kaia.brainbox_utils import ModelFile
from .app.model import DecimaModelSpec


class DecimaModels(str, Enum):
    base = 'base'


# https://huggingface.co/amyrmahdy/decima-base, under the Apache 2.0 license
ONNX = 'https://huggingface.co/amyrmahdy/decima-base/resolve/c0f3e31be4bce508d60c929b03d22094564aa3fe/onnx/int8'


@dataclass
class DecimaSettings:
    models_to_install = {
        DecimaModels.base: DecimaModelSpec(
            encoder=ModelFile(
                f'{ONNX}/encoder.onnx',
                '2cc99fa53555ecddb42c5cedc933cfeedb448bee89dd2d7868525fea1d25b3b9',
            ),
            scorer=ModelFile(
                f'{ONNX}/scorer.onnx',
                '98b64990f7f8c0a758f74ccefe15aa91a6afb4e1d037156d7e662c82779c43a4',
            ),
            tokenizer=ModelFile(
                f'{ONNX}/tokenizer/tokenizer.json',
                'd941237f7b665542273cd22102ae14fdacf54d3aaf0bd45da55022c46b4cc006',
            ),
            config=ModelFile(
                f'{ONNX}/decima.json',
                'c3a85d0f1ace2324e6c63e99648278bcbe6076f1a1f79bc503e1282fa0879efb',
            ),
        ),
    }
