from dataclasses import dataclass
from enum import Enum
from foundation_kaia.brainbox_utils import ModelFile
from .app.model import GigaAMModelSpec


class GigaAMModels(str, Enum):
    multilingual = 'multilingual'


# https://huggingface.co/ai-sage/GigaAM-Multilingual-v2 and its conversion to ONNX, both under the MIT license.
# The model has two heads, `e2e` is the one that writes capitals, punctuation and digits
MODEL = 'https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/resolve/c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36'
ONNX = 'https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx/resolve/39b9977f675ece233cb98c6a6aad03262bc47165'


@dataclass
class GigaAMSettings:
    models_to_install = {
        GigaAMModels.multilingual: GigaAMModelSpec(
            encoder=ModelFile(
                f'{ONNX}/multilingual_v2_rnnt_encoder.int8.onnx',
                'dc27136594f12c6584ce9f71e24a09c915056586fb4fdcf124044fd237e3b5cf',
            ),
            decoder=ModelFile(
                f'{ONNX}/multilingual_v2_rnnt_e2e_decoder.onnx',
                'd0fc5ba7da7ca46cf844c69efd1c1a3a2b5e41ff36fa24cf46b099871294f34c',
            ),
            joint=ModelFile(
                f'{ONNX}/multilingual_v2_rnnt_e2e_joint.onnx',
                '0efae86c281d7211912a8c5fd56af6a02fbddb0d2e0ec1566adc406bfd81216b',
            ),
            tokenizer=ModelFile(
                f'{MODEL}/e2e_tokenizer.model',
                '3b049685e51a893350452f31613b47f4bd7640857f53facdf32266de82df3c0a',
            ),
        ),
    }
