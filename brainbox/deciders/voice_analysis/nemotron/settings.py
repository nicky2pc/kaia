from dataclasses import dataclass
from enum import Enum
from .app.model import NemotronModelSpec


class NemotronModels(str, Enum):
    multilingual = 'multilingual'
    # Hears only whole recordings, not streams, but makes fewer mistakes
    offline = 'offline'


@dataclass
class NemotronSettings:
    models_to_install = {
        NemotronModels.multilingual: NemotronModelSpec(
            # Revision ea30d66 embeds the SentencePiece tokenizer, its weights are those of revision 1c8deae
            url='https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/'
                'ea30d66debe3740a08b573244286791d423d6b3e/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf',
            filename='nemotron-3.5-asr-streaming-0.6b.q8_0.gguf',
            size=742090464,
            sha256='3fc991d3badad7277c11030a7519832cddaf2057aafed6d4b25147e953a070b1',
            rnnt_right_context=1,
        ),
        NemotronModels.offline: NemotronModelSpec(
            # nvidia/nemotron-labs-unified-asr-0.6b. NVIDIA has no GGUF of it, so this one, for transcribe.cpp, is converted
            # after the download, see app/transcribe_cpp.py
            url='https://huggingface.co/handy-computer/nemotron-labs-unified-asr-0.6b-gguf/resolve/'
                'b4e9896606dea32ab54d35ad8751e54864fb1af2/nemotron-labs-unified-asr-0.6b-Q8_0.gguf',
            filename='nemotron-labs-unified-asr-0.6b-Q8_0.gguf',
            size=740361088,
            sha256='53af479a0b724cf53a4c60931bac1808f5cee6d3c0fe52bbd29a310ad8fd662c',
        ),
    }
