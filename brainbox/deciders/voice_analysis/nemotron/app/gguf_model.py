import base64
from pathlib import Path
import numpy as np
from gguf import GGUFReader, dequantize
from sentencepiece import SentencePieceProcessor


def read_tokenizer(model_path: str | Path) -> SentencePieceProcessor:
    """The SentencePiece tokenizer of the model, embedded in its GGUF since the Hugging Face revision ea30d66"""
    field = GGUFReader(model_path).get_field('asr.tokenizer.spm_model')
    if field is None:
        raise ValueError(f'{model_path} has no tokenizer: it is an older GGUF, install the model again '
                         f'with download_model and its spec from NemotronSettings')
    return SentencePieceProcessor(model_proto=base64.b64decode(field.contents()))


def read_weights(model_path: str | Path, *prefixes: str) -> dict[str, np.ndarray]:
    """The tensors whose names begin with one of `prefixes`"""
    return {
        tensor.name: dequantize(tensor.data, tensor.tensor_type)
        for tensor in GGUFReader(model_path).tensors if tensor.name.startswith(prefixes)
    }
