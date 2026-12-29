from dataclasses import dataclass
from foundation_kaia.brainbox_utils import FilesInstaller, ModelFile


@dataclass
class GigaAMModelSpec:
    """The parts of an RNNT model in ONNX, and its SentencePiece tokenizer"""
    encoder: ModelFile
    decoder: ModelFile
    joint: ModelFile
    tokenizer: ModelFile


class GigaAMInstaller(FilesInstaller[GigaAMModelSpec]):
    def _execute_model_loading(self, model: str, model_spec: GigaAMModelSpec):
        from recognizer import GigaAMRecognizer
        return GigaAMRecognizer(self._model_folder(model))
