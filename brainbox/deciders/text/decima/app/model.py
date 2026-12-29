from dataclasses import dataclass
from foundation_kaia.brainbox_utils import FilesInstaller, ModelFile


@dataclass
class DecimaModelSpec:
    """The parts of the model in ONNX, its tokenizer, and the limits and the temperature it was trained with"""
    encoder: ModelFile
    scorer: ModelFile
    tokenizer: ModelFile
    config: ModelFile


class DecimaInstaller(FilesInstaller[DecimaModelSpec]):
    def _execute_model_loading(self, model: str, model_spec: DecimaModelSpec):
        from decider import DecimaDecider
        return DecimaDecider(self._model_folder(model))
