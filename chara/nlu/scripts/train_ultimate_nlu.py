import json
from dataclasses import dataclass
from pathlib import Path
from chara.common import Chara
from chara.nlu.nlu_training import NluTrainingPipeline, NluTrainingReport, negative_texts
from chara.nlu.ner_training import NerTrainingPipeline, NerTrainingReport
from .common import default_ultimate_nlu_folder, training_folder, read_negatives, read_option_negatives


@dataclass
class UltimateNluReport:
    nlu: NluTrainingReport
    ner: NerTrainingReport

    def __str__(self):
        return f'{self.nlu}\n{self.ner}'


def _train(dataset: list[dict], negatives: list[str], option_negatives: list[dict]) -> UltimateNluReport:
    nlu_report = Chara.call(NluTrainingPipeline())(dataset, negatives, option_negatives)
    ner_report = Chara.call(NerTrainingPipeline())(dataset, negative_texts(dataset, negatives, option_negatives), negatives)
    return UltimateNluReport(nlu_report, ner_report)


def train_ultimate_nlu(folder: Path | None = None) -> UltimateNluReport:
    """
    Trains on the BrainBox everything NLUService needs from `folder`/dataset.json: KenLM, the Chroma intent index
    and the slots adapter, which only deploy_ultimate_nlu puts into LlamaLoraServer. Both Chroma and the slots adapter learn from
    `folder`/negatives.txt and `folder`/option-negatives.json which phrases are not commands. The cache and the artifacts are in
    `folder`/$training/<hash of the dataset and the negatives>, so a failed run continues, and a new dataset is trained anew.
    """
    if folder is None:
        folder = default_ultimate_nlu_folder()
    dataset = json.loads((folder/'dataset.json').read_text())
    Chara.start(training_folder(folder))
    return Chara.call(_train)(dataset, read_negatives(folder), read_option_negatives(folder))
