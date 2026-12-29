import hashlib
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from chara.common import Chara


LANGUAGES = ('en', 'de', 'ru')
OPTION_NEGATIVES = 'option-negatives.json'  # see create_option_negatives


def default_ultimate_nlu_folder() -> Path:
    return Chara.Apis.content_folder/'nlu'/'ultimate-nlu'


@contextmanager
def short_run(run: Path):
    """A run of Chara that is deleted if it fails: it keeps the failed requests to the LLM, and would not repeat them"""
    Chara.start(run)
    try:
        yield
    except Exception:
        shutil.rmtree(run)
        raise


def read_negatives(folder: Path) -> list[str]:
    """The phrases of `folder`/negatives.txt that are not commands, see create_negatives; empty if there is no file"""
    path = folder/'negatives.txt'
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def read_option_negatives(folder: Path) -> list[dict]:
    """`text` and `language` of the phrases in `folder`/option-negatives.json, see create_option_negatives; empty if there is no file"""
    path = folder/OPTION_NEGATIVES
    return json.loads(path.read_text()) if path.is_file() else []


def training_folder(folder: Path) -> Path:
    """The Chara folder of the training on the current `folder`/dataset.json, `folder`/negatives.txt and `folder`/option-negatives.json"""
    negatives = [read_negatives(folder), read_option_negatives(folder)]
    content = (folder/'dataset.json').read_bytes() + json.dumps(negatives).encode('utf-8')
    fingerprint = hashlib.sha256(content).hexdigest()[:16]
    return folder/'$training'/fingerprint
