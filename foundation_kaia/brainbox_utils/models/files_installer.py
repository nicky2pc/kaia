import hashlib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Generic
from ..training import download_file
from .installer import Installer, TModelSpec


@dataclass
class ModelFile:
    url: str
    sha256: str


class FilesInstaller(Installer[TModelSpec], Generic[TModelSpec]):
    """For the models of several files: each field of the specification is a ModelFile, and it is saved under the name of the field"""
    def _model_folder(self, model: str) -> Path:
        return self.resources_folder / 'models' / model

    def _execute_model_downloading(self, model: str, model_spec: TModelSpec):
        for field in fields(model_spec):
            file, path = getattr(model_spec, field.name), self._model_folder(model) / field.name
            if path.is_file() and _sha256(path) != file.sha256:
                path.unlink()  # the download was interrupted, and download_file would keep it
            download_file(file.url, path)
            if _sha256(path) != file.sha256:
                raise ValueError(f'{file.url} is not downloaded completely, or it is another file')


def _sha256(path: Path) -> str:
    result = hashlib.sha256()
    with open(path, 'rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()
