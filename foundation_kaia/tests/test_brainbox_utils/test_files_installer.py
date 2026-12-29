import hashlib
from dataclasses import dataclass
from unittest import TestCase
from unittest.mock import Mock, patch
from foundation_kaia.brainbox_utils import FilesInstaller, ModelFile
from foundation_kaia.misc import Loc


@dataclass
class Spec:
    encoder: ModelFile


class FilesInstallerTestCase(TestCase):
    def test_interrupted_download_is_repeated(self):
        spec = Spec(ModelFile('https://host/file', hashlib.sha256(b'content').hexdigest()))
        with Loc.create_test_folder() as folder:
            installer = FilesInstaller(folder)
            installer.install_service()
            for content in (b'cont', b'content'):
                response = Mock(headers={'Content-Length': len(content)}, iter_content=lambda chunk_size: [content])
                with patch('requests.head', return_value=response), patch('requests.get', return_value=response):
                    if content == b'cont':
                        with self.assertRaisesRegex(ValueError, 'https://host/file is not downloaded completely'):
                            installer.download_model('model', spec)
                        self.assertFalse(installer.is_model_installed('model'))
                    else:
                        installer.download_model('model', spec)
            self.assertTrue(installer.is_model_installed('model'))
            self.assertEqual(b'content', (folder/'models'/'model'/'encoder').read_bytes())
