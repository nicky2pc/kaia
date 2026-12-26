from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch
import yaml
from brainbox.deciders import Nemotron
from brainbox.deciders.voice_analysis.nemotron.app.model import NemotronInstaller, NemotronModelSpec
from foundation_kaia.misc import Loc


class NemotronInstallerTestCase(TestCase):
    def test_model_without_the_tokenizer_is_installed_again(self):
        # As it was written before the revision with the tokenizer
        spec = dict(url='url', filename='model.gguf', size=4, sha256='sha256', rnnt_right_context=1)
        with Loc.create_test_folder() as folder:
            installer = NemotronInstaller(folder)
            installer.installation_file.write_text(yaml.safe_dump(dict(multilingual=spec)))
            self.assertFalse(installer.is_model_installed('offline'))
            self.assertFalse(installer.is_model_installed('multilingual'))
            path = folder/'models'/'model.gguf'
            path.parent.mkdir()
            for content, is_installed in ((b'GGUF', False), (b'GGUF asr.tokenizer.spm_model', True)):
                path.write_bytes(content)
                self.assertEqual(is_installed, installer.is_model_installed(Nemotron.Models.multilingual))

    def test_file_that_cannot_be_converted_is_kept(self):
        content = b'GGUF for transcribe.cpp'
        spec = NemotronModelSpec('', 'model.gguf', len(content), sha256(content).hexdigest())
        with Loc.create_test_folder() as folder, patch.object(NemotronInstaller, '_convert', side_effect=ValueError('not converted')):
            path = folder/'models'/'model.gguf'
            path.parent.mkdir()
            path.write_bytes(content)
            with self.assertRaisesRegex(ValueError, 'not converted'):
                NemotronInstaller(folder)._execute_model_downloading('mine', spec)
            self.assertTrue(path.is_file())
