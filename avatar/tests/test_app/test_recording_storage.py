import os
from unittest import TestCase
from avatar.app.recording_storage import RecordingStorage
from foundation_kaia.misc import Loc


class RecordingStorageTestCase(TestCase):
    def test_abandoned_recording(self):
        with Loc.create_test_folder() as folder:
            storage = RecordingStorage(folder)
            for name in ('abandoned.wav', 'finished.wav', 'other_page.wav'):
                storage.begin_writing(name)
                storage.append(name, b'sound')
            storage.commit('finished.wav')
            for name in ('abandoned.wav', 'finished.wav'):
                os.utime(folder / name, (0, 0))
            abandoned = iter(storage.read('abandoned.wav'))
            self.assertEqual(b'sound', next(abandoned))

            storage.begin_writing('next.wav')
            with self.assertRaises(IOError):
                next(abandoned)
            self.assertEqual(
                {'finished.wav', 'other_page.wav', 'next.wav'},
                {path.name for path in folder.iterdir() if path.suffix == '.wav'},
            )
            storage.append('other_page.wav', b' goes on')
            storage.commit('other_page.wav')
            self.assertEqual(b'sound goes on', b''.join(storage.read('other_page.wav')))
            storage.begin_writing('one_more.wav')
