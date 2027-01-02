import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from lib.utils.video import video2frames


class VideoToFramesTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def extract(self, *values):
        frames = [(True, np.full((8, 8, 3), value, np.uint8)) for value in values]
        with patch.object(cv2, 'VideoCapture') as capture:
            cap = capture.return_value
            cap.read.side_effect = frames + [(False, None)]
            try:
                return video2frames('clip.mov', str(self.folder))
            finally:
                cap.release.assert_called_once()

    def contents(self):
        return {p.name: p.read_bytes() for p in self.folder.iterdir()}

    def test_shorter_rerun_preserves_previous_frames(self):
        self.extract(10, 20, 30)
        before = self.contents()
        with self.assertRaisesRegex(ValueError, 'extra JPEG'):
            self.extract(90, 100)
        self.assertEqual(self.contents(), before)

    def test_unrelated_jpeg_is_left_alone(self):
        (self.folder / 'cover.jpg').write_bytes(b'keep')
        with self.assertRaisesRegex(ValueError, 'extra JPEG'):
            self.extract(50)
        self.assertEqual(self.contents(), {'cover.jpg': b'keep'})

    def test_same_or_longer_rerun_replaces_frames_only(self):
        (self.folder / 'notes.txt').write_bytes(b'keep')
        self.extract(0)
        self.assertEqual(self.extract(50), 1)
        self.assertEqual(self.extract(100, 200), 2)
        self.assertEqual(set(self.contents()), {'notes.txt', '0000.jpg', '0001.jpg'})
        self.assertEqual((self.folder / 'notes.txt').read_bytes(), b'keep')
        for i, value in enumerate((100, 200)):
            frame = cv2.imread(str(self.folder / f'{i:04d}.jpg'))
            np.testing.assert_allclose(frame, value, atol=1)

    def test_empty_video_cannot_reuse_previous_frames(self):
        self.extract(10)
        before = self.contents()
        with self.assertRaisesRegex(ValueError, 'No frames decoded'):
            self.extract()
        self.assertEqual(self.contents(), before)

    def test_failed_write_does_not_reuse_an_old_frame(self):
        self.extract(10)
        before = self.contents()
        with patch.object(cv2, 'imwrite', return_value=False):
            with self.assertRaisesRegex(OSError, '0000.jpg'):
                self.extract(90)
        self.assertEqual(self.contents(), before)
