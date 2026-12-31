import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


class MaxHumansTest(unittest.TestCase):
    def test_only_saved_tracks_consume_the_limit(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'estimate_humans.py'
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        folder = Path('results/clip')
        folder.mkdir(parents=True)
        np.save(folder / 'camera.npy', dict(img_focal=1000, img_center=[320, 240]))
        detection = dict(frame=0, det=True, det_box=np.zeros((1, 4)))
        tracks = {i: [detection] * (20 - i) for i in range(4)}
        np.save(folder / 'tracks.npy', tracks)

        # No usable chunk for the first track, then two successful fits.
        models = Mock()
        model = models.get_hmr_vimo.return_value
        model.inference.side_effect = [None, {'id': 1}, {'id': 2}]
        modules = {'lib.models': models, 'lib.pipeline': Mock()}
        args = [str(script), '--video', 'clip.mp4', '--max_humans', '2']
        with patch.object(sys, 'path', sys.path.copy()):
            with patch.dict(sys.modules, modules), patch.object(sys, 'argv', args):
                runpy.run_path(str(script))

        self.assertEqual(model.inference.call_count, 3)
        outputs = sorted(p.name for p in (folder / 'hps').glob('*.npy'))
        self.assertEqual(outputs, ['hps_track_1.npy', 'hps_track_2.npy'])
