from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

# Import the CPU estimator without initializing DROID-SLAM via lib.camera.
path = Path(__file__).resolve().parents[1] / "lib/camera/est_scale.py"
spec = spec_from_file_location("est_scale", path)
est_scale = module_from_spec(spec)
spec.loader.exec_module(est_scale)
est_scale_hybrid = est_scale.est_scale_hybrid


class TestScale(TestCase):
    def test_ignore_invalid_and_masked_correspondences(self):
        slam = np.array([[1., 2., np.nan, 0.], [-1., np.inf, 2., 3.]], dtype=np.float32)
        predicted = np.array([[2., 4., 3., 2.], [1., 2., np.inf, 1.]], dtype=np.float32)
        mask = np.zeros_like(slam)
        mask[1, 3] = 1.
        with np.errstate(divide="raise", invalid="raise"):
            self.assertAlmostEqual(est_scale_hybrid(slam, predicted, msk=mask), 2.)

    def test_no_valid_depth(self):
        depth = np.ones((2, 2), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "depth"):
            est_scale_hybrid(depth, depth, msk=depth)

    def test_unusable_fit(self):
        depth = np.ones((2, 2), dtype=np.float32)
        with patch.object(est_scale, "minimize") as optimize:
            for value in (np.nan, np.inf, 0., -1.):
                optimize.return_value.x = torch.tensor([value])
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "scale"):
                    est_scale_hybrid(depth, depth)

    def test_metric_scale(self):
        depth = np.array([[1., 1.5], [2., 3.]], dtype=np.float32)
        self.assertAlmostEqual(est_scale_hybrid(depth, depth * 1.5), 1.5)

    def test_far_threshold_above_default(self):
        slam = np.array([[6., 6.5, 7.]], dtype=np.float32)
        self.assertAlmostEqual(est_scale_hybrid(slam, 2 * slam, far_thresh=15), 2.)
        with self.assertRaisesRegex(ValueError, "depth"):
            est_scale_hybrid(slam, 2 * slam, far_thresh=10)

    def test_far_samples_do_not_bias_initial_scale(self):
        slam = np.array([[1., 2., 1., 1., 1.]], dtype=np.float32)
        predicted = np.array([[2., 4., 5., 8., 9.]], dtype=np.float32)
        self.assertAlmostEqual(est_scale_hybrid(slam, predicted, far_thresh=5), 2.)
