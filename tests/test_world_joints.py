import unittest
from types import SimpleNamespace

import numpy as np
import torch

from scripts.export_world_joints import world_joints


class WorldJointsTest(unittest.TestCase):
    def test_gaps_rotations_and_track_mean(self):
        eye = torch.eye(3)
        turn = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        tilt = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        camera = dict(world_cam_R=torch.stack([eye, turn, eye, tilt]),
                      world_cam_T=torch.arange(12).reshape(4, 3))
        pose = eye.repeat(2, 24, 1, 1)
        pose[:, 0] = tilt
        pose[:, 1] = turn
        track = dict(frame=torch.tensor([1, 3]), pred_rotmat=pose,
                     pred_shape=torch.arange(2.)[:, None].repeat(1, 10),
                     pred_trans=torch.tensor([[[1., 0., 0.]], [[0., 1., 0.]]]))

        def model(betas, transl, **kwargs):
            torch.testing.assert_close(betas, torch.full((1, 10), 0.5))
            return SimpleNamespace(joints=transl[:, None].expand(-1, 25, -1))

        model.parents = torch.tensor([-1, 0, 1] + [0] * 21)
        result = world_joints(track, camera, model, batch_size=1)
        np.testing.assert_array_equal(result['frame'], [1, 3])
        np.testing.assert_array_equal(result['joints_world'][:, 0], [[3, 5, 5], [9, 10, 12]])
        np.testing.assert_array_equal(result['rotations_world'][0, 2], turn @ tilt @ turn)
        np.testing.assert_array_equal(result['rotations_world'][0, 3], turn @ tilt)
        np.testing.assert_array_equal(result['rotations_world'][1, 0], tilt @ tilt)

        track['frame'][0] = -1
        with self.assertRaisesRegex(ValueError, 'outside'):
            world_joints(track, camera, model)
