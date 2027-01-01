"""Export the demo's 24 SMPL joints before trajectory filtering and floor adjustment.

For each hps/hps_track_*.npy, write joints/hps_track_*.npz with:
  frame            (T,)           zero-based video frame IDs, gaps preserved
  joints_world     (T, 24, 3)     joint positions in the reconstructed world
  rotations_world  (T, 24, 3, 3)  joint-to-world matrices acting on column vectors
  parents          (24,)          SMPL parent indices, -1 for the pelvis

Only load trusted demo outputs. The input .npy dictionaries use pickle.
"""
import argparse
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def world_joints(track, camera, smpl, batch_size=128):
    frame = torch.as_tensor(track['frame'])
    pose = torch.as_tensor(track['pred_rotmat'], dtype=torch.float32)
    shape = torch.as_tensor(track['pred_shape'], dtype=torch.float32)
    trans = torch.as_tensor(track['pred_trans'], dtype=torch.float32)
    cam_r = torch.as_tensor(camera['world_cam_R'], dtype=torch.float32)
    cam_t = torch.as_tensor(camera['world_cam_T'], dtype=torch.float32)
    if frame.ndim != 1 or not frame.numel() or frame.dtype not in (torch.int32, torch.int64):
        raise ValueError('Expected a nonempty vector of integer frame IDs')
    if cam_r.shape != (len(cam_t), 3, 3) or cam_t.shape != (len(cam_r), 3):
        raise ValueError('Inconsistent camera rotations and translations')
    if frame.min() < 0 or frame.max() >= len(cam_r):
        raise ValueError('Track frame outside the camera sequence')
    n = len(frame)
    if (pose.shape != (n, 24, 3, 3) or shape.shape != (n, 10)
            or trans.shape not in ((n, 1, 3), (n, 3))):
        raise ValueError('Expected one SMPL pose, shape and translation per frame')

    # As in visualize_tram, average shape over the entire track, even across gaps.
    betas = shape.mean(dim=0, keepdim=True)
    joints = pose.new_empty(n, 24, 3)
    rotations = torch.empty_like(pose)
    parents = smpl.parents.tolist()
    for start in range(0, n, batch_size):
        batch = slice(start, start + batch_size)
        ids = frame[batch]
        local = pose[batch]
        pred = smpl(global_orient=local[:, :1], body_pose=local[:, 1:],
                    betas=betas.expand(len(ids), -1), transl=trans[batch].reshape(-1, 3),
                    pose2rot=False, return_verts=False)
        joints[batch] = pred.joints[:, :24] @ cam_r[ids].mT + cam_t[ids, None]
        # Only the root pose is camera-relative. Other rotations are parent-relative.
        rotations[batch, 0] = cam_r[ids] @ local[:, 0]
        for joint, parent in enumerate(parents[1:], 1):
            rotations[batch, joint] = rotations[batch, parent] @ local[:, joint]

    return dict(frame=frame.numpy(), joints_world=joints.numpy(),
                rotations_world=rotations.numpy(), parents=smpl.parents.numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sequence', type=Path, help='Demo result directory, e.g. results/example_video')
    seq = parser.parse_args().sequence
    paths = sorted((seq / 'hps').glob('hps_track_*.npy'))
    if not paths:
        parser.error(f'No demo tracks in {seq / "hps"}')

    from smplx import SMPL
    smpl = SMPL('data/smpl', gender='neutral')
    camera = np.load(seq / 'camera.npy', allow_pickle=True).item()
    output = seq / 'joints'
    output.mkdir(exist_ok=True)
    for path in paths:
        track = np.load(path, allow_pickle=True).item()
        result = world_joints(track, camera, smpl)
        np.savez(output / (path.stem + '.npz'), **result)


if __name__ == '__main__':
    main()
