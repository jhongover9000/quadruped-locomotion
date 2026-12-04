"""What the AMP discriminator sees of one robot state, from a clip frame or the simulator.

Both sides go through ``amp_features``, so clip and simulator features cannot drift
apart. The features leave out the absolute position and heading (a style is the same
wherever the robot walks and whichever way it faces):

    joint_pos       q                       [J]  rad
    joint_vel       qd                      [J]  rad/s
    base_lin_vel    v_b = R^T v_w           [3]  trunk origin velocity, base frame
    base_ang_vel    w_b = R^T w_w           [3]  base frame
    gravity         g_b = R^T [0, 0, -1]    [3]  tilt
    base_height     z                       [1]  m, above the environment's origin

so 2 J + 10 numbers (34 for a 12-joint robot). Clips are recorded on flat ground; on
generated rough terrain the height is measured from the environment's origin, which is
only approximately the ground under the robot, so it is wrong by the terrain height on
slopes, stairs and blocks.

``amp.base_height`` (configs/algorithms/amp.yaml) chooses the last feature:
``origin`` keeps it as above; ``none`` leaves it out (2 J + 9 numbers), for rough terrain,
where the task reward keeps the base height in a band instead.
"""

from __future__ import annotations

import numpy as np
import torch

BASE_HEIGHT_MODES = ("origin", "none")


def check_base_height(mode: str) -> str:
    if mode not in BASE_HEIGHT_MODES:
        raise ValueError(f"amp.base_height must be one of {list(BASE_HEIGHT_MODES)}, got {mode!r}")
    return mode


def feature_dim(num_joints: int, base_height: str = "origin") -> int:
    return 2 * num_joints + (10 if check_base_height(base_height) == "origin" else 9)


def quat_rotate_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """R(q)^T v for unit quaternions q = (w, x, y, z) [..., 4] and vectors [..., 3]."""
    w, xyz = quat[..., :1], quat[..., 1:]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec - w * t + torch.cross(xyz, t, dim=-1)


def amp_features(joint_pos: torch.Tensor, joint_vel: torch.Tensor, base_quat_w: torch.Tensor,
                 base_lin_vel_w: torch.Tensor, base_ang_vel_w: torch.Tensor,
                 base_height: torch.Tensor | None) -> torch.Tensor:
    """[..., J], [..., J], [..., 4] (wxyz), [..., 3], [..., 3], [...] -> [..., 2 J + 10];
    with ``base_height=None`` the height is left out: [..., 2 J + 9]."""
    gravity = torch.tensor([0.0, 0.0, -1.0], dtype=base_quat_w.dtype,
                           device=base_quat_w.device).expand_as(base_lin_vel_w)
    parts = [
        joint_pos,
        joint_vel,
        quat_rotate_inverse(base_quat_w, base_lin_vel_w),
        quat_rotate_inverse(base_quat_w, base_ang_vel_w),
        quat_rotate_inverse(base_quat_w, gravity),
    ]
    if base_height is not None:
        parts.append(base_height.unsqueeze(-1))
    return torch.cat(parts, dim=-1)


def clip_features(clip, root_body: str, base_height: str = "origin") -> torch.Tensor:
    """Features of every frame of a clip (motions/format.py), [T, feature_dim], float32."""
    i = clip.body_names.index(root_body)

    def t(x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x, dtype=np.float32))

    height = t(clip.body_pos_w[:, i, 2]) if check_base_height(base_height) == "origin" else None
    return amp_features(t(clip.joint_pos), t(clip.joint_vel), t(clip.body_quat_w[:, i]),
                        t(clip.body_lin_vel_w[:, i]), t(clip.body_ang_vel_w[:, i]), height)


def env_features(env, entity: str = "robot", base_height: str = "origin") -> torch.Tensor:
    """Features of every environment's current state, [N, feature_dim]."""
    data = env.scene[entity].data
    height = (data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
              if check_base_height(base_height) == "origin" else None)
    return amp_features(data.joint_pos, data.joint_vel, data.root_link_quat_w,
                        data.root_link_lin_vel_w, data.root_link_ang_vel_w, height)
