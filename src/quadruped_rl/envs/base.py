"""QuadrupedEnv: the batched environment every algorithm talks to.

A thin layer over mjlab's ManagerBasedRlEnv (thousands of robots stepped in parallel on
the GPU). Build one with ``envs.builder.make_env``.

    obs, info = env.reset()              # obs = {"actor": [N, d_a], "critic": [N, d_c]}
    obs, reward, terminated, truncated, info = env.step(actions)   # actions [N, 12]

``terminated`` marks failures (falls); ``truncated`` marks time-outs, where the
critic should bootstrap because the robot didn't fail. Environments reset themselves
when either is set.
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv

# mjlab's quaternion helpers (mjlab/utils/lab_api/math.py) are @torch.jit.script functions.
# TorchScript's TensorExpr fuser now and then fails to compile them for a new reset batch
# size ("MALFORMED INPUT: Unhandled node kind (in computeValue): aten::mul"), which killed
# an O4_v8soft gauntlet and the R1 training run on 12-09. With the fuser off, they run as
# ordinary torch ops; the cost is negligible (they only run on resets).
torch._C._jit_set_texpr_fuser_enabled(False)

CLIPPED_FRACTION_KEY = "Train/clipped_fraction"


def clipped_fraction(reward: torch.Tensor) -> torch.Tensor:
    """Share of environments whose total reward this step is below 0, so clip_reward_at_zero
    turns it into 0. Averaged over an iteration's steps it is the share of clipped env steps:
    near 1 means the return is stuck at 0 and the policy gets no learning signal."""
    return (reward < 0.0).float().mean()


class QuadrupedEnv(ManagerBasedRlEnv):
    def __init__(self, cfg, device: str, clip_reward_at_zero: bool = False, render_mode=None):
        super().__init__(cfg, device=device, render_mode=render_mode)
        self.clip_reward_at_zero = clip_reward_at_zero

    def step(self, action: torch.Tensor):
        obs, reward, terminated, truncated, extras = super().step(action)
        if self.clip_reward_at_zero:
            # logged per step; the trainers average extras["log"] over the iteration
            extras.setdefault("log", {})[CLIPPED_FRACTION_KEY] = clipped_fraction(reward)
            reward = torch.clamp(reward, min=0.0)
        return obs, reward, terminated, truncated, extras
