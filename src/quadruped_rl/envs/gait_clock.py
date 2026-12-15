"""Gait clock for PPO (T1, 12-13, docs/specs/t1_clock_raibert.md): one phase per robot, a
pure function of its episode step counter, and what the clock-based rewards and the
``gait_clock`` observation derive from it.

Config (task key ``gait_clock``; one block read by the builder, the observation, the
rewards and the export):

    gait_clock:
      frequency: 2.0          # Hz
      duty: 0.5               # stance fraction
      offsets: {FR: 0.0, FL: 0.5, RR: 0.5, RL: 0.0}   # trot (mpc_baseline/core.py TROT_OFFSETS)
      kappa: 0.07             # smoothing of the desired contact

    phi    = frac(k * step_dt * frequency)        k = env.episode_length_buf (0 after a reset)
    p_i    = frac(phi + offset_i)                 leg i is in stance while p_i < duty
    C_i    = Phi(p/k)(1 - Phi((p - d)/k)) + Phi((p - 1)/k)(1 - Phi((p - 1 - d)/k))
             desired contact in [0, 1] (walk-these-ways), Phi the normal CDF, d duty, k kappa;
             1 for every foot while told to stand
    obs    = [sin(2 pi phi), cos(2 pi phi)]

No buffer: mjlab increments episode_length_buf before the rewards and zeroes it on reset
before the observations, so rewards see the pre-reset step and the observation after a reset
sees counter 0. The phase is computed in float64 (k * dt * f grows to ~40 in an episode), so
the deployment side's numpy twin (deploy/obs_builder.py gait_clock_obs, the same expression)
gives the same value.
"""

from __future__ import annotations

import math

import torch

CLOCK_LEGS = ("FR", "FL", "RR", "RL")     # the keys of gait_clock.offsets


def clock_config(block: dict | None) -> dict:
    """task.gait_clock checked and as plain floats: {"frequency", "duty", "offsets": {leg:
    offset}, "kappa"}. ValueError when it is missing or out of range."""
    if not block:
        raise ValueError("this task uses the gait clock (the gait_clock observation or a clock "
                         "reward) but has no task.gait_clock block")
    missing = {"frequency", "duty", "offsets", "kappa"} - set(block)
    if missing:
        raise ValueError(f"task.gait_clock: missing {sorted(missing)}")
    offsets = block["offsets"] or {}
    if set(offsets) != set(CLOCK_LEGS):
        raise ValueError(f"task.gait_clock.offsets: need exactly {list(CLOCK_LEGS)}, got "
                         f"{sorted(offsets)}")
    out = {"frequency": float(block["frequency"]), "duty": float(block["duty"]),
           "offsets": {leg: float(offsets[leg]) for leg in CLOCK_LEGS},
           "kappa": float(block["kappa"])}
    if not out["frequency"] > 0:
        raise ValueError(f"task.gait_clock.frequency must be positive, got {out['frequency']}")
    if not 0.0 < out["duty"] < 1.0:
        raise ValueError(f"task.gait_clock.duty must be in (0, 1), got {out['duty']}")
    if not out["kappa"] > 0:
        raise ValueError(f"task.gait_clock.kappa must be positive, got {out['kappa']}")
    return out


# ---- the clock (functions of the counter) ---------------------------------------------

def phase(counter: torch.Tensor, dt: float, frequency: float) -> torch.Tensor:
    """[N] float64 phi = frac(counter * dt * frequency), in [0, 1)."""
    return (counter.to(torch.float64) * float(dt) * float(frequency)) % 1.0


def gait_phase(env, frequency: float) -> torch.Tensor:
    """[N] float64: each env's clock phase from its episode step counter."""
    return phase(env.episode_length_buf, env.step_dt, frequency)


def clock_obs(phi: torch.Tensor) -> torch.Tensor:
    """[N] phase -> [N, 2] float32 (sin(2 pi phi), cos(2 pi phi)); (0, 1) at phase 0."""
    angle = 2.0 * math.pi * phi
    return torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1).float()


def leg_phases_from(phi: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """[N] phase and [F] offsets -> [N, F] float32 leg phases frac(phi + offset)."""
    return ((phi[:, None] + offsets.to(phi)[None, :]) % 1.0).float()


def _offsets(env, clock: dict, legs) -> torch.Tensor:
    key = ("gait_clock_offsets", tuple(legs), tuple(sorted(clock["offsets"].items())))
    cache = env.__dict__.setdefault("_reward_term_cache", {})
    if key not in cache:
        cache[key] = torch.tensor([clock["offsets"][leg] for leg in legs], dtype=torch.float64,
                                  device=env.episode_length_buf.device)
    return cache[key]


def leg_phases(env, clock: dict, legs) -> torch.Tensor:
    """[N, F] each foot's phase p_i; ``legs`` names the feet's legs in their order ("FR", ...)."""
    return leg_phases_from(gait_phase(env, clock["frequency"]), _offsets(env, clock, legs))


# ---- what the rewards derive from a leg's phase ---------------------------------------

def contact_kernel(p: torch.Tensor, duty: float, kappa: float) -> torch.Tensor:
    """Desired contact in [0, 1] at leg phase p (smoothed stance indicator p < duty)."""
    cdf = torch.special.ndtr
    return (cdf(p / kappa) * (1.0 - cdf((p - duty) / kappa))
            + cdf((p - 1.0) / kappa) * (1.0 - cdf((p - 1.0 - duty) / kappa)))


def desired_contact(env, clock: dict, legs, standing: torch.Tensor | None = None) -> torch.Tensor:
    """[N, F] desired contact C_i; 1 for every foot where ``standing`` ([N], nonzero) is set."""
    c = contact_kernel(leg_phases(env, clock, legs), clock["duty"], clock["kappa"])
    if standing is not None:
        c = torch.where(standing.bool()[:, None], torch.ones_like(c), c)
    return c


def swing_progress(p: torch.Tensor, duty: float) -> torch.Tensor:
    """q = (p - duty) / (1 - duty) in swing (p >= duty), 0 in stance."""
    return ((p - duty) / (1.0 - duty)).clamp(min=0.0)


def raibert_shape(p: torch.Tensor, duty: float) -> torch.Tensor:
    """Where the foot should be along its step, in units of the stance stroke: +0.5 at
    touchdown (p = 0), falling linearly to -0.5 at liftoff (p = duty), back to +0.5 over the
    swing. With duty 0.5 this is |1 - 2p| - 0.5."""
    stance = 0.5 - p / duty
    swing = -0.5 + (p - duty) / (1.0 - duty)
    return torch.where(p < duty, stance, swing)
