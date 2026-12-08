"""Excitation signals for actuator identification (PACE): joint-target chirps.

    t, q_target = chirp_targets(center, amplitude, duration=30.0, f0=0.1, f1=8.0,
                                max_velocity=6.0, active=leg_mask("FL"), rate=200.0)

Every active joint gets the same exponential sweep from ``f0`` to ``f1`` Hz around its
``center`` pose. The amplitude is capped so the peak target speed stays at or below
``max_velocity`` (amplitude <= max_velocity / (2 pi f)), so it shrinks at high frequency
instead of driving the motors to full speed, and it fades in and out over ``fade_s``.
Inactive joints hold ``center``. ``mirror_lr`` negates the hip-abduction signal of the
left legs, so with both sides moving the sideways reactions on the trunk cancel (the
robot's hips share one axis in the policy convention). Targets are clipped to
``limits`` (lower, upper per joint) minus ``margin``.

PACE (Bjelonic et al. 2025, sec. 2.1 and 3.1.1) sweeps 0.1 Hz to at most 10 Hz for 20-40 s,
all joints at once, with the base fixed and the legs in the air.
"""

from __future__ import annotations

import numpy as np

LEGS = ("FR", "FL", "RR", "RL")          # policy joint order: legs, then hip, thigh, calf


def leg_mask(*legs: str, joint_names: list[str] | None = None) -> np.ndarray:
    """Boolean mask over the 12 joints: True for the joints of the given legs."""
    if joint_names is None:
        joint_names = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]
    for leg in legs:
        if leg not in LEGS:
            raise ValueError(f"unknown leg {leg!r}, expected one of {LEGS}")
    return np.array([name.split("_")[0] in legs for name in joint_names])


def chirp_phase(t: np.ndarray, duration: float, f0: float, f1: float) -> tuple[np.ndarray, np.ndarray]:
    """Phase (rad) and instantaneous frequency (Hz) of an exponential sweep f0 -> f1."""
    if not 0 < f0 < f1:
        raise ValueError(f"need 0 < f0 < f1, got {f0}, {f1}")
    k = np.log(f1 / f0) / duration
    freq = f0 * np.exp(k * t)
    phase = 2 * np.pi * f0 * (np.exp(k * t) - 1) / k
    return phase, freq


def chirp_targets(center, amplitude, *, duration: float = 30.0, f0: float = 0.1,
                  f1: float = 8.0, max_velocity: float | None = 6.0, fade_s: float = 1.0,
                  rate: float = 200.0, active=None, mirror_lr: bool = True, limits=None,
                  margin: float = 0.05, joint_names: list[str] | None = None):
    """Returns (t, q_target): times (s) and joint targets (rad), shape (T,) and (T, n)."""
    center = np.asarray(center, dtype=float)
    n = center.shape[0]
    amplitude = np.broadcast_to(np.asarray(amplitude, dtype=float), (n,))
    active = np.ones(n, bool) if active is None else np.asarray(active, bool)
    t = np.arange(0.0, duration, 1.0 / rate)
    phase, freq = chirp_phase(t, duration, f0, f1)
    amp = np.broadcast_to(amplitude, (t.size, n)).copy()
    if max_velocity is not None:
        amp = np.minimum(amp, (max_velocity / (2 * np.pi * freq))[:, None])
    if fade_s > 0:
        ramp = np.clip(np.minimum(t, duration - t) / fade_s, 0.0, 1.0)
        amp *= (0.5 - 0.5 * np.cos(np.pi * ramp))[:, None]
    sign = np.ones(n)
    if mirror_lr:
        names = joint_names or [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]
        sign = np.array([-1.0 if (nm.split("_")[0][1] == "L" and "hip" in nm) else 1.0
                         for nm in names])
    q = center + amp * np.sin(phase)[:, None] * sign * active
    if limits is not None:
        lo, hi = (np.asarray(v, float) for v in limits)
        q = np.clip(q, lo + margin, hi - margin)
    return t, q


def describe(t: np.ndarray, q_target: np.ndarray, joint_names: list[str]) -> str:
    """Peak range, speed and acceleration per joint: what to check before running it."""
    dt = np.diff(t)
    v = np.diff(q_target, axis=0) / dt[:, None]
    a = np.diff(v, axis=0) / dt[1:, None]
    lines = [f"{'joint':<16}{'min':>8}{'max':>8}{'|v|max':>9}{'|a|max':>9}   (rad, rad/s, rad/s^2)"]
    for j, name in enumerate(joint_names):
        lines.append(f"{name:<16}{q_target[:, j].min():8.3f}{q_target[:, j].max():8.3f}"
                     f"{np.abs(v[:, j]).max():9.2f}{np.abs(a[:, j]).max():9.1f}")
    return "\n".join(lines)
