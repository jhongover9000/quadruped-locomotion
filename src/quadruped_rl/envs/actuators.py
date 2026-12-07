"""mjlab actuators of our own: the dc_motor actuator with a motoring power cap.

mjlab's DcMotorActuator clips the PD torque to the torque-speed line inside its stateless
``control_law`` (mjlab.actuator.dc_actuator.dc_motor_clip). mjlab evaluates that law in
two places: the per-actuator ``IdealPdActuator.compute`` and, in training, the fused group
(mjlab.actuator.fused_group), which concatenates every actuator's ``param_names`` tensors
and calls ``type(actuator).control_law`` once per substep. The subclass below therefore
extends ``param_names`` and ``control_law`` and keeps the inherited ``compute``, so both
paths apply the cap (and it stays fusable). ``force_limit`` is untouched, so motor_strength
randomization (set_effort_limit) still scales the torque limit as before.

The cap, after the torque-speed clip: while torque and joint velocity have the same sign
(motoring), |tau| <= efficiency * power_limit_w / max(|w|, eps). Braking (tau * w <= 0)
is unchanged. The numpy copy for the CPU backend is envs/backends/mujoco_cpu.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg

if TYPE_CHECKING:
    import mujoco
    import mujoco_warp as mjwarp
    from mjlab.entity import Entity

POWER_EPS = 1e-6   # rad/s, floor on |w| in the power cap (same value in mujoco_cpu.py)


def power_cap_clip(effort: torch.Tensor, vel: torch.Tensor, power_limit_w: torch.Tensor,
                   efficiency: torch.Tensor) -> torch.Tensor:
    """Limit motoring torque to efficiency * power_limit_w / |vel|; braking is unchanged."""
    cap = efficiency * power_limit_w / torch.clamp(vel.abs(), min=POWER_EPS)
    motoring = effort * vel > 0
    return torch.where(motoring, torch.clamp(effort, -cap, cap), effort)


@dataclass(kw_only=True)
class PowerCappedDcMotorActuatorCfg(DcMotorActuatorCfg):
    """mjlab DcMotorActuatorCfg plus a motoring power cap."""

    power_limit_w: float
    """Electrical power limit, W."""

    efficiency: float = 1.0
    """Electrical -> mechanical efficiency, in (0, 1]."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.power_limit_w > 0:
            raise ValueError(f"power_limit_w must be positive, got {self.power_limit_w}")
        if not 0 < self.efficiency <= 1:
            raise ValueError(f"efficiency must be in (0, 1], got {self.efficiency}")

    def build(self, entity: Entity, target_ids: list[int],
              target_names: list[str]) -> PowerCappedDcMotorActuator:
        return PowerCappedDcMotorActuator(self, entity, target_ids, target_names)


class PowerCappedDcMotorActuator(DcMotorActuator[PowerCappedDcMotorActuatorCfg]):
    """DcMotorActuator whose control law also applies the motoring power cap."""

    param_names = (*DcMotorActuator.param_names, "power_limit_w", "efficiency")

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        torque = DcMotorActuator.control_law(params, cmd)
        return power_cap_clip(torque, cmd.vel, params["power_limit_w"], params["efficiency"])

    def __init__(self, cfg: PowerCappedDcMotorActuatorCfg, entity: Entity,
                 target_ids: list[int], target_names: list[str]) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self.power_limit_w: torch.Tensor | None = None
        self.efficiency: torch.Tensor | None = None

    def initialize(self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data,
                   device: str) -> None:
        super().initialize(mj_model, model, data, device)
        shape = (data.nworld, len(self._target_names))
        self.power_limit_w = torch.full(shape, self.cfg.power_limit_w, dtype=torch.float,
                                        device=device)
        self.efficiency = torch.full(shape, self.cfg.efficiency, dtype=torch.float, device=device)
