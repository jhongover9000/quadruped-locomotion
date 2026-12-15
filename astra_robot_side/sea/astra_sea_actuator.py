"""Astra series-elastic actuator model, batched in torch (8 Dec 2026, robot side -> RL group).

Why a class and not torque_fn(q, dq, q_target): the moteus closes its PD on the MOTOR angle. Between the motor
(rotor inertia Jm, behind the 10:1 cycloidal reducer) and the link sits a compliant transmission (spring k,
damper c, backlash b: belts, printed parts, reducer). The motor angle and speed are states of their own, so the
model keeps them and integrates them; the encoder the policy reads is the motor-side angle.

Fitted on Astra's drop tests (our Phase 0, fit2_result.json); it reproduced your DR+delay numbers on the rigid
model when switched off. Per joint type (hip, thigh, knee):
    k   [N m/rad]     106.9, 428.7, 248.6
    c   [N m s/rad]   3.25,  0.10,  0.15
    Jm  [kg m^2]      0.0392, 0.0128, 0.0373   (reflected rotor inertia at the joint)
    b   [rad]         0.0248 total backlash (dead band +-b/2), all joints
Motor torque limits (motoring only, i.e. tau * w > 0):
    torque-speed line 250 N m * (1 - |w| / 26.4 rad/s)   (8S no-load speed 26.4 rad/s at the joint)
    power  P / |w|, P = 0.85 * [500, 500, 900] W           (moteus max_power_W per joint type, 15 % margin)
    hard cap 30 N m (the policy's maximum_torque)
Link-side joint friction stays in your MJCF (frictionloss); this class adds no friction.

Usage per physics step (dt = your MuJoCo timestep, e.g. 0.005 s; internal substeps of <= 1 ms):
    act = AstraSEA(num_envs, device="cuda")
    act.reset(q_link, dq_link, env_ids)                       # motor = link at reset
    tau_link, q_motor, dq_motor = act.step(q_link, dq_link, q_target, kp, kd, dt)
    data.qfrc_applied[..., joint dofs] = tau_link             # instead of the builtin position actuator
    obs joint_pos/joint_vel <- q_motor, dq_motor              # what the encoder reads
q_link, dq_link from the simulator; q_target the policy target (rad); kp, kd per joint (N m/rad, N m s/rad);
all tensors [num_envs, 12] in the order FR, FL, RR, RL x (hip, thigh, knee).
Domain randomisation: scale k, c, Jm per env (e.g. x0.7-1.3) with randomize(); the fit is from drops, not a bench.
"""
import math

import torch

K = (106.91398705308619, 428.67882553814684, 248.64972442662418)
C = (3.2470925718000334, 0.1000452679176444, 0.15226518256098664)
JM = (0.03922031726256128, 0.012848078532573378, 0.037253760950736695)
BACKLASH = 0.024776018330852658
W0 = 26.4                       # rad/s, no-load speed at the joint (8S)
T_STALL_LINE = 250.0            # N m, torque-speed line intercept
P_MAX = (500.0 * 0.85, 500.0 * 0.85, 900.0 * 0.85)
CAP = 30.0
SUBSTEP = 0.001


def _per_joint(v, n, device, dtype):
    return torch.tensor([v[i % 3] for i in range(12)], device=device, dtype=dtype).expand(n, 12).clone()


class AstraSEA:
    def __init__(self, num_envs, device="cpu", dtype=torch.float32, cap=CAP):
        self.n, self.device, self.dtype = num_envs, device, dtype
        self.k = _per_joint(K, num_envs, device, dtype)
        self.c = _per_joint(C, num_envs, device, dtype)
        self.jm = _per_joint(JM, num_envs, device, dtype)
        self.p_max = _per_joint(P_MAX, num_envs, device, dtype)
        self.hb = torch.full((num_envs, 12), BACKLASH / 2, device=device, dtype=dtype)
        self.cap = cap
        self.th = torch.zeros(num_envs, 12, device=device, dtype=dtype)
        self.w = torch.zeros(num_envs, 12, device=device, dtype=dtype)

    def reset(self, q_link, dq_link, env_ids=None):
        if env_ids is None:
            self.th.copy_(q_link); self.w.copy_(dq_link)
        else:
            self.th[env_ids] = q_link[env_ids]; self.w[env_ids] = dq_link[env_ids]

    def randomize(self, env_ids, lo=0.7, hi=1.3, generator=None):
        """Scale k, c, Jm per env and joint by U(lo, hi) around the fit."""
        m = len(env_ids)
        for name, base in (("k", K), ("c", C), ("jm", JM)):
            b = _per_joint(base, m, self.device, self.dtype)
            r = torch.rand(m, 12, device=self.device, dtype=self.dtype, generator=generator) * (hi - lo) + lo
            getattr(self, name)[env_ids] = b * r

    def motor_torque(self, q_target, kp, kd):
        """moteus PD on the motor angle (velocity target 0), with the 8S torque-speed, power and cap limits."""
        tau = kp * (q_target - self.th) - kd * self.w
        aw = self.w.abs()
        motoring = tau * self.w > 0
        lim_line = T_STALL_LINE * torch.clamp(1.0 - aw / W0, 0.0, 1.0)
        lim_pow = self.p_max / (aw + 1e-6)
        lim = torch.where(motoring, torch.minimum(torch.minimum(lim_line, lim_pow), torch.full_like(aw, self.cap)),
                          torch.full_like(aw, self.cap))
        return torch.maximum(torch.minimum(tau, lim), -lim)

    def spring_torque(self, q_link, dq_link):
        dl = self.th - q_link
        e = torch.sign(dl) * torch.clamp(dl.abs() - self.hb, min=0.0)
        engaged = dl.abs() > self.hb
        return self.k * e + torch.where(engaged, self.c * (self.w - dq_link), torch.zeros_like(dl))

    def step(self, q_link, dq_link, q_target, kp, kd, dt):
        """Advance the motor by dt with the link held at (q_link, dq_link); returns the mean transmission torque on the
        link over dt and the motor-side angle and speed at the end (the encoder reading)."""
        n_sub = max(1, int(math.ceil(dt / SUBSTEP - 1e-9)))
        h = dt / n_sub
        tau_sum = torch.zeros_like(q_link)
        for _ in range(n_sub):
            tm = self.motor_torque(q_target, kp, kd)
            ts = self.spring_torque(q_link + dq_link * 0.0, dq_link)
            self.w = self.w + h * (tm - ts) / self.jm           # semi-implicit Euler, as our numpy version
            self.th = self.th + h * self.w
            tau_sum = tau_sum + ts
        return tau_sum / n_sub, self.th.clone(), self.w.clone()
