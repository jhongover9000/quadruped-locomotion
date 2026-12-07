"""Series-elastic actuator model for Astra (fitted on the real robot, Dec 2026).

Each joint is driven through:  motor (rotor inertia Jm, moteus PD on the MOTOR angle)
    -> spring k + damper c with total backlash b -> joint (link).

    tau_m = clip(kp (q_target - th_m) - kd w_m + tau_ff,  +/- tau_max)     # what the moteus does
    d     = th_m - q
    e     = sign(d) * max(|d| - b/2, 0)                                    # backlash dead zone
    tau_s = k e + c (w_m - qd)          (damping only while engaged)        # torque on the joint
    Jm dw_m/dt = tau_m - tau_s

Rules:
  * Physics step <= 2 ms (5 ms is unstable with these values). Integrate the motor state once per
    physics step, after computing tau_s from the current joint state.
  * The policy must observe th_m, w_m (what the motor encoders measure), not the link angle q.
  * The rotor inertia lives in Jm: set the MuJoCo joint armature to ~0.002 (link side only).
  * Torque-speed line and power cap (power_limit_w, efficiency) apply to tau_m.

Parameters: configs/astra.yaml -> actuator.sea, foot_contact; model/fitted_params.json.
"""
import numpy as np


class SeriesElasticActuator:
    def __init__(self, kp, kd, tau_max, k, c, b, Jm, shape,
                 no_load_speed=None, power_limit_w=None, efficiency=0.85, saturation_effort=250.0):
        f = lambda v: np.broadcast_to(np.asarray(v, float), shape[-1:]).copy() if np.ndim(v) else float(v)
        self.kp, self.kd, self.tau_max = f(kp), f(kd), f(tau_max)
        self.k, self.c, self.hb, self.Jm = f(k), f(c), f(b) / 2.0, f(Jm)
        self.w0 = None if no_load_speed is None else f(no_load_speed)
        self.sat = f(saturation_effort)
        self.pmax = None if power_limit_w is None else f(power_limit_w) * efficiency
        self.th = np.zeros(shape)   # motor angle (joint units, rad)
        self.w = np.zeros(shape)    # motor speed (rad/s)

    def reset(self, q, qd, ids=slice(None)):
        """Spring unloaded at reset: motor state = joint state."""
        self.th[ids] = q[ids]
        self.w[ids] = qd[ids]

    def _limit(self, tau):
        lim = np.broadcast_to(self.tau_max, tau.shape).copy()
        motoring = tau * self.w > 0
        aw = np.abs(self.w) + 1e-6
        if self.w0 is not None:
            line = self.sat * np.clip(1 - aw / self.w0, 0, 1)           # dc_motor torque-speed line
            lim = np.where(motoring, np.minimum(lim, line), lim)
        if self.pmax is not None:
            lim = np.where(motoring, np.minimum(lim, self.pmax / aw), lim)
        return np.clip(tau, -lim, lim)

    def step(self, q_target, q, qd, dt, tau_ff=0.0):
        """Returns the torque to apply to the joints this physics step."""
        tau_m = self._limit(self.kp * (q_target - self.th) - self.kd * self.w + tau_ff)
        d = self.th - q
        e = np.sign(d) * np.maximum(np.abs(d) - self.hb, 0.0)
        tau_s = self.k * e + np.where(np.abs(d) > self.hb, self.c * (self.w - qd), 0.0)
        self.w += dt * (tau_m - tau_s) / self.Jm
        self.th += dt * self.w
        return tau_s

    @property
    def encoder(self):
        """What the robot's encoders read: (motor angle, motor speed)."""
        return self.th, self.w


if __name__ == "__main__":
    # Minimal MuJoCo example: one physics step loop with the actuator.
    import mujoco
    import yaml
    cfg = yaml.safe_load(open("configs/astra.yaml"))
    a, s = cfg["actuator"], cfg["actuator"]["sea"]
    m = mujoco.MjModel.from_xml_path("assets/robots/astra/mjcf/astra.xml")  # add a floor + foot solref first
    m.opt.timestep = 0.001
    d = mujoco.MjData(m)
    nj = 12
    rep = lambda v: np.tile(np.asarray(v, float), 4)
    act = SeriesElasticActuator(rep(a["kp"]), rep(a["kd"]), rep(a["torque_limit"]), rep(s["stiffness"]),
                                rep(s["damping"]), rep(s["backlash"]), rep(s["rotor_inertia"]), (nj,),
                                no_load_speed=a["params"]["no_load_speed"], power_limit_w=rep(a["power_limit_w"]),
                                efficiency=a["efficiency"], saturation_effort=a["params"]["saturation_effort"])
    qadr = m.jnt_qposadr[1:1 + nj]; vadr = m.jnt_dofadr[1:1 + nj]
    act.reset(d.qpos[qadr].copy(), d.qvel[vadr].copy())
    q_target = d.qpos[qadr].copy()
    for _ in range(100):
        d.qfrc_applied[vadr] = act.step(q_target, d.qpos[qadr], d.qvel[vadr], m.opt.timestep)
        mujoco.mj_step(m, d)
    print("ok, motor angles:", np.round(act.encoder[0], 3))
