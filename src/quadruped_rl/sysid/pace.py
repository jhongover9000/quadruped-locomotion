"""PACE: identify joint and actuator parameters from in-air excitation logs with CMA-ES.

After Bjelonic, Tischhauser and Hutter, "Towards bridging the gap: Systematic sim-to-real
transfer for diverse legged robots" (arXiv 2509.06342, 2025). The robot's base is held
still (a stand, or the trunk on a box with the legs over the edge), the legs move in the
air under the motor controllers' own PD, and the simulator is fitted until its joint
positions match the logged ones, replaying the logged targets.

Model, per joint, in the simulator the policy trains in (the repository's MJCF, MuJoCo):

    I_a qdd + d qd = sat( kp (q*(t - T_d) + b - q) - kd qd )  - f sign(qd)  + gravity, links

    I_a  armature (reflected rotor inertia)   -> MuJoCo dof_armature    (actuator.armature)
    d    viscous damping                      -> MuJoCo dof_damping     (actuator.viscous_damping)
    f    dry (Coulomb) friction               -> MuJoCo dof_frictionloss (actuator.frictionloss)
    b    position bias (encoder zero error)   added to the target, as PACE eq. 6
    T_d  one command delay for the whole robot

kp, kd and the torque limit are what the controllers ran (from the log) and are not fitted:
PACE sec. 2.2 shows they trade off against I_a and d. Loss (PACE eq. 3): mean squared
joint-position error over time, averaged over the logs.

The PD is MuJoCo's own position servo (gain kp, kv = kd, force range = torque limit), so
the damping term is integrated implicitly and a whole CMA-ES generation runs through
``mujoco.rollout`` in C on every core. The trunk is a mocap body: fixed, at the log's
``base_quat`` if given (else level). Contacts are off: nothing touches in the air.

One leg at a time works: a log's ``active`` joints (default: those whose target moves)
enter the loss; the others are held at their logged angle by a joint constraint, as when
they rest on the box. With the base fixed, a leg's motion depends only on its own joints,
so logs of different legs fit together, sharing the delay.

    space = ParamSpace.default(robot.joint_names, share="joint")
    fitter = PaceFitter(robot.model_file, logs, space)
    result = fitter.fit(x0=space.initial(robot), popsize=32, max_iter=300)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

from quadruped_rl.sysid.actuator_data import JointLog

KINDS = ("armature", "damping", "friction", "bias", "delay")
JOINT_TYPES = ("hip", "thigh", "calf")

# Search ranges, SI units. Wide on purpose: the fit should not sit on a bound.
DEFAULT_BOUNDS = {
    "armature": (0.002, 0.15, True),     # kg m^2, log scale (MJCF 0.015; Phase 0 Jm 0.013-0.039)
    "damping": (0.001, 5.0, True),       # N m s/rad, log scale
    "friction": (0.0, 5.0, False),       # N m (knee measured 2-3)
    "bias": (-0.05, 0.05, False),        # rad (~3 deg; zeros set with a spirit level)
    "delay": (0.0, 0.04, False),         # s
}


def joint_type(name: str) -> str:
    for jt in JOINT_TYPES:
        if f"_{jt}" in name:
            return jt
    raise ValueError(f"cannot tell the joint type (hip/thigh/calf) of {name!r}")


@dataclass
class Param:
    kind: str
    label: str                 # e.g. "FR_calf_joint" or "calf" (shared) or "all"
    joints: list[int]          # joint indices this value applies to ([] for delay)
    lo: float
    hi: float
    log: bool

    def to_unit(self, v: float) -> float:
        if self.log:
            return (np.log(v) - np.log(self.lo)) / (np.log(self.hi) - np.log(self.lo))
        return (v - self.lo) / (self.hi - self.lo)

    def from_unit(self, u: float) -> float:
        u = float(np.clip(u, 0.0, 1.0))
        if self.log:
            return float(np.exp(np.log(self.lo) + u * (np.log(self.hi) - np.log(self.lo))))
        return self.lo + u * (self.hi - self.lo)


@dataclass
class ParamSpace:
    """The fitted values, mapped to CMA-ES's unit cube (log scale for positive scales)."""

    joint_names: list[str]
    params: list[Param]

    @classmethod
    def default(cls, joint_names: list[str], share: str = "joint",
                kinds: tuple[str, ...] = KINDS, bounds: dict | None = None,
                joints: np.ndarray | None = None) -> ParamSpace:
        """share "joint": one value per joint (PACE, 4n + 1); "type": one per hip/thigh/calf.

        ``joints``: mask of the joints to fit (default all); the others keep their model values.
        """
        bounds = {**DEFAULT_BOUNDS, **(bounds or {})}
        fit = np.ones(len(joint_names), bool) if joints is None else np.asarray(joints, bool)
        params = []
        for kind in kinds:
            if kind not in KINDS:
                raise ValueError(f"unknown parameter kind {kind!r}, expected {KINDS}")
            lo, hi, log = bounds[kind]
            if kind == "delay":
                params.append(Param(kind, "all", [], lo, hi, log))
            elif share == "joint":
                params += [Param(kind, name, [j], lo, hi, log)
                           for j, name in enumerate(joint_names) if fit[j]]
            elif share == "type":
                for jt in JOINT_TYPES:
                    idx = [j for j, n in enumerate(joint_names) if joint_type(n) == jt and fit[j]]
                    if idx:
                        params.append(Param(kind, jt, idx, lo, hi, log))
            else:
                raise ValueError(f"share must be 'joint' or 'type', got {share!r}")
        return cls(list(joint_names), params)

    def __len__(self) -> int:
        return len(self.params)

    def decode(self, u: np.ndarray, base: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Unit-cube vector -> per-joint arrays (and scalar delay), starting from ``base``."""
        out = {k: np.array(v, dtype=float, copy=True) for k, v in base.items()}
        for p, ui in zip(self.params, u):
            v = p.from_unit(ui)
            if p.kind == "delay":
                out["delay"] = np.array(v)
            else:
                out[p.kind][p.joints] = v
        return out

    def encode(self, values: dict[str, np.ndarray]) -> np.ndarray:
        u = []
        for p in self.params:
            v = float(values["delay"]) if p.kind == "delay" else float(np.mean(values[p.kind][p.joints]))
            u.append(p.to_unit(np.clip(v, p.lo, p.hi)))
        return np.array(u)

    def base_values(self, robot=None, model: mujoco.MjModel | None = None,
                    dof: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Starting values: the robot YAML's actuator section, else the MJCF's, else zeros."""
        n = len(self.joint_names)
        v = {"armature": np.full(n, 0.015), "damping": np.full(n, 0.01),
             "friction": np.full(n, 0.2), "bias": np.zeros(n), "delay": np.array(0.01)}
        if model is not None and dof is not None:
            v["armature"] = model.dof_armature[dof].copy()
            v["damping"] = np.maximum(model.dof_damping[dof], 0.01)
            v["friction"] = model.dof_frictionloss[dof].copy()
        if robot is not None:
            a = robot.actuator
            v["armature"] = np.asarray(a.armature, float)
            if a.frictionloss is not None:
                v["friction"] = np.asarray(a.frictionloss, float)
            if a.viscous_damping is not None:
                v["damping"] = np.maximum(np.asarray(a.viscous_damping, float), 0.01)
        return v


# ---- simulation ------------------------------------------------------------------------

def build_fixed_base_model(model_file: str | Path, joint_names: list[str], base_body: str = "trunk",
                           dt: float = 0.001) -> tuple[mujoco.MjModel, dict]:
    """The robot MJCF with the trunk as a mocap body (fixed, pose set per step), contacts
    off, a position servo per joint and a disabled joint-fixing constraint per joint."""
    spec = mujoco.MjSpec.from_file(str(model_file))
    for j in list(spec.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)
    for a in list(spec.actuators):
        spec.delete(a)
    trunk = spec.body(base_body)
    if trunk is None:
        raise ValueError(f"{model_file}: no body named {base_body!r}")
    trunk.mocap = True
    trunk.pos = [0.0, 0.0, 1.0]
    trunk.quat = [1.0, 0.0, 0.0, 0.0]
    spec.option.timestep = dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    for name in joint_names:
        a = spec.add_actuator()
        a.name = f"pace_{name}"
        a.target = name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.set_to_position(kp=1.0, kv=0.0)      # gains are set per log on the compiled model
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.forcerange = [-1.0, 1.0]
        s = spec.add_sensor()
        s.name = f"pace_q_{name}"
        s.type = mujoco.mjtSensor.mjSENS_JOINTPOS
        s.objtype = mujoco.mjtObj.mjOBJ_JOINT
        s.objname = name
        e = spec.add_equality()
        e.name = f"pace_hold_{name}"
        e.type = mujoco.mjtEq.mjEQ_JOINT
        e.name1 = name
        e.active = False
    model = spec.compile()
    idx = {
        "dof": np.array([model.joint(n).dofadr[0] for n in joint_names]),
        "qpos": np.array([model.joint(n).qposadr[0] for n in joint_names]),
        "eq": np.array([model.equality(f"pace_hold_{n}").id for n in joint_names]),
        "mocap": model.body(base_body).mocapid[0],
        "range": np.array([model.jnt_range[model.joint(n).id] for n in joint_names]),
    }
    return model, idx


@dataclass
class _LogCase:
    """One log, prepared for replay: its model template, initial state and sample steps."""

    log: JointLog
    model: mujoco.MjModel
    active: np.ndarray
    nstep: int
    step_of_sample: np.ndarray     # physics step whose result is compared with each sample
    valid: np.ndarray              # (T, n) rows and joints that enter the loss
    initial_state: np.ndarray
    mocap_quat: np.ndarray         # (nstep, 4)
    weight: float


class PaceFitter:
    """Replays logs in the simulator for many parameter sets at once, and fits them."""

    def __init__(self, model_file: str | Path, logs: list[JointLog], space: ParamSpace,
                 base_values: dict[str, np.ndarray] | None = None, base_body: str = "trunk",
                 dt: float = 0.001, active: list[np.ndarray] | None = None,
                 nthread: int | None = None, chunk: int = 2000, robot=None):
        if not logs:
            raise ValueError("PaceFitter needs at least one log")
        self.space = space
        self.joint_names = space.joint_names
        for log in logs:
            if list(log.joint_names) != list(self.joint_names):
                raise ValueError("log joint_names differ from the parameter space's")
        self.dt = dt
        self.chunk = chunk
        self.template, self.idx = build_fixed_base_model(model_file, self.joint_names, base_body, dt)
        self.base = base_values or space.base_values(robot, self.template, self.idx["dof"])
        nthread = nthread or max(1, (os.cpu_count() or 2) - 1)
        self.datas = [mujoco.MjData(self.template) for _ in range(nthread)]
        self._pools: dict[int, list[mujoco.MjModel]] = {}
        self.cases = [self._prepare(log, None if active is None else active[i])
                      for i, log in enumerate(logs)]
        self.state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.control_spec = int(mujoco.mjtState.mjSTATE_CTRL) | int(mujoco.mjtState.mjSTATE_MOCAP_QUAT)

    # ---- per-log preparation

    def _prepare(self, log: JointLog, active) -> _LogCase:
        n = len(self.joint_names)
        if active is None:
            active = np.ptp(log.q_target, axis=0) > 1e-4
        active = np.asarray(active, bool)
        if not active.any():
            raise ValueError("log has no active joint (no target moves)")
        m = _copy_model(self.template)
        # Servo gains and torque limit of this log.
        m.actuator_gainprm[:, 0] = log.kp
        m.actuator_biasprm[:, 0] = 0.0
        m.actuator_biasprm[:, 1] = -log.kp
        m.actuator_biasprm[:, 2] = -log.kd
        m.actuator_forcerange[:, 0] = -log.torque_limit
        m.actuator_forcerange[:, 1] = log.torque_limit
        # Hold the inactive joints at their logged angle (they rest on the box or a stand).
        hold = np.where(np.isfinite(log.q).all(axis=0), np.nanmedian(log.q, axis=0), log.q_target[0])
        for j in range(n):
            m.eq_data[self.idx["eq"][j], :] = 0.0
            m.eq_data[self.idx["eq"][j], 0] = hold[j]
            m.eq_active0[self.idx["eq"][j]] = not active[j]
        t0 = log.t[0]
        nstep = int(np.ceil((log.t[-1] - t0) / self.dt))
        k = np.rint((log.t - t0) / self.dt).astype(int) - 1      # result of step k is at t0+(k+1)dt
        valid = np.isfinite(log.q) & active[None, :] & (k >= 0)[:, None] & (k < nstep)[:, None]
        k = np.clip(k, 0, nstep - 1)
        # Initial state: the logged pose at rest (velocity from the log if given).
        d = mujoco.MjData(m)
        q0 = np.where(np.isfinite(log.q[0]), log.q[0], log.q_target[0])
        q0 = np.where(active, q0, hold)
        d.qpos[self.idx["qpos"]] = q0
        if log.dq is not None and np.all(np.isfinite(log.dq[0])):
            d.qvel[self.idx["dof"]] = np.where(active, log.dq[0], 0.0)
        quats = _base_quats(log, t0 + self.dt * np.arange(nstep))
        d.mocap_quat[self.idx["mocap"]] = quats[0]
        mujoco.mj_forward(m, d)
        state = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return _LogCase(log, m, active, nstep, k, valid, state, quats, weight=log.duration)

    # ---- simulation

    def _models_for(self, case: _LogCase, values: list[dict]) -> list[mujoco.MjModel]:
        """One model per parameter set; copies are kept and reused (a copy costs ~40 ms)."""
        pool = self._pools.setdefault(id(case), [])
        while len(pool) < len(values):
            pool.append(_copy_model(case.model))
        dof = self.idx["dof"]
        for m, v in zip(pool, values):
            m.dof_armature[dof] = v["armature"]
            m.dof_damping[dof] = v["damping"]
            m.dof_frictionloss[dof] = v["friction"]
        return pool[:len(values)]

    def _controls(self, case: _LogCase, v: dict) -> np.ndarray:
        """Per physics step: delayed zero-order-hold target + bias, then the base quaternion.

        The target is averaged over each step's delayed window, so a target change that falls
        inside a step counts for the fraction of the step it covers: the loss then varies
        smoothly with the delay instead of in whole physics steps."""
        log = case.log
        a = log.t[0] + self.dt * np.arange(case.nstep) - float(v["delay"])
        ctrl = (_zoh_integral(log.t, log.q_target, a + self.dt)
                - _zoh_integral(log.t, log.q_target, a)) / self.dt + v["bias"]
        return np.concatenate([ctrl, case.mocap_quat], axis=1)

    def simulate(self, values: list[dict]) -> list[np.ndarray]:
        """Simulated joint positions at each log's sample times: one (P, T, n) array per log."""
        out = []
        for case in self.cases:
            models = self._models_for(case, values)
            controls = np.stack([self._controls(case, v) for v in values])
            q = np.empty((len(values), case.nstep, len(self.joint_names)))
            state = np.repeat(case.initial_state[None], len(values), axis=0)
            for a in range(0, case.nstep, self.chunk):
                b = min(a + self.chunk, case.nstep)
                st, sens = rollout.rollout(models, self.datas, state, controls[:, a:b],
                                           control_spec=self.control_spec, skip_checks=False)
                q[:, a:b] = sens
                state = st[:, -1]
            out.append(q[:, case.step_of_sample])
        return out

    def losses(self, values: list[dict]) -> np.ndarray:
        """PACE eq. 3: mean squared joint-position error per parameter set (duration-weighted)."""
        total = np.zeros(len(values))
        wsum = 0.0
        for case, q_sim in zip(self.cases, self.simulate(values)):
            err = (q_sim - case.log.q[None]) ** 2
            err = np.where(case.valid[None], err, 0.0)
            mse = err.sum(axis=(1, 2)) / max(case.valid.sum(), 1)
            total += case.weight * np.where(np.isfinite(mse), mse, 1e3)
            wsum += case.weight
        return total / wsum

    def per_joint_rmse(self, values: dict) -> np.ndarray:
        """RMSE per joint (rad) over all logs where the joint is active; NaN if never active."""
        se = np.zeros(len(self.joint_names))
        cnt = np.zeros(len(self.joint_names))
        for case, q_sim in zip(self.cases, self.simulate([values])):
            e = np.where(case.valid, (q_sim[0] - case.log.q) ** 2, 0.0)
            se += e.sum(axis=0)
            cnt += case.valid.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.sqrt(se / cnt)

    # ---- CMA-ES

    def fit(self, x0: dict | None = None, sigma0: float = 0.2, popsize: int = 32,
            max_iter: int = 300, seed: int = 0, tol: float = 0.0, verbose: bool = True,
            callback=None) -> FitResult:
        import cma

        u0 = self.space.encode(x0 or self.base)
        es = cma.CMAEvolutionStrategy(u0, sigma0, {
            "bounds": [0.0, 1.0], "popsize": popsize, "seed": seed, "maxiter": max_iter,
            "tolfun": tol, "tolfunhist": tol, "tolflatfitness": 10 ** 9, "tolx": 1e-9,
            "verbose": -9})
        history = []
        t_start = time.time()
        while not es.stop():
            us = es.ask()
            vals = [self.space.decode(u, self.base) for u in us]
            ls = self.losses(vals)
            es.tell(us, ls.tolist())
            best = float(es.result.fbest)
            history.append({"iter": es.countiter, "best": best, "median": float(np.median(ls)),
                            "sigma": float(es.sigma), "time_s": time.time() - t_start})
            if verbose and (es.countiter % 10 == 0 or es.countiter == 1):
                print(f"  iter {es.countiter:4d}  best rmse {np.sqrt(best) * 180 / np.pi:7.3f} deg"
                      f"  median {np.sqrt(np.median(ls)) * 180 / np.pi:7.3f} deg  sigma {es.sigma:.3g}"
                      f"  {time.time() - t_start:6.1f} s", flush=True)
            if callback is not None:
                callback(es, history)
        best = self.space.decode(es.result.xbest, self.base)
        return FitResult(self.joint_names, best, float(es.result.fbest),
                         self.per_joint_rmse(best), history,
                         active=np.any([c.active for c in self.cases], axis=0),
                         stop=dict(es.stop()))


def _zoh_integral(t: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Integral from t[0] to x of the zero-order hold of y (rows held from t[i]), (len(x), n).
    Before t[0] the first row is held, after t[-1] the last."""
    seg = np.diff(t)[:, None] * y[:-1]
    F = np.concatenate([np.zeros((1, y.shape[1])), np.cumsum(seg, axis=0)])
    r = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 1)
    return F[r] + y[r] * (x - t[r])[:, None]


def _copy_model(m: mujoco.MjModel) -> mujoco.MjModel:
    import copy
    return copy.copy(m)


def _base_quats(log: JointLog, times: np.ndarray) -> np.ndarray:
    if log.base_quat is None:
        return np.tile([1.0, 0.0, 0.0, 0.0], (times.size, 1))
    row = np.clip(np.searchsorted(log.t, times, side="right") - 1, 0, len(log.t) - 1)
    q = log.base_quat[row]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# ---- results ---------------------------------------------------------------------------

@dataclass
class FitResult:
    joint_names: list[str]
    values: dict[str, np.ndarray]
    loss: float
    rmse_per_joint: np.ndarray
    history: list[dict] = field(default_factory=list)
    active: np.ndarray | None = None
    stop: dict = field(default_factory=dict)

    def summary(self) -> str:
        v = self.values
        lines = [f"PACE fit: rmse {np.sqrt(self.loss) * 180 / np.pi:.3f} deg overall, "
                 f"delay {float(v['delay']) * 1e3:.1f} ms",
                 f"{'joint':<16}{'armature':>10}{'damping':>9}{'friction':>9}{'bias deg':>9}{'rmse deg':>9}"]
        for j, n in enumerate(self.joint_names):
            flag = "" if self.active is None or self.active[j] else "   (not excited: not fitted)"
            lines.append(f"{n:<16}{v['armature'][j]:10.4f}{v['damping'][j]:9.3f}{v['friction'][j]:9.3f}"
                         f"{np.degrees(v['bias'][j]):9.2f}{np.degrees(self.rmse_per_joint[j]):9.3f}{flag}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        v = self.values
        return {
            "method": "PACE (arXiv 2509.06342) with CMA-ES, MuJoCo fixed-base replay",
            "joint_names": self.joint_names,
            "armature_kg_m2": v["armature"].tolist(),
            "viscous_damping_Nm_s_per_rad": v["damping"].tolist(),
            "frictionloss_Nm": v["friction"].tolist(),
            "bias_rad": v["bias"].tolist(),
            "delay_s": float(v["delay"]),
            "loss_mse_rad2": self.loss,
            "rmse_per_joint_rad": [None if not np.isfinite(x) else float(x) for x in self.rmse_per_joint],
            "excited": None if self.active is None else self.active.tolist(),
            "iterations": len(self.history),
            "stop": {k: str(x) for k, x in self.stop.items()},
        }

    def robot_yaml_snippet(self) -> str:
        """The actuator lines for configs/robots/<name>.yaml (bias and delay are reported,
        not written: bias belongs in the hardware calibration, delay in action_delay_steps)."""
        f = lambda a: "[" + ", ".join(f"{x:.4g}" for x in a) + "]"  # noqa: E731
        v = self.values
        return (f"  armature: {f(v['armature'])}   # PACE fit\n"
                f"  frictionloss: {f(v['friction'])}   # PACE fit\n"
                f"  viscous_damping: {f(v['damping'])}   # PACE fit\n"
                f"  # PACE delay {float(v['delay']) * 1e3:.1f} ms; bias (deg) "
                f"{f(np.degrees(v['bias']))}\n")

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(self.to_dict(), indent=1))
        (out / "history.json").write_text(json.dumps(self.history))
        (out / "summary.txt").write_text(self.summary() + "\n\n" + self.robot_yaml_snippet())
        return out
