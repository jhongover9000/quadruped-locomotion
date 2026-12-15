"""Check AstraSEA (torch, outer step dt with internal 1 ms substeps, link held per step) against a fully coupled
numpy reference at 0.25 ms (motor + link integrated together, as our numpy model). One leg-like link per joint type,
PACE-like chirp target, policy gains. Prints link-angle RMS/max error and peak transmission torque."""
import math
import numpy as np
import torch
import astra_sea_actuator as A

KP = np.array([50.0, 50.0, 80.0]); KD = np.array([2.0, 2.0, 3.2])
JL = np.array([0.03, 0.02, 0.006])      # link inertia about the joint (kg m^2), leg in the air
G = np.array([2.0, 3.0, 1.0])           # gravity torque amplitude (N m)
Q0 = np.array([0.0, 0.768, -1.257]); AMP = np.array([0.15, 0.30, 0.35])
T = 12.0


def target(t):
    f0, f1 = 0.1, 8.0
    ph = 2 * math.pi * f0 * T / math.log(f1 / f0) * ((f1 / f0) ** (t / T) - 1)
    f = f0 * (f1 / f0) ** (t / T)
    a = np.minimum(AMP, 6.0 / (2 * math.pi * f))
    return Q0 + a * math.sin(ph)


def ref(h=0.00025):
    k, c, jm = np.array(A.K), np.array(A.C), np.array(A.JM)
    hb = A.BACKLASH / 2; pm = np.array(A.P_MAX)
    q, dq, th, w = Q0.copy(), np.zeros(3), Q0.copy(), np.zeros(3)
    out = []
    for i in range(int(T / h)):
        t = i * h
        tau = KP * (target(t) - th) - KD * w
        aw = np.abs(w); mot = tau * w > 0
        lim = np.where(mot, np.minimum(np.minimum(250 * np.clip(1 - aw / 26.4, 0, 1), pm / (aw + 1e-6)), 30), 30)
        tau = np.clip(tau, -lim, lim)
        dl = th - q; e = np.sign(dl) * np.maximum(np.abs(dl) - hb, 0); eng = np.abs(dl) > hb
        ts = k * e + np.where(eng, c * (w - dq), 0)
        w += h * (tau - ts) / jm; th += h * w
        dq += h * (ts - G * np.sin(q - Q0)) / JL; q += h * dq
        if i % int(0.005 / h) == 0:
            out.append((t, q.copy(), ts.copy()))
    return out


def torch_run(dt):
    act = A.AstraSEA(1, dtype=torch.float64)
    q = torch.tensor(np.tile(Q0, 4)[None]); dq = torch.zeros(1, 12)
    q = q.double(); dq = dq.double()
    act.reset(q, dq)
    kp = torch.tensor(np.tile(KP, 4)[None]); kd = torch.tensor(np.tile(KD, 4)[None])
    jl = torch.tensor(np.tile(JL, 4)[None]); g = torch.tensor(np.tile(G, 4)[None]); q0 = torch.tensor(np.tile(Q0, 4)[None])
    out = []
    for i in range(int(T / dt)):
        t = i * dt
        tg = torch.tensor(np.tile(target(t), 4)[None])
        tau, thm, wm = act.step(q, dq, tg, kp, kd, dt)
        dq = dq + dt * (tau - g * torch.sin(q - q0)) / jl; q = q + dt * dq
        if not torch.isfinite(q).all():
            return None
        out.append((t, q[0, :3].numpy().copy(), tau[0, :3].numpy().copy()))
    return out


r = ref()
tr = np.array([x[0] for x in r]); qr = np.array([x[1] for x in r]); tsr = np.array([x[2] for x in r])
print("reference: peak transmission torque hip/thigh/knee", np.abs(tsr).max(0).round(1))
for dt in (0.001, 0.002, 0.005):
    o = torch_run(dt)
    if o is None:
        print(f"dt {dt*1000:.0f} ms: UNSTABLE"); continue
    t = np.array([x[0] for x in o]); q = np.array([x[1] for x in o])
    qi = np.stack([np.interp(tr, t, q[:, j]) for j in range(3)], 1)
    e = np.degrees(qi - qr)
    print(f"dt {dt*1000:.0f} ms: link angle error rms {np.sqrt((e**2).mean(0)).round(2)} deg, max {np.abs(e).max(0).round(2)} deg,"
          f" peak torque {np.abs(np.array([x[2] for x in o])).max(0).round(1)}")
