"""PACE actuator-identification playback (8 Dec 2026, group package astra_pace_excitation_2026-12-08).

The group's chirp files (30 s, 0.1-8 Hz, one leg sweeps, 200 rows/s) are loaded here at server start, in a thread
(never while armed). astra_policy.Controllore plays them as a guided session (see PACE_* there): the robot is strapped
on a box, the server asks "Set leg FR free over the edge", Matteo presses Ready, then the leg sweeps at the policy
gains while the other joints hold where they are.

Files on the Pi: ~/policy/pace/{half,full}/per_leg/chirp_{FR,FL,RR,RL}.csv
Each file is checked at load:
  * 200 rows/s, evenly spaced, 30 s, first and last row = centre pose;
  * the <id>_rev targets, converted with OUR calibration chain (Policy.q_da_giri), match the file's q_ columns
    (the group wrote them with our joint_calibration.json): max difference 1e-4 rad;
  * only the joints of the named leg move; joint limits: hip +-22 deg (J1 stop at 26), thigh 0..90 deg,
    knee -160..-20 deg (policy convention).
"""
import csv
import math
import os
import threading
import time

import numpy as np

CARTELLA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy", "pace")
GAMBE = ("FR", "FL", "RR", "RL")
SET = ("half", "full")
RIGHE_S = 200.0
DURATA_S = 30.0
TOLL_CAL = 1e-4
LIM_ANCA = math.radians(22.0)
LIM_COSCIA = (0.0, math.radians(90.0))
LIM_GINOCCHIO = (math.radians(-160.0), math.radians(-20.0))


class FilePace:
    def __init__(self, nome, t, rev, q, mobili):
        self.nome, self.t, self.rev, self.q, self.mobili = nome, t, rev, q, mobili
        self.n = len(t)
        self.durata = float(t[-1])

    def a(self, tf):
        """Targets (policy rad, 12) at file time tf, linearly interpolated between rows."""
        x = min(max(tf, 0.0), self.durata) * RIGHE_S
        i = min(int(x), self.n - 2)
        f = x - i
        return self.q[i] * (1.0 - f) + self.q[i + 1] * f


def leggi_file(percorso, pol, gamba):
    with open(percorso, newline="") as fh:
        r = csv.reader(fh)
        testa = next(r)
        righe = np.array([[float(x) for x in riga] for riga in r if riga])
    col = {h.strip(): i for i, h in enumerate(testa)}
    t = righe[:, col["t_s"]]
    rev = np.stack([righe[:, col[f"{mid}_rev"]] for mid in pol.ids], 1)
    qf = np.stack([righe[:, col[f"q_{n}"]] for n in pol.nomi], 1)
    passo = np.diff(t)
    if abs(t[0]) > 1e-9 or np.abs(passo - 1.0 / RIGHE_S).max() > 1e-6:
        raise ValueError("rows are not 200/s, evenly spaced from 0")
    if abs(t[-1] - DURATA_S) > 0.01:
        raise ValueError(f"lasts {t[-1]:.2f} s, expected {DURATA_S:.0f}")
    q = np.array([pol.q_da_giri(x) for x in rev])
    d = float(np.abs(q - qf).max())
    if d > TOLL_CAL:
        raise ValueError(f"_rev columns disagree with our calibration by {d:.1e} rad (tell the group)")
    mobili = [i for i in range(12) if np.ptp(q[:, i]) > 1e-6]
    attesi = [i for i in range(12) if pol.gamba[i] == gamba]
    if mobili != attesi:
        raise ValueError(f"moving joints {[pol.nomi[i] for i in mobili]}, expected leg {gamba} only")
    if np.abs(q[0] - q[-1]).max() > 1e-4:          # the files are rounded: up to 6e-6 rad
        raise ValueError("first and last rows differ")
    for i in range(12):
        lo, hi = {"hip": (-LIM_ANCA, LIM_ANCA), "thigh": LIM_COSCIA, "calf": LIM_GINOCCHIO}[pol.tipo[i]]
        if q[:, i].min() < lo - 1e-9 or q[:, i].max() > hi + 1e-9:
            raise ValueError(f"{pol.nomi[i]} outside {math.degrees(lo):.0f}..{math.degrees(hi):.0f} deg")
    return FilePace(os.path.relpath(percorso, CARTELLA), t, rev, q, mobili)


class Pace:
    """Loads the 8 per-leg files in a thread. stato: 'carico' -> 'pronta' | 'errore' | 'assente'."""

    def __init__(self, pol, cartella=CARTELLA, subito=False):
        self.pol, self.cartella = pol, cartella
        self.stato, self.errore, self.file = "carico", "", {}
        if not os.path.isdir(cartella):
            self.stato, self.errore = "assente", f"no PACE files in {cartella}"
            return
        if subito:
            self._carica()
        else:
            threading.Thread(target=self._carica, daemon=True, name="pace-carica").start()

    def _carica(self):
        try:
            if self.pol.errore:
                raise ValueError("policy files missing: " + self.pol.errore)
            out = {}
            for s in SET:
                for g in GAMBE:
                    p = os.path.join(self.cartella, s, "per_leg", f"chirp_{g}.csv")
                    out[(s, g)] = leggi_file(p, self.pol, g)
            self.file = out
            self.stato = "pronta"
        except Exception as e:
            self.errore = f"PACE files not loaded ({type(e).__name__}: {e})"
            self.stato = "errore"


def riassunto(campioni, mobili, nomi, coppia_cap):
    """Quick check of one run from the samples kept in memory (as the group's check_run.py, on our side).
    campioni: list of (t, q[12], target[12], torque[12], gravity[3])."""
    if len(campioni) < 10:
        return {"ok": False, "flags": ["too few samples"]}
    t = np.array([c[0] for c in campioni])
    q = np.array([c[1] for c in campioni])
    tg = np.array([c[2] for c in campioni])
    tau = np.array([c[3] for c in campioni])
    g = np.array([c[4] for c in campioni])
    cosang = np.clip(g @ g[0] / (np.linalg.norm(g, axis=1) * np.linalg.norm(g[0])), -1, 1)
    tilt = float(np.degrees(np.arccos(cosang)).max())
    rate = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    giunti = []
    cap_frac = 0.0
    for i in mobili:
        e = np.degrees(tg[:, i] - q[:, i])
        f = float(np.mean(np.abs(tau[:, i]) >= 0.95 * coppia_cap))
        cap_frac = max(cap_frac, f)
        giunti.append({"joint": nomi[i], "track_rms_deg": round(float(np.sqrt(np.mean(e ** 2))), 2),
                       "track_max_deg": round(float(np.abs(e).max()), 2),
                       "peak_torque_nm": round(float(np.abs(tau[:, i]).max()), 1), "time_at_cap_pct": round(100 * f, 2)})
    flags = []
    if tilt > 0.5:
        flags.append(f"trunk moved {tilt:.2f} deg (> 0.5): strap it down and redo")
    if cap_frac > 0.01:
        flags.append(f"time at torque cap {100 * cap_frac:.1f} % (> 1 %)")
    note = []
    if rate < 150:          # our loop runs at ~143 Hz: the group calls this "usable, but tell us"
        note.append(f"row rate {rate:.0f}/s (< 150): usable, tell the group")
    return {"ok": not flags, "flags": flags, "notes": note, "tilt_deg": round(tilt, 2), "rows_per_s": round(rate, 1),
            "joints": giunti}
