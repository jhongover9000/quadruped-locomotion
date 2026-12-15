"""SuperMimic rows of an Astra black box (7 Dec 2026), on top of bb_policy.py (same folder).

    python bb_mimic.py blackbox_2026-12-07_16-39-53_run.zip
    >>> import bb_mimic as M; d = M.load("....zip")

Columns while the SuperMimic mode is active (empty otherwise):
  utente_cmd       "mimic:<program>:<k>"   program = fermo (hold-still goal) | clip (stand_006, then hold-still);
                                           k = goal step index (one per 20 ms step, from the program start)
  andatura         "policy:<phase>:<alpha>" refreshed every row (rampa, guadagni, attiva, esci_alfa, esci_guad, ritorno)
  fase_gambe       12 raw actions of the network (joint order FR, FL, RR, RL)
  piedi_target     the newest obs_hist frame fed to the network, 42 values:
                   q - q0 (12), dq (12), gyro body rad/s (3), projected gravity (3), previous raw action (12),
                   then "ms=<decoder time>;ritardi=<late steps so far>"
  piedi_calcolati  12 policy targets q0 + scale*action (rad), clipped (hips +-22 deg, joint limits, 0.35 rad/step),
                   BEFORE the alpha blend; the target actually sent is <id>_cmd_pos
New columns from 7 Dec (all modes): <id>_cmd_kp_scale, <id>_cmd_kd_scale (moteus-side scales actually sent; kd
already converted to the board's kd config; the board clips kd_scale to kp_scale), cmd_vel_lim, cmd_acc_lim
(rev/s, rev/s^2; -1 = no limit; "var" if they differ between motors in that row).
"""
import re
import sys
import numpy as np
import bb_policy as B


def load(path):
    R = B.rows(path)
    d = B.load(path)
    n = len(R)
    d["mimic_program"] = [""] * n
    d["mimic_k"] = np.full(n, -1)
    d["obs_frame"] = np.full((n, 42), np.nan)
    d["decoder_ms"] = np.full(n, np.nan)
    d["late_steps"] = np.full(n, -1)
    for i, r in enumerate(R):
        c = r.get("utente_cmd") or ""
        if c.startswith("mimic:"):
            _, prog, k = c.split(":")
            d["mimic_program"][i], d["mimic_k"][i] = prog, int(k)
            parts = (r.get("piedi_target") or "").split(";")
            if len(parts) == 44:
                d["obs_frame"][i] = [float(x) for x in parts[:42]]
                d["decoder_ms"][i] = float(parts[42].split("=")[1])
                d["late_steps"][i] = int(parts[43].split("=")[1])
            d["action"][i] = B._vec(r.get("fase_gambe"), 12)
            d["q_target_policy"][i] = B._vec(r.get("piedi_calcolati"), 12)
    d["kp_scale"] = np.array([[B._f(r.get(f"{m}_cmd_kp_scale")) for m in B.IDS] for r in R])
    d["kd_scale"] = np.array([[B._f(r.get(f"{m}_cmd_kd_scale")) for m in B.IDS] for r in R])
    return d


if __name__ == "__main__":
    d = load(sys.argv[1])
    m = d["mimic_k"] >= 0
    print(f"{m.sum()} SuperMimic rows")
    if m.any():
        ms = d["decoder_ms"][m]
        print(f"decoder ms median {np.nanmedian(ms):.1f}, 99% {np.nanpercentile(ms, 99):.1f}, late steps {d['late_steps'][m].max()}")
        q0 = np.array([0, 0.7854, -1.5708] * 4)
        e = np.abs(d["obs_frame"][m][:, :12] + q0 - d["q"][m])
        print(f"|q(motor columns) - q(in obs)| median {np.nanmedian(e):.4f} rad (obs refreshed every 20 ms)")
        R = B.rows(sys.argv[1])
        lab = np.array([r["andatura"] for r in R])
        for ph in ("0.00", "0.25", "0.50", "1.00"):
            k = m & np.char.startswith(lab.astype(str), "policy:attiva:" + ph)
            if k.any():
                tau = np.abs(d["tau"][k])
                print(f"alpha {ph}: roll {np.nanmin(d['roll_deg'][k]):+.1f}..{np.nanmax(d['roll_deg'][k]):+.1f} deg, pitch "
                      f"{np.nanmin(d['pitch_deg'][k]):+.1f}..{np.nanmax(d['pitch_deg'][k]):+.1f} deg, peak |tau| hip/thigh/knee "
                      f"{np.nanmax(tau[:, 0::3]):.1f}/{np.nanmax(tau[:, 1::3]):.1f}/{np.nanmax(tau[:, 2::3]):.1f} N m")
