"""Quick frequency-response look at Astra PACE black boxes.
Usage: python3 pace_quicklook.py blackbox_*.zip
Prints, per leg/set/run/joint: hip sag (deg) and gain/phase-lag of pos vs cmd_pos at 0.5-8 Hz (chirp instantaneous freq)."""
import zipfile, csv, io, math, sys
import numpy as np
LEG = {'FR': 1, 'FL': 2, 'RL': 3, 'RR': 4}; J = ['hip', 'thigh', 'knee']
f0, f1, T = 0.1, 8.0, 30.0
FB = [0.5, 1, 2, 4, 6, 8]
runs = {}
for f in sys.argv[1:]:
    z = zipfile.ZipFile(f)
    for x in sorted(n for n in z.namelist() if 'control_' in n):
        for row in csv.DictReader(io.TextIOWrapper(z.open(x))):
            a = row['andatura']
            if not a.startswith('pace:') or a.count(':') < 2:
                continue
            _, fn, tf = a.split(':'); tf = float(tf)
            leg = fn.split('_')[-1][:2]; s = fn.split('/')[0]
            L = runs.setdefault((leg, s), [[]])
            if L[-1] and tf < L[-1][-1][0] - 1:
                L.append([])
            g = LEG[leg]; v = [tf]
            for j in (1, 2, 3):
                m = f'{10 * g + j}_'
                v += [float(row[m + 'cmd_pos'] or 'nan'), float(row[m + 'pos'] or 'nan'), float(row[m + 'torque'] or 'nan')]
            L[-1].append(v)
ph = lambda t: 2 * math.pi * f0 * T / math.log(f1 / f0) * ((f1 / f0) ** (t / T) - 1)
print("leg set run joint | sag(deg) | gain/lag(deg) at", FB, "Hz | peak torque")
for (leg, s), L in sorted(runs.items()):
    for k, R in enumerate(L):
        A = np.array(R)
        if len(A) < 1000:          # aborted attempts
            continue
        t = A[:, 0]
        for j in range(3):
            c, p, tq = A[:, 1 + 3 * j] * 360, A[:, 2 + 3 * j] * 360, A[:, 3 + 3 * j]
            c0 = c[0]; c, p = c - c0, p - c0
            out = []
            for fb in FB:
                tb = T * math.log(fb / f0) / math.log(f1 / f0)
                w = (t > tb - 1.5) & (t < tb + 1.5) & (t > 1) & (t < 29)
                if w.sum() < 50:
                    out.append(None); continue
                X = np.c_[np.sin(ph(t[w])), np.cos(ph(t[w])), np.ones(w.sum()), t[w]]
                cc = np.linalg.lstsq(X, c[w], rcond=None)[0]; pc = np.linalg.lstsq(X, p[w], rcond=None)[0]
                H = complex(pc[0], pc[1]) / complex(cc[0], cc[1])
                out.append((abs(H), -math.degrees(math.atan2(H.imag, H.real))))
            print(f"{leg} {s:4s} {k} {J[j]:5s} | {np.nanmean(p - c):+5.1f} | "
                  + "  ".join(f"{o[0]:.2f}/{o[1]:3.0f}" if o else "  -  " for o in out), f"| {np.nanmax(abs(tq)):.1f} N m")
