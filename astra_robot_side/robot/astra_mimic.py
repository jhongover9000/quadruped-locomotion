"""SuperMimic (supermimic_astra_50k, gruppo, commit 1fd9aa5) per la Modalita' Policy: rete in numpy, obiettivi dalle
clip, calcolo in un thread separato. Usato da astra_policy.Controllore (vedi claude/41_SUPERMIMIC.md).

Cosa c'e' qui (niente server, niente motori):
  ReteMimic   la rete (encoder + decoder, SiLU), verificata all'avvio sui 64 vettori di prova del gruppo
  Programmi   'fermo' (obiettivo 'tieni fermo': posa media di stand_006, velocita' zero, corpo dritto a 0,442 m) e
              'clip' (stand_006, poi 'tieni fermo'). Il latente dipende solo dall'obiettivo: per ogni fotogramma
              si precalcola la parte fissa del primo strato del decoder. A ogni passo resta solo il decoder
              (Pi 4: 4,6 ms mediana, 5,2 ms max, un thread).
  Calcolatore thread che fa il decoder: il ciclo a 150 Hz consegna l'osservazione e riprende l'azione al giro
              dopo. Il calcolo non sta mai nel ciclo.
Tutto si carica in un thread all'avvio del server (circa 2 s sul Pi): mai da armato.
"""
import os
import threading
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

CARTELLA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy", "mimic")
FILE_RETE = "astra_mimic_50k.npz"         # pesi dall'ONNX ufficiale (sha256 daa8a544...), convertiti da converti_mimic.py
FILE_VETTORI = "test_vectors.npz"         # 64 vettori di prova del gruppo (obs_hist, goal, action)
FILE_CLIP = "tencent_dog_stand_006_s0.npz"
SHA_ONNX = "daa8a544"                     # inizio dello sha256 di policy.onnx della release
TOLL_RETE = 1e-4

Q0 = np.array([0.0, 0.7854, -1.5708] * 4)                 # q0_home della spec (solo riferimento delle azioni)
SCALA = np.array([0.15, 0.15, 0.09375] * 4)               # ACTION_SCALE
DT = 0.02
FPS = 50.0
STORIA = 10
# 'tieni fermo': posa media della clip ferma stand_006 (gruppo, 7 dic), velocita' zero, corpo dritto, 0,442 m.
# E' quello provato nella nostra simulazione (claude/41_SUPERMIMIC.md). Il file synthetic_hold_still.npz del gruppo
# ha la stessa posa ma il corpo inclinato di 1,6 gradi: usiamo la versione dritta.
STAND_JP = np.array([-0.032, 0.633, -1.234, -0.077, 0.702, -1.239, 0.021, 0.642, -1.316, 0.062, 0.744, -1.113])
STAND_H = 0.442
NOMI = ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint", "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"]
STRATI = (0, 2, 4, 6, 8)


def _silu(x):
    return x / (1.0 + np.exp(-x))


class ReteMimic:
    """encoder: goal*scale -> 2048 -> 1024 -> 512 -> 256 (SiLU) -> 32 (tanh) = latente;
    decoder: [latente, obs_hist*scale] -> 2048 -> 1024 -> 512 -> 256 (SiLU) -> 12."""

    def __init__(self, percorso):
        z = np.load(percorso)
        self.sha = str(z["onnx_sha256"])
        g = lambda k: np.ascontiguousarray(z[k].astype(np.float32))
        self.enc_scale, self.dec_scale = g("encoder_scale"), g("decoder_scale")
        self.enc = [(g(f"encoder_mlp_net_{i}_weight").T.copy(), g(f"encoder_mlp_net_{i}_bias")) for i in STRATI]
        dec = [(g(f"decoder_mlp_net_{i}_weight").T.copy(), g(f"decoder_mlp_net_{i}_bias")) for i in STRATI]
        w0, b0 = dec[0]
        self.dec0_lat, self.dec0_obs, self.dec0_b = w0[:32].copy(), w0[32:].copy(), b0
        self.dec = dec[1:]

    def latente(self, goal):
        x = np.asarray(goal, np.float32) * self.enc_scale
        for W, b in self.enc[:-1]:
            x = _silu(x @ W + b)
        W, b = self.enc[-1]
        return np.tanh(x @ W + b)

    def parte_fissa(self, lat):
        return lat @ self.dec0_lat + self.dec0_b

    def azione_da_fissa(self, fissa, obs_hist):
        x = _silu((np.asarray(obs_hist, np.float32) * self.dec_scale) @ self.dec0_obs + fissa)
        for W, b in self.dec[:-1]:
            x = _silu(x @ W + b)
        W, b = self.dec[-1]
        return x @ W + b

    def __call__(self, obs_hist, goal):
        return self.azione_da_fissa(self.parte_fissa(self.latente(goal)), obs_hist)

    def verifica(self, percorso):
        t = np.load(percorso)
        y = np.stack([self(o, g) for o, g in zip(t["obs_hist"], t["goal"])])
        return float(np.abs(y - t["action"]).max())


# ---------------------------------------------------------------- obiettivi dalle clip (come nella simulazione)
def _qinv(q, v):
    w, x, y, z = q
    u = np.array([x, y, z])
    t = 2 * np.cross(u, v)
    return v - w * t + np.cross(u, t)


def _yaw(q):
    w, x, y, z = q
    a = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])


def fotogramma(z, f):
    """34 valori di un fotogramma della clip, come build_goal del gruppo (spec: goal_layout)."""
    q = np.asarray(z["body_quat_w"][f, 0], dtype=float)
    return np.concatenate([z["joint_pos"][f] - Q0, z["joint_vel"][f], _qinv(q, np.array([0, 0, -1.0])),
                           _qinv(q, z["body_ang_vel_w"][f, 0]), _qinv(_yaw(q), z["body_lin_vel_w"][f, 0]),
                           [z["body_pos_w"][f, 0, 2]]]).astype(np.float32)


FERMO = np.concatenate([STAND_JP - Q0, np.zeros(12), [0, 0, -1], np.zeros(6), [STAND_H]]).astype(np.float32)


class Programma:
    """Fotogrammi della clip (anche nessuno), poi sempre 'tieni fermo'. fissa[k] per k = 0..n (n = 'tieni fermo')."""

    def __init__(self, rete, fotogrammi):
        self.n = len(fotogrammi)
        self.fissa = []
        for k in range(self.n + 1):
            g = [fotogrammi[i] if i < self.n else FERMO for i in range(k, k + STORIA)]
            self.fissa.append(rete.parte_fissa(rete.latente(np.concatenate(g))).astype(np.float32))
        self.rif = [np.asarray(f[:12], dtype=float) + Q0 for f in fotogrammi] + [STAND_JP.copy()]

    def parte(self, k):
        return self.fissa[min(k, self.n)]

    def posa(self, k):
        """Posa di riferimento (rad, convenzione della policy) al passo k: per la GUI e la black box."""
        return self.rif[min(k, self.n)]


class Calcolatore(threading.Thread):
    """Il decoder in un thread: consegna() dal ciclo, risultato() al giro dopo. numpy lascia libero il GIL
    durante i calcoli, quindi il ciclo a 150 Hz va avanti mentre la rete lavora."""

    def __init__(self, rete):
        super().__init__(daemon=True, name="mimic-rete")
        self.rete = rete
        self.cv = threading.Condition()
        self.lavoro = None            # (id, fissa, obs_hist)
        self.esito = None             # (id, azione, ms)
        self.occupato = False
        self.start()

    def consegna(self, ident, fissa, obs_hist):
        with self.cv:
            if self.occupato or self.lavoro is not None:
                return False
            self.lavoro = (ident, fissa, obs_hist)
            self.occupato = True
            self.cv.notify()
            return True

    def risultato(self):
        with self.cv:
            e, self.esito = self.esito, None
            return e

    def libero(self):
        with self.cv:
            return not self.occupato

    def run(self):
        while True:
            with self.cv:
                while self.lavoro is None:
                    self.cv.wait()
                ident, fissa, oh = self.lavoro
                self.lavoro = None
            t0 = time.perf_counter()
            try:
                a = self.rete.azione_da_fissa(fissa, oh).astype(np.float64)
            except Exception:                      # mai far morire il thread: azione non valida -> seduta nel ciclo
                a = np.full(12, np.nan)
            ms = (time.perf_counter() - t0) * 1000.0
            with self.cv:
                self.esito = (ident, a, ms)
                self.occupato = False


class Mimic:
    """Caricamento in un thread all'avvio del server. stato: 'carico' -> 'pronta' o 'errore'."""

    def __init__(self, cartella=CARTELLA, subito=False):
        self.cartella = cartella
        self.stato, self.errore, self.diff = "carico", "", None
        self.rete = self.calc = None
        self.programmi = {}
        self.t_carico = None
        if subito:
            self._carica()
        else:
            threading.Thread(target=self._carica, daemon=True, name="mimic-carica").start()

    def _carica(self):
        t0 = time.monotonic()
        try:
            rete = ReteMimic(os.path.join(self.cartella, FILE_RETE))
            if not rete.sha.startswith(SHA_ONNX):
                raise ValueError(f"weights from a different ONNX ({rete.sha[:8]}, expected {SHA_ONNX})")
            self.diff = rete.verifica(os.path.join(self.cartella, FILE_VETTORI))
            if not self.diff <= TOLL_RETE:
                raise ValueError(f"the numpy network does not match the test vectors (diff {self.diff:.1e})")
            z = np.load(os.path.join(self.cartella, FILE_CLIP))
            nomi = [str(n) for n in z["joint_names"]]
            if len(nomi) != 12 or not all(a.startswith(b.replace("_joint", "")) for a, b in zip(nomi, NOMI)):
                raise ValueError(f"clip joint order differs: {list(z['joint_names'])}")
            if abs(float(z["fps"]) - FPS) > 1e-6:
                raise ValueError(f"clip at {float(z['fps'])} fps, expected {FPS}")
            clip = [fotogramma(z, f) for f in range(len(z["joint_pos"]))]
            self.programmi = {"fermo": Programma(rete, []), "clip": Programma(rete, clip)}
            self.rete = rete
            self.calc = Calcolatore(rete)
            self.t_carico = time.monotonic() - t0
            self.stato = "pronta"
        except Exception as e:
            self.errore = f"SuperMimic not loaded ({type(e).__name__}: {e})"
            self.stato = "errore"
