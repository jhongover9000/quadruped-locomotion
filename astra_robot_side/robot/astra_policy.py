"""Modalita' Policy (6 dicembre 2026): la policy del gruppo (PPO, ppo_rough_astra_v1) dentro il nostro server.

La rete gira qui in numpy (niente onnxruntime sul Pi): pesi esportati dall'ONNX ufficiale in
policy/astra_policy_v1.npz, con 64 vettori di prova calcolati da onnxruntime. All'avvio si rifanno i
64 calcoli e si confrontano (tolleranza 1e-4): se non tornano la modalita' resta bloccata.

Catena delle convenzioni (la stessa del loro driver e del controllo A1/A2 della Fase 0):
    q_urdf   = segno_cal * 2 pi * pos_giri + offset_cal          (policy/joint_calibration.json)
    q_policy = segno_spec * (q_urdf - offset_spec)               (policy_spec.json, hardware)
e al contrario per i bersagli. All'avvio si controlla che gli zeri del file coincidano con la
calibrazione caricata nel server (entro 0,5 gradi), altrimenti niente.

Tappe (vedi claude/39_MODALITA_POLICY.md; niente imbracatura: robot tenuto a mano o a terra su un tappetino):
  1. verifica   : sola lettura, la GUI mostra angoli nelle loro convenzioni, gravita' e giroscopio
  2. prova auto : robot tenuto a mano; parte dopo 10 s, a 10 Nm: un giunto alla volta +5 gradi (controllo
                  sulle letture e attrito da andata e ritorno), poi tutti +-5 gradi, poi ritorno. Si ferma da sola
  3+. a terra   : in piedi; rampa alla loro posa, guadagni della policy, cursore 0..100% (0 = in ombra), comando
Ogni allarme passa dalla seduta del server (accuccia), mai motori molli.
"""
import json
import math
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # 6 dic: numpy su un solo thread (non ruba tempo al ciclo)
import numpy as np

try:                                   # 8 dic: PACE (identificazione attuatori, file del gruppo)
    import astra_pace
except Exception:
    astra_pace = None

try:                                   # 7 dic: SuperMimic (facoltativa: senza il modulo la v1 va avanti uguale)
    import astra_mimic
except Exception:
    astra_mimic = None

CARTELLA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy")
FILE_RETE = "astra_policy_v1.npz"
FILE_SPEC = "policy_spec_v1.json"
FILE_CAL = "joint_calibration.json"

TOLL_RETE = 1e-4            # confronto numpy contro onnxruntime sui 64 vettori di prova
TOLL_ZERI_DEG = 0.5         # zeri del file di calibrazione contro quelli caricati nel server
KP_CONFIG = 2000.0          # Nm/giro: servo.pid_position.kp atteso su ogni moteus
KD_RIF = 45.0               # Nm/(giro/s): unita' di kd_scale nei comandi del server (convertito col kd di config)
DUE_PI = 2.0 * math.pi

# --- protezioni della modalita'
INCL_MAX_DEG = 30.0         # inclinazione del corpo oltre cui si esce (seduta): robot tenuto a mano
INCL_MAX_TERRA_DEG = 20.0   # 6 dic: a terra, in piedi: oltre 20 gradi si siede subito
IMU_VECCHIA_S = 0.1         # IMU non aggiornata da cosi' tanto: si esce
PASSO_MAX_RAD = 0.35        # variazione massima del bersaglio di un giunto in un passo della policy (20 ms)
MARGINE_RAD = 0.03          # i bersagli restano cosi' dentro i limiti dei giunti della policy
CALCOLO_AVVISO_MS = 5.0     # rete piu' lenta di cosi': avviso
CALCOLO_MAX_MS = 15.0       # ... e oltre questo si esce
COMANDO_VECCHIO_S = 0.5     # senza comando dalla GUI per cosi' tanto: comando a zero
COMANDO_MAX = (0.6, 0.3, 0.8)   # vx, vy (m/s), wz (rad/s): primi giorni (la policy accetta 1,0 / 0,5 / 1,0)
ALFA_VEL = 0.5              # 1/s: il cursore cambia al massimo del 50% al secondo
COPPIE = (10.0, 20.0, 30.0) # Nm: tetti scelti dalla GUI (20 per cominciare)

# --- sequenza
RAMPA_S = 2.5               # rampa alla posa della policy e ritorno
TIENI_S = 1.0               # fermo nella posa prima di cambiare guadagni
GUADAGNI_S = 1.0            # passaggio dai guadagni pieni a quelli della policy (e ritorno)
USCITA_ALFA_S = 0.6         # all'uscita il cursore torna a 0 in questo tempo
RIGIDO = (1.0, 1.0)         # kp_scale, kd_scale delle rampe (kp 2000, kd 45)
RIGIDO_COPPIA = 25.0        # come la modalita' corpo

# --- 6 dic sera: sequenze a terra a tempo (Matteo le avvia dal Mac e va vicino al robot; STOP dal telefono)
SEQ_ATTESA_S = 10.0          # tempo per andare vicino al robot e sollevarlo dopo il clic
SEQ_APPOGGIA_S = 10.0        # 6 dic: in aria le gambe vanno nella posa della policy, poi 10 s per appoggiarlo.
                             # A terra i piedi non strisciano: la posa della policy ha i piedi 87 mm piu' dentro per
                             # lato (277 contro 452 mm) e spostarli da appoggiati schiaccerebbe i J1
SEQ_COPPIA = 30.0           # 6 dic sera: 20 -> 30 Nm (quella dell'addestramento). Da fermo il ginocchio usa ~5 Nm; il
                            # tetto conta nei passi di recupero: a 20 Nm il posteriore sinistro ha ceduto
SEQ_SOLLEVA_S = 10.0         # 6 dic: a fine sequenza (o Esci a terra) 10 s per risollevarlo; in aria le gambe tornano
                             # alla posa dell'homing (seduto), poi SEQ_RIAPPOGGIA_S per appoggiarlo e si accuccia
SEQ_RIAPPOGGIA_S = 10.0
SOLLEVATO_GINOCCHIA_NM = 2.5 # media |coppia| dei 4 ginocchi nell'ultimo secondo: sotto = in aria (in piedi >= 3,3 Nm,
                             # black box 2 dic; in aria ~1). Se no: seduta con le anche ferme
SEQ_ACC = (0.4, 0.3, 0.8)    # rampa del comando: m/s^2, m/s^2, rad/s^2 (niente salti: partenza e frenata dolci)
SEQUENZE = {                 # (cursore, comando vx vy wz, secondi); alla fine Esci (torna in piedi nella nostra posa)
    "fermo": [(0.0, (0, 0, 0), SEQ_APPOGGIA_S), (0.0, (0, 0, 0), 20), (0.25, (0, 0, 0), 15), (0.5, (0, 0, 0), 15),
              (1.0, (0, 0, 0), 30)],
    "muovi": [(0.0, (0, 0, 0), SEQ_APPOGGIA_S), (0.0, (0, 0, 0), 5), (0.25, (0, 0, 0), 5), (0.5, (0, 0, 0), 5), (1.0, (0, 0, 0), 8),
              (1.0, (0, 0, 0.3), 4), (1.0, (0, 0, 0), 4), (1.0, (0, 0, -0.3), 4), (1.0, (0, 0, 0), 4),
              (1.0, (0.4, 0, 0), 3), (1.0, (0, 0, 0), 5)],
}
SEQ_NOMI = {"fermo": "step 3, stand still (put down, shadow 20 s, 25%, 50%, 100% for 30 s, 30 N m)",
            "muovi": "step 4 (100%, turn left and right 0.3 rad/s, forward 0.4 m/s for 3 s, stop)"}

# --- 7 dic: SuperMimic a terra, partenza dalla nostra posa in piedi (claude/41_SUPERMIMIC.md). Niente sollevamento:
# la posa 'tieni fermo' (anca ~0, coscia ~38, ginocchio ~-70 gradi) e' a meno di 8 gradi dalla nostra, piedi larghi.
MIMIC_SEQ = {                # (programma, cursore, secondi); alla fine si torna nella nostra posa in piedi (modalita' corpo)
    "fermo": [("fermo", 0.0, 20), ("fermo", 0.25, 15), ("fermo", 0.5, 15), ("fermo", 1.0, 30)],
    "clip": [("fermo", 0.0, 15), ("fermo", 0.25, 10), ("fermo", 0.5, 10), ("fermo", 1.0, 10), ("clip", 1.0, 15)],
}
MIMIC_NOMI = {"fermo": "SuperMimic 'hold still' (shadow 20 s, 25%, 50%, 100% for 30 s)",
              "clip": "SuperMimic still clip (shadow, 25%, 50%, 100%, then stand_006 2.8 s and hold still)"}
MIMIC_GUAD_S = 2.0           # passaggio ai guadagni della policy (e ritorno) piu' lento: a terra con il peso sopra
MIMIC_USCITA_S = 1.5         # cursore a 0 all'uscita
MIMIC_ANCA_MAX_DEG = 22.0    # bersagli delle anche: il fine corsa del J1 e' a 26
MIMIC_RITARDI_MAX = 3        # passi di fila senza l'azione pronta: seduta
MIMIC_CALCOLO_AVVISO_MS = 15.0     # 8 Dec: was 10 ms (7.6 ms median on the robot, warnings filled the log)
MIMIC_COPPIA_ALLARME = 27.0  # Nm su un giunto (tetto 30) per piu' di MIMIC_COPPIA_S: seduta
MIMIC_COPPIA_S = 0.5
# all'uscita si torna in piedi nella nostra posa solo se i piedi non devono stringersi o allargarsi: per ogni asse
# (anteriore, posteriore) la differenza tra le due anche (+ = piede a sinistra per tutte) e' la variazione di larghezza.
# Se no: seduta con le anche ferme, come la v1 il 6 dic. Simulazione: dopo 'tieni fermo' il posteriore resta ~6 gradi
# piu' largo, quindi di solito finira' seduto.
MIMIC_RIENTRO_LARGH_DEG = 3.0    # variazione di larghezza di un asse (gradi d'anca)
MIMIC_RIENTRO_ANCA_DEG = 8.0     # anca piu' lontana dalla nostra posa
MIMIC_RIENTRO_ALTRI_DEG = 15.0   # coscia e ginocchio (con i guadagni morbidi il ginocchio cede di qualche grado)

# --- 8 Dec: PACE actuator identification (group package astra_pace_excitation_2026-12-08). Robot strapped on a box,
# one leg free over the edge sweeps a chirp at the policy gains, the other joints hold where they are.
PACE_SESSIONE = [(s, g) for g in ("FR", "FL", "RR", "RL") for s in ("half", "full", "full")]   # 12 runs
PACE_GAMBA = {"FR": "front right", "FL": "front left", "RR": "rear right", "RL": "rear left"}
PACE_ATTESA_S = 10.0         # after Ready: time to step back from the robot
PACE_RAMPA_S = 2.5           # current pose -> first row of the file (>= 2 s asked)
PACE_TIENI_S = 1.0           # hold before and after the file
PACE_SMORZA_S = 1.5          # damping (kp 0, policy kd) before motors off, after an abort or at the end
PACE_TILT_DEG = 2.0          # trunk tilt change from the start of the run -> abort (strapped down: it must not move)
PACE_COPPIA = 30.0           # torque cap, as the policy
PACE_CAP_S = 0.5             # a joint at >= 95 % of the cap for longer -> abort

# --- movimenti della prova automatica
WIGGLE_DEG = 5.0
WIGGLE_COPPIA = 10.0
WIGGLE_TUTTI_HZ = 0.5
# 6 dic sera: prova automatica col robot tenuto a mano (Matteo): parte dopo AUTO_ATTESA_S, va da sola, si ferma da sola
AUTO_ATTESA_S = 10.0         # tempo per sollevare il robot dopo il clic
AUTO_COPPIA = 10.0           # Nm per tutta la prova
AUTO_ANDATA_S = 0.6          # +5 gradi in 0,6 s (8 gradi/s), fermo AUTO_FERMO_S, ritorno in 0,6 s
AUTO_FERMO_S = 0.4
AUTO_MOSSA_MIN, AUTO_MOSSA_MAX = 1.0, 7.0    # gradi misurati sul giunto mosso (comandati +5). 6 dic sera: 1 grado
                             # basta per verso e "segue"; con i guadagni della policy l'attrito lascia indietro 2-3 gradi
AUTO_RITARDO_AVVISO = 2.5    # gradi: oltre, avviso (non stop): attrito alto da guardare
AUTO_MEDIA_S = 0.15          # coppia media negli ultimi 0,15 s di ogni fermo (attrito da andata e ritorno)
AUTO_ALTRI_MAX = 2.5         # gradi: quanto possono muoversi gli altri giunti mentre se ne muove uno
AUTO_TUTTI_S = 4.0           # +-5 gradi tutti insieme
AUTO_INSEGUE_MAX = 5.0       # gradi: errore massimo bersaglio-misura nel ±5 di tutti

TIPI = ("hip", "thigh", "calf")
DESCRIZIONE_PIU = {          # cosa deve vedere Matteo con +5 gradi nella convenzione della policy
    "hip": "il piede va verso la SINISTRA del robot",
    "thigh": "la gamba ruota all'INDIETRO (piede verso la coda)",
    "calf": "il ginocchio si APRE (la gamba si distende)",
}
NOMI_GAMBE = {"FR": "anteriore destra", "FL": "anteriore sinistra", "RR": "posteriore destra",
              "RL": "posteriore sinistra"}
NOMI_TIPI = {"hip": "anca (J1)", "thigh": "coscia (J2)", "calf": "ginocchio (J3)"}


def _liscio(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


class Rete:
    """MLP 45 -> 512 -> 256 -> 128 -> 12 (ELU), normalizzazione dell'osservazione inclusa."""

    def __init__(self, percorso):
        z = np.load(percorso)
        self.mean, self.std = z["obs_mean"].astype(np.float32), z["obs_std"].astype(np.float32)
        self.W = [z[f"W{i}"].astype(np.float32) for i in range(4)]
        self.b = [z[f"b{i}"].astype(np.float32) for i in range(4)]
        self.sha = str(z["onnx_sha256"])
        self.prove_obs, self.prove_azioni = z["prove_obs"], z["prove_azioni"]

    def __call__(self, obs):
        x = (np.asarray(obs, dtype=np.float32) - self.mean) / self.std
        for i in range(3):
            x = _elu(x @ self.W[i].T + self.b[i])
        return x @ self.W[3].T + self.b[3]

    def autoverifica(self):
        diff = float(np.max(np.abs(self(self.prove_obs) - self.prove_azioni)))
        return diff, diff <= TOLL_RETE


def gravita_corpo(imu):
    """Gravita' vista dal corpo, R^T [0, 0, -1], dall'assetto del pi3hat (mappatura verificata:
    roll_corpo = roll_imu - 180, pitch_corpo = -pitch_imu; lo yaw non conta)."""
    r = math.radians(((imu["roll"] - 180.0 + 180.0) % 360.0) - 180.0)
    p = math.radians(-imu["pitch"])
    return np.array([math.sin(p), -math.cos(p) * math.sin(r), -math.cos(p) * math.cos(r)])


def giroscopio_corpo(imu):
    """rad/s nel sistema del corpo (x avanti, y sinistra, z su): il pi3hat lo da' gia' cosi', in gradi/s."""
    return np.radians([imu["gx"], imu["gy"], imu["gz"]])


def inclinazione_deg(g):
    return math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))


class Policy:
    """Tutto quello che non dipende dal server: file, catena delle convenzioni, osservazione, passo."""

    def __init__(self, cartella=CARTELLA):
        self.errore = ""
        try:
            self.spec = json.load(open(os.path.join(cartella, FILE_SPEC)))
            cal = json.load(open(os.path.join(cartella, FILE_CAL)))
            self.rete = Rete(os.path.join(cartella, FILE_RETE))
        except Exception as e:                       # file mancanti: modalita' bloccata, il server va avanti
            self.errore = f"policy files not read ({type(e).__name__}: {e})"
            return
        sp = self.spec
        self.nomi = list(sp["joints"]["names"])
        self.urdf = list(sp["hardware"]["urdf_joint_names"])
        self.default = np.array(sp["joints"]["default_joint_pos"], dtype=float)
        self.scala = np.array(sp["action"]["scale_per_joint"], dtype=float)
        self.kp = np.array(sp["actuator"]["kp"], dtype=float)
        self.kd = np.array(sp["actuator"]["kd"], dtype=float)
        self.limiti = np.array(sp["joints"]["position_limits"], dtype=float)
        self.segno_spec = np.array(sp["hardware"]["sign"], dtype=float)
        self.offset_spec = np.array(sp["hardware"]["offset"], dtype=float)
        self.dt = float(sp["timing"]["control_dt"])
        assert sp["action"]["formula"].startswith("q_target = default_joint_pos + scale_per_joint * action")
        assert [t["name"] for t in sp["observation"]["terms"]] == [
            "base_ang_vel", "projected_gravity", "velocity_command", "joint_pos_rel", "joint_vel", "last_action"]
        assert int(sp["observation"]["dim"]) == 45 and all(float(t.get("scale", 1.0)) == 1.0
                                                           for t in sp["observation"]["terms"])
        per_urdf = {j["urdf_joint"]: j for j in cal["joints"]}
        self.ids = [int(per_urdf[u]["moteus_id"]) for u in self.urdf]
        self.segno_cal = np.array([float(per_urdf[u]["sign"]) for u in self.urdf])
        self.offset_cal = np.array([float(per_urdf[u]["offset_rad"]) for u in self.urdf])
        self.zero_cal = {int(per_urdf[u]["moteus_id"]): float(per_urdf[u]["zero_reading_deg"]) for u in self.urdf}
        # controllo dei nomi: FR_hip_joint <-> FR_j1 ecc.
        for n, u in zip(self.nomi, self.urdf):
            assert n.split("_")[0] == u.split("_")[0] and TIPI.index(n.split("_")[1]) + 1 == int(u[-1]), (n, u)
        self.tipo = [n.split("_")[1] for n in self.nomi]
        self.gamba = [n.split("_")[0] for n in self.nomi]
        self.diff_rete, ok = self.rete.autoverifica()
        if not ok:
            self.errore = f"the numpy network does not match onnxruntime (diff {self.diff_rete:.2e})"

    # --- convenzioni
    def q_da_giri(self, giri):
        """giri dei moteus (ordine della policy) -> angoli della policy (rad)."""
        q_urdf = self.segno_cal * DUE_PI * np.asarray(giri, dtype=float) + self.offset_cal
        return self.segno_spec * (q_urdf - self.offset_spec)

    def dq_da_giri_s(self, giri_s):
        return self.segno_spec * self.segno_cal * DUE_PI * np.asarray(giri_s, dtype=float)

    def giri_da_q(self, q):
        q_urdf = self.offset_spec + self.segno_spec * np.asarray(q, dtype=float)
        return self.segno_cal * (q_urdf - self.offset_cal) / DUE_PI

    def scale_guadagni(self, fattore=1.0):
        """kp_scale (su 2000 Nm/giro) e kd_scale nelle unita' del server (frazione di KD_RIF)."""
        return self.kp * DUE_PI / KP_CONFIG * fattore, self.kd * DUE_PI / KD_RIF * fattore

    def osservazione(self, giro, grav, comando, q, dq, ultima):
        return np.concatenate([giro, grav, comando, np.asarray(q) - self.default, dq, ultima]).astype(np.float32)

    def bersaglio(self, azione):
        return self.default + self.scala * np.asarray(azione, dtype=float)

    def dentro_limiti(self, q):
        lo, hi = self.limiti[:, 0] + MARGINE_RAD, self.limiti[:, 1] - MARGINE_RAD
        return np.minimum(hi, np.maximum(lo, q))


class Controllore:
    """La modalita' dentro il server. Usa lo stato del server (letture, IMU, calibrazione, seduta)."""

    def __init__(self, stato, cartella=CARTELLA, ik_segno=None):
        self.st = stato
        self.ik_segno = ik_segno or {}     # IK_SEGNO del server: verso del giunto -> verso canonico (= URDF)
        self.pol = Policy(cartella)
        self.verifica = False           # tappa 1: calcoli per la GUI anche da disarmato
        self.m = None                   # modalita' attiva (dict) o None
        self.comando = np.zeros(3)
        self.t_comando = 0.0
        self.coppia = 20.0
        self.alfa_voluto = 0.0
        self.ultimo_passo = {}          # per GUI e black box
        self.registro = None            # riga per la black box (stringhe)
        self.pace = None                # 8 Dec: PACE files, loaded in a thread (never while armed)
        self.pace_errore = ""
        self.pace_riprendi = 0          # session step to resume from after an abort (disarm)
        self.pace_esiti = []            # results of the runs of this server start
        if astra_pace is None:
            self.pace_errore = "module astra_pace missing"
        else:
            try:
                self.pace = astra_pace.Pace(self.pol)
            except Exception as e:
                self.pace_errore = f"PACE not started ({type(e).__name__}: {e})"
        self.mimic = None               # 7 dic: SuperMimic, caricata in un thread (mai da armato)
        self.mimic_errore = ""
        self._mimic_id = 0
        if astra_mimic is None:
            self.mimic_errore = "module astra_mimic missing"
        else:
            try:
                self.mimic = astra_mimic.Mimic()
            except Exception as e:
                self.mimic_errore = f"SuperMimic not started ({type(e).__name__}: {e})"

    # ---------------------------------------------------------------- controlli all'avvio
    def blocco(self, appeso):
        """'' se si puo' partire, altrimenti il motivo."""
        st = self.st
        if self.pol.errore:
            return self.pol.errore
        if not st.cal:
            return "joint calibration missing"
        for mid, z in self.pol.zero_cal.items():
            zs = st.cal["zeri"].get(mid)
            if zs is None or abs(zs - z) > TOLL_ZERI_DEG:
                return (f"the zero of joint {mid} in the server ({zs}) does not match the policy file ({z}): "
                        "redo policy/joint_calibration.json")
        for i, mid in enumerate(self.pol.ids):
            # catena dei segni: segno del file (URDF) = IK_SEGNO x verso della prova del 12 nov
            atteso = self.ik_segno.get(mid, 0) * int(st.cal["versi"].get(mid, 0))
            if atteso != self.pol.segno_cal[i]:
                return (f"sign chain inconsistent on joint {mid}: file {self.pol.segno_cal[i]:+.0f}, "
                        f"IK_SEGNO x verso {atteso:+d}")
        if st.fase != "armato":
            return "ARMED needed"
        if st.micro or st.verso or st.home or st.pj3 or st.caduta or st.peso or st.trotto or st.seduta:
            return "another test or movement is running"
        if not (st.home_esito and st.home_esito[0]):
            return "a successful homing to zero is needed"
        if st.esclusi:
            return "some joints are stopped for an anomaly"
        for mid in self.pol.ids:
            kp = (st.cfg.get(mid) or {}).get("servo.pid_position.kp")
            if kp is None or abs(kp - KP_CONFIG) > 1.0:
                return f"config kp of moteus {mid} = {kp}, expected {KP_CONFIG:.0f}"
        kp_s, kd_s = self.pol.scale_guadagni()
        for i, mid in enumerate(self.pol.ids):        # kd effettivo: il moteus taglia kd_scale a kp_scale
            kd_vero = kd_s[i] * KD_RIF / st.kd_cfg(mid)
            if kd_vero > kp_s[i] + 1e-9:
                return f"config kd of moteus {mid} too low ({st.kd_cfg(mid):.0f}): it would need kd_scale > kp_scale"
        if not st.imu:
            return "IMU missing"
        g = gravita_corpo(st.imu)
        if inclinazione_deg(g) > 15.0:
            return f"the body is tilted {inclinazione_deg(g):.0f} deg"
        if appeso:
            if st.ik:
                return "held: first exit the body mode (start from the homing pose)"
        else:
            ik = st.ik
            if not (ik and ik.get("modo", "corpo") == "corpo" and ik.get("fase") == "attiva"
                    and not any(ik.get(k) for k in ("show", "riassesta", "assesta", "attrito", "poi_trotto",
                                                     "poi_siedi", "poi_show"))):
                return "on the floor: the robot must be standing (body mode on, no movement running)"
            p = st.posa_in_piedi()
            if not all(abs(ik["set"][k] - v) < 2.0 for k, v in p.items()):
                return "on the floor: first Standing pose"
        return ""

    # ---------------------------------------------------------------- letture
    def letture(self):
        """(q, dq) nella convenzione della policy dalle ultime letture, o None se ne manca una."""
        st = self.st
        giri, vel = [], []
        for mid in self.pol.ids:
            u = st.ultimo.get(mid)
            if not u or u.get("pos") is None or st.muto.get(mid, 0) > 0:
                return None
            giri.append(u["pos"])
            vel.append(u.get("vel") or 0.0)
        return self.pol.q_da_giri(giri), self.pol.dq_da_giri_s(vel)

    def stato_verifica(self):
        """Tappa 1 (anche da disarmato): angoli della policy, differenza dalla sua posa, gravita', giroscopio."""
        if self.pol.errore:
            return {"errore": self.pol.errore}
        lq = self.letture()
        imu = self.st.imu
        out = {"nomi": self.pol.nomi, "default_deg": np.degrees(self.pol.default).round(1).tolist()}
        if lq:
            out["q_deg"] = np.degrees(lq[0]).round(1).tolist()
            out["dq_deg_s"] = np.degrees(lq[1]).round(1).tolist()
        if imu:
            g = gravita_corpo(imu)
            out["gravita"] = g.round(3).tolist()
            out["giro_rad_s"] = giroscopio_corpo(imu).round(3).tolist()
            out["inclinazione_deg"] = round(inclinazione_deg(g), 1)
        return out

    # ---------------------------------------------------------------- comandi dalla GUI
    def avvia_auto(self):
        """Prova automatica a mano: conto alla rovescia, poi avvio appeso a 10 Nm, verso di ogni giunto controllato
        sulle letture, +-5 gradi di tutti, uscita. Al primo controllo che non torna: Esci (ritorno alla posa)."""
        if self.m:
            return self.st.dici("Automatic test: the policy is already active")
        motivo = self.blocco(True)
        if motivo:
            return self.st.dici("Automatic test refused: " + motivo)
        self.m = {"fase": "conto", "t0": time.monotonic()}
        self.st.dici(f"Automatic test: starts in {AUTO_ATTESA_S:.0f} s. Lift the robot (feet at least 50 cm "
                     "off the floor and away from hands and body) and hold it level")
        self.st.bb_auto("policy: prova automatica")

    def _prossimo_auto(self, ora):
        m, a = self.m, self.m["auto"]
        if a["fase"] == "verso":
            m["wiggle"] = {"tipo": "verso", "t0": ora, "i": 0, "fase": "andata", "q_base": m["q_tieni"].copy(),
                           "q_ini": None}
            a["fase"] = "tutti_dopo"
            self.st.dici("Automatic test: one joint at a time, +5 deg")
        elif a["fase"] == "tutti_dopo":
            m["wiggle"] = {"tipo": "tutti", "t0": ora, "fase": "tutti", "q_base": m["q_tieni"].copy(), "err_max": 0.0}
            a["fase"] = "fine_dopo"
            self.st.dici(f"Automatic test: all joints +-5 deg for {AUTO_TUTTI_S:.0f} s")
        elif a["fase"] == "fine_dopo":
            a["fase"] = "finita"
            av = a.get("avvisi") or []
            self.st.dici("Automatic test PASSED: 12/12 directions right, all joints follow"
                         + (f" (attrito alto: {', '.join(av)})" if av else "") + ". Esco")
            self._riepilogo()
            self.esci("prova automatica finita")

    def avvia_sequenza(self, nome):
        """Sequenza a tempo: conto alla rovescia (Matteo solleva il robot), in aria le gambe vanno nella posa della
        policy, 10 s per appoggiarlo, poi passi a tempo a terra (cursore e comando con rampa), poi seduta con le anche
        ferme. Sicurezze: inclinazione 30 gradi in mano, 20 a terra, IMU, letture, calcolo -> seduta."""
        if nome not in SEQUENZE:
            return self.st.dici(f"Unknown sequence: {nome}")
        if self.m:
            return self.st.dici("Sequence: the policy is already active")
        motivo = self.blocco(True)
        if motivo:
            return self.st.dici("Sequence refused: " + motivo)
        self.m = {"fase": "conto", "t0": time.monotonic(), "seq_nome": nome}
        durata = sum(p[2] for p in SEQUENZE[nome]) + RAMPA_S + TIENI_S + GUADAGNI_S + 5
        self.st.dici(f"Sequence {SEQ_NOMI[nome]}: in {SEQ_ATTESA_S:.0f} s the legs move. Lift it and hold it "
                     f"level; when they stop you have {SEQ_APPOGGIA_S:.0f} s to put it down. Takes ~{durata:.0f} s; STOP "
                     "anche dal telefono")
        self.st.bb_auto("policy: sequenza " + nome)

    def _seq_solleva(self, ora, motivo="sequenza finita"):
        """Fine a terra: policy ferma (in ombra), Matteo lo risolleva; poi in aria le gambe tornano seduto."""
        m, sq = self.m, self.m["seq"]
        self.comando = np.zeros(3)
        self.alfa_voluto = 0.0
        sq.update(solleva=ora, coppie=[], k=len(SEQUENZE[sq["nome"]]))
        m["in_mano"] = True                            # inclinazione: limite di quando e' in mano
        self.st.dici(f"{motivo.capitalize()}: LIFT IT now ({SEQ_SOLLEVA_S:.0f} s), then the legs go back to sitting in the air")

    def _passo_seq(self, ora):
        m, sq = self.m, self.m["seq"]
        passi = SEQUENZE[sq["nome"]]
        if sq.get("solleva") is not None:              # in attesa che venga risollevato
            u = [abs(float((self.st.ultimo.get(mid) or {}).get("torque") or 0.0))
                 for i, mid in enumerate(self.pol.ids) if self.pol.tipo[i] == "calf"]
            sq["coppie"].append((ora, sum(u) / len(u)))
            if ora - sq["solleva"] >= SEQ_SOLLEVA_S:
                ultimo = [c for t, c in sq["coppie"] if ora - t <= 1.0]
                media = sorted(ultimo)[len(ultimo) // 2] if ultimo else 99.0
                m["seq"] = dict(sq, fine=True, solleva=None)
                if media < SOLLEVATO_GINOCCHIA_NM:
                    m["appeso"] = True                 # in aria: Esci normale, le gambe tornano seduto
                    m["riappoggia"] = True
                    return self.esci(f"sollevato, ginocchia {media:.1f} Nm")
                self.st.dici(f"It does not look lifted (knees {media:.1f} N m): sitting down with the hips fixed")
                return self.st.accuccia("richiesto dalla GUI (end of policy on the floor: sit with the hips fixed)")
            return
        if sq["k"] < 0 or ora - sq["t0"] >= passi[sq["k"]][2]:
            sq["k"] += 1
            sq["t0"] = ora
            if sq["k"] >= len(passi):
                return self._seq_solleva(ora)
            a, c, dur = passi[sq["k"]]
            self.alfa_voluto = a
            sq["cmd"] = np.array(c, dtype=float)
            if sq["k"] == 0:
                return self.st.dici(f"Sequence: legs in the policy pose. PUT IT DOWN on the mat now "
                                    f"({dur:.0f} s)")
            if sq["k"] == 1:
                m["appeso"] = False                    # da qui a terra: inclinazione massima 20 gradi
            self.st.dici(f"Sequence {sq['k'] + 1}/{len(passi)}: weight {a * 100:.0f}%"
                         + (f", comando vx {c[0]:.1f} vy {c[1]:.1f} wz {c[2]:.1f}" if any(c) else ", fermo")
                         + f" per {dur} s")
        # comando con rampa verso quello del passo (frenata dolce)
        passo = np.array(SEQ_ACC) * 0.0067                      # un giro del ciclo (150 Hz)
        self.comando = self.comando + np.clip(sq["cmd"] - self.comando, -passo, passo)
        self.t_comando = ora

    def _riepilogo(self):
        """Attrito misurato per tipo di giunto (nella black box come evento): il dato per il modello del gruppo."""
        es = (self.m.get("auto") or {}).get("esiti") or []
        for tipo, nome in (("hip", "anche"), ("thigh", "cosce"), ("calf", "ginocchia")):
            v = [e for e in es if e[0].split("_")[1] == tipo]
            if v:
                self.st.dici(f"Summary {nome} (FR, FL, RR, RL): friction "
                             f"{', '.join('—' if e[4] is None else f'{e[4]:.1f}' for e in v)} N m, load "
                             f"{', '.join('—' if e[6] is None else f'{e[6]:+.1f}' for e in v)} N m, lag "
                             f"{', '.join(f'{e[5]:.1f}' for e in v)} deg")

    def _auto_fallita(self, testo):
        self.m["wiggle"] = None
        if self.m.get("auto"):
            self.m["auto"]["fase"] = "fallita"
        self.st.dici("Automatic test STOPPED: " + testo + ". Exiting slowly to the start pose")
        self.st.bb_auto("policy: prova automatica fermata")
        self._riepilogo()
        self.esci("prova automatica fermata")

    # ---------------------------------------------------------------- 7 dic: SuperMimic
    def blocco_mimic(self):
        if self.mimic is None:
            return self.mimic_errore
        if self.mimic.stato != "pronta":
            return self.mimic.errore if self.mimic.stato == "errore" else "SuperMimic loading"
        return self.blocco(False)

    def avvia_mimic(self, nome):
        """Sequenza SuperMimic a terra: robot in piedi nella nostra posa (modalita' corpo). Dopo il conto alla rovescia
        prende la posa che ha, passa ai guadagni della policy, ombra, 25-50-100%, poi torna in piedi nella nostra posa."""
        if nome not in MIMIC_SEQ:
            return self.st.dici(f"SuperMimic: unknown sequence {nome}")
        if self.m:
            return self.st.dici("SuperMimic: the policy is already active")
        motivo = self.blocco_mimic()
        if motivo:
            return self.st.dici("SuperMimic refused: " + motivo)
        self.m = {"fase": "conto", "t0": time.monotonic(), "mimic_nome": nome}
        durata = sum(p[2] for p in MIMIC_SEQ[nome]) + 3.5 + 2 * MIMIC_GUAD_S + MIMIC_USCITA_S + RAMPA_S
        self.st.dici(f"{MIMIC_NOMI[nome]}: starts in {SEQ_ATTESA_S:.0f} s, the robot stays standing on the floor. Takes "
                     f"~{durata:.0f} s, then back to our standing pose. STOP also from the phone")
        self.st.bb_auto("mimic: sequenza " + nome)

    def _avvia_mimic(self, nome):
        st = self.st
        motivo = self.blocco_mimic()
        if motivo:
            return st.dici("SuperMimic cancelled: " + motivo)
        lq = self.letture()
        if lq is None:
            return st.dici("SuperMimic cancelled: a joint reading is missing")
        gs = st.giunti
        if not all(mid in gs for mid in self.pol.ids):
            return st.dici("SuperMimic cancelled: the body-mode targets are missing")
        q_corpo = self.pol.q_da_giri([gs[mid]["giri"] for mid in self.pol.ids])
        self.mimic.calc.risultato()                      # via un eventuale esito vecchio
        self.coppia, self.alfa_voluto, self.comando = SEQ_COPPIA, 0.0, np.zeros(3)
        self.m = {"fase": "rampa", "t0": time.monotonic(), "appeso": False, "q_inizio": lq[0].copy(),
                  "q_tieni": q_corpo.copy(), "bersaglio": lq[0].copy(), "alfa": 0.0, "guad": 0.0,
                  "ik_salvato": st.ik, "giunti_salvati": st.giunti, "ultima": np.zeros(12),
                  "q_policy": q_corpo.copy(), "t_passo": None, "passi": 0, "tagli_limite": 0, "tagli_passo": 0,
                  "calcolo_ms": 0.0, "imu0": dict(st.imu), "t_imu": time.monotonic(), "imu_ultima": st.imu,
                  "wiggle": None, "q_ritorno": q_corpo.copy(), "guad_s": MIMIC_GUAD_S, "uscita_s": MIMIC_USCITA_S,
                  "rampa_s": 0.5,
                  "mimic": {"nome": nome, "passo": -1, "t0": None, "prog": "fermo", "k": 0, "storia": np.zeros((10, 42)),
                            "attesa": None, "ritardi": 0, "ritardi_tot": 0, "calcolo_max": 0.0, "t_coppia": None,
                            "coppia_max": 0.0}}
        st.ik, st.giunti = None, {}
        st.dici(f"SuperMimic: taking the current pose, then switching to the policy gains in {MIMIC_GUAD_S:.0f} s "
                f"(torque cap {SEQ_COPPIA:.0f} N m)")
        st.bb_auto("mimic: inizio")

    def _limiti_mimic(self, q):
        q = self.pol.dentro_limiti(q)
        a = math.radians(MIMIC_ANCA_MAX_DEG)
        for i, t in enumerate(self.pol.tipo):
            if t == "hip":
                q[i] = max(-a, min(a, q[i]))
        return q

    def _passo_mimic(self, ora, q, dq, g):
        """Il ciclo consegna l'osservazione al thread ogni 20 ms e applica l'azione appena torna (5 ms sul Pi)."""
        m, mm, calc = self.m, self.m["mimic"], self.mimic.calc
        e = calc.risultato()
        if e is not None and mm["attesa"] is not None and e[0] == mm["attesa"][0]:
            _, a, ms = e
            mm["attesa"] = None
            if not np.all(np.isfinite(a)):
                return self.st.accuccia("SuperMimic: invalid network output")
            m["calcolo_ms"] = max(m["calcolo_ms"] * 0.98, ms)
            mm["calcolo_max"] = max(mm["calcolo_max"], ms)
            if ms > MIMIC_CALCOLO_AVVISO_MS:
                self.st.dici(f"SuperMimic: slow compute ({ms:.1f} ms)", "avviso")
            mm["ritardi"] = 0
            m["ultima"] = a
            nuovo = astra_mimic.Q0 + astra_mimic.SCALA * a
            limitato = self._limiti_mimic(nuovo.copy())
            m["tagli_limite"] += int(np.sum(np.abs(limitato - nuovo) > 1e-9))
            passo = np.clip(limitato - m["q_policy"], -PASSO_MAX_RAD, PASSO_MAX_RAD)
            m["tagli_passo"] += int(np.sum(np.abs(passo - (limitato - m["q_policy"])) > 1e-9))
            m["q_policy"] = m["q_policy"] + passo
            m["passi"] += 1
            riga = mm["storia"][-1]
            self.registro = [f"mimic:{mm['prog']}:{mm['k']}", f"policy:{m['fase']}:{m['alfa']:.2f}",
                             ";".join(f"{x:.4f}" for x in a),
                             ";".join(f"{x:.4f}" for x in riga) + f";ms={ms:.2f};ritardi={mm['ritardi_tot']}",
                             ";".join(f"{x:.4f}" for x in m["q_policy"])]
            self.ultimo_passo = {"azione_max": float(np.max(np.abs(a))), "comando": [0.0, 0.0, 0.0]}
        if m["t_passo"] is not None and ora - m["t_passo"] < self.pol.dt - 0.0035:
            return
        m["t_passo"] = ora
        if mm["attesa"] is not None:                    # l'azione del passo prima non e' ancora tornata
            mm["ritardi"] += 1
            mm["ritardi_tot"] += 1
            if mm["ritardi"] >= MIMIC_RITARDI_MAX:
                return self.st.accuccia(f"SuperMimic: network late for {mm['ritardi']} steps in a row")
            return
        riga = np.concatenate([q - astra_mimic.Q0, dq, giroscopio_corpo(self.st.imu), g, m["ultima"]])
        mm["storia"] = np.vstack([mm["storia"][1:], riga])
        s = mm["storia"]
        oh = np.concatenate([s[:, :12].ravel(), s[:, 12:24].ravel(), s[:, 24:27].ravel(), s[:, 27:30].ravel(),
                             s[:, 30:42].ravel()]).astype(np.float32)
        self._mimic_id += 1
        fissa = self.mimic.programmi[mm["prog"]].parte(mm["k"])
        if not calc.consegna(self._mimic_id, fissa, oh):
            mm["ritardi"] += 1
            mm["ritardi_tot"] += 1
            if mm["ritardi"] >= MIMIC_RITARDI_MAX:
                return self.st.accuccia("SuperMimic: network thread busy")
            return
        mm["attesa"] = (self._mimic_id, ora)
        mm["k"] += 1

    def _seq_mimic(self, ora):
        m, mm = self.m, self.m["mimic"]
        passi = MIMIC_SEQ[mm["nome"]]
        if mm["passo"] < 0 or ora - mm["t0"] >= passi[mm["passo"]][2]:
            mm["passo"] += 1
            mm["t0"] = ora
            if mm["passo"] >= len(passi):
                mm["passo"] = len(passi) - 1
                return self.esci("sequenza finita")
            prog, a, dur = passi[mm["passo"]]
            if prog != mm["prog"]:
                mm["prog"], mm["k"] = prog, 0
            self.alfa_voluto = a
            self.st.dici(f"SuperMimic {mm['passo'] + 1}/{len(passi)}: weight {a * 100:.0f}%"
                         + (" (shadow)" if a == 0 else "")
                         + (", clip stand_006 then hold still" if prog == "clip" else ", hold still") + f" for {dur} s")
        # coppie: sopra MIMIC_COPPIA_ALLARME per piu' di MIMIC_COPPIA_S -> seduta
        cm = max(abs(float((self.st.ultimo.get(mid) or {}).get("torque") or 0.0)) for mid in self.pol.ids)
        mm["coppia_max"] = max(mm["coppia_max"], cm)
        if cm >= MIMIC_COPPIA_ALLARME:
            if mm["t_coppia"] is None:
                mm["t_coppia"] = ora
            elif ora - mm["t_coppia"] >= MIMIC_COPPIA_S:
                return self.st.accuccia(f"SuperMimic: torque {cm:.0f} N m for more than {MIMIC_COPPIA_S} s")
        else:
            mm["t_coppia"] = None

    # ---------------------------------------------------------------- 8 Dec: PACE
    def pace_attivo(self):
        return bool(self.m and self.m.get("pace"))

    def blocco_pace(self):
        if self.pace is None:
            return self.pace_errore
        if self.pace.stato != "pronta":
            return self.pace.errore if self.pace.stato in ("errore", "assente") else "PACE files loading"
        return self.blocco(True)

    def avvia_pace(self, dry=False):
        """Guided session. Arm on the floor as usual (homing), then Start: all joints stay stiff in the homing pose,
        put the robot on the table; for each run the server says which leg must hang free over the edge."""
        if self.m:
            return self.st.dici("PACE: something else is running")
        motivo = self.blocco_pace()
        if motivo:
            return self.st.dici("PACE refused: " + motivo)
        k = self.pace_riprendi if self.pace_riprendi < len(PACE_SESSIONE) else 0
        st = self.st
        lq = self.letture()
        if lq is None:
            return st.dici("PACE refused: a joint reading is missing")
        gs = st.giunti or {}
        if all(mid in gs for mid in self.pol.ids):          # the stiff hold after ARM (homing pose)
            q_home = self.pol.q_da_giri([gs[mid]["giri"] for mid in self.pol.ids])
        else:
            q_home = lq[0].copy()
        self.coppia, self.alfa_voluto = PACE_COPPIA, 0.0
        self.m = {"fase": "pace_posiziona", "t0": time.monotonic(), "alfa": 0.0,
                  "pace": {"k": k, "dry": bool(dry), "file": None, "q_home": q_home, "bersaglio": q_home.copy(), "g0": None,
                           "campioni": [], "t_cap": None, "motivo": "", "gamba_prima": None,
                           "fine_sessione": False}}
        self.registro = None
        st.ik, st.giunti = None, {}
        st.dici(f"PACE session {'(DRY RUN, no torque) ' if dry else ''}started at run {k + 1}/{len(PACE_SESSIONE)}: "
                "all joints held stiff in the homing pose (as after ARM). Put the robot on the table (the body must "
                "not move: strap or weight if needed)")
        st.bb_auto("pace: session start")
        self._pace_istruzione()

    def _pace_istruzione(self):
        p = self.m["pace"]
        s, g = PACE_SESSIONE[p["k"]]
        n_full = sum(1 for x in PACE_SESSIONE[:p["k"] + 1] if x == (s, g))
        stessa = p["gamba_prima"] == g
        p["istruzione"] = (f"Run {p['k'] + 1}/{len(PACE_SESSIONE)}: leg {g} ({PACE_GAMBA[g]}), {s} set"
                           + (f" #{n_full}" if s == "full" else "") + ". "
                           + (f"Same leg: check {g} is still free and nothing touches it, then press Ready."
                              if stessa else
                              f"SET LEG {g}: move the robot on the table so the {PACE_GAMBA[g]} leg hangs free over the edge "
                              "(body still), move the leg by hand through its range (no contact), then press Ready."))
        self.st.dici("PACE: " + p["istruzione"])

    def pace_pronto(self):
        m = self.m
        if not self.pace_attivo() or m["fase"] != "pace_posiziona":
            return self.st.dici("PACE: Ready ignored (not waiting for it)")
        m["fase"], m["t0"] = "pace_conto", time.monotonic()
        s, g = PACE_SESSIONE[m["pace"]["k"]]
        self.st.dici(f"PACE: leg {g} {s} starts in {PACE_ATTESA_S:.0f} s. Step back; STOP on the phone")

    def pace_salta(self):
        m = self.m
        if not self.pace_attivo() or m["fase"] not in ("pace_posiziona", "pace_conto"):
            return self.st.dici("PACE: Skip only while waiting")
        p = m["pace"]
        self.pace_esiti.append({"run": p["k"] + 1, "file": "/".join(PACE_SESSIONE[p["k"]]), "result": "skipped"})
        p["k"] += 1
        self.pace_riprendi = p["k"]
        m["fase"], m["t0"] = "pace_posiziona", time.monotonic()
        if p["k"] >= len(PACE_SESSIONE):
            return self.pace_interrompi("session finished", fine=True)
        self._pace_istruzione()

    def pace_interrompi(self, motivo, fine=False):
        """Abort (STOP, fault, tilt, torque) or end: damping on all joints, then motors off (read-only).
        Never the sit-down: on a box it would push the legs into the box."""
        m = self.m
        if not self.pace_attivo() or m["fase"] == "pace_smorza":
            return
        p = m["pace"]
        if m["fase"] in ("pace_rampa", "pace_tieni", "pace_play", "pace_fine") and p["file"] is not None:
            self.pace_esiti.append({"run": p["k"] + 1, "file": p["file"].nome, "dry": p["dry"],
                                    "result": f"aborted: {motivo}"})
            self.st.dici(f"PACE end {p['file'].nome} (aborted: {motivo})", "pace")
        p["motivo"], p["fine_sessione"] = motivo, fine
        m["fase"], m["t0"] = "pace_smorza", time.monotonic()
        self.st.dici(f"PACE: {motivo}. Damping {PACE_SMORZA_S:.1f} s, then motors off")
        self.st.bb_auto("pace: " + motivo, subito=not fine)

    def _aggiorna_pace(self, ora):
        m, st, p = self.m, self.st, self.m["pace"]
        f, t = m["fase"], ora - m["t0"]
        if f == "pace_smorza":
            if t >= PACE_SMORZA_S:
                motivo = p["motivo"]
                self.m = None
                st._fine(f"PACE: motors off ({motivo})")
            return
        if f == "pace_posiziona":
            return
        if f == "pace_conto":
            if t < PACE_ATTESA_S:
                return
            s, g = PACE_SESSIONE[p["k"]]
            fp = self.pace.file[(s, g)]
            lq = self.letture()
            if lq is None or not st.imu:
                return self.pace_interrompi("joint reading or IMU missing at start")
            p.update(file=fp, g0=gravita_corpo(st.imu), campioni=[], t_cap=None, q_start=lq[0].copy(), gamba_prima=g)
            p["bersaglio"] = p["q_home"].copy()
            p["bersaglio"][fp.mobili] = lq[0][fp.mobili]
            m["fase"], m["t0"] = "pace_rampa", ora
            m["imu_ultima"], m["t_imu"] = st.imu, ora
            st.dici(f"PACE start {fp.nome}{' (dry run)' if p['dry'] else ''}", "pace")
            st.dici(f"PACE: ramp {PACE_RAMPA_S:.1f} s to the first row, hold {PACE_TIENI_S:.0f} s, {fp.durata:.0f} s "
                    "sweep" + (" (dry run: zero gains, the leg hangs)" if p["dry"] else ""))
            return
        # --- active phases: checks
        lq = self.letture()
        if lq is None:
            return self.pace_interrompi("a joint reading is missing")
        if st.imu is not m.get("imu_ultima"):
            m["imu_ultima"], m["t_imu"] = st.imu, ora
        if not st.imu or ora - m.get("t_imu", ora) > IMU_VECCHIA_S:
            return self.pace_interrompi("IMU not updating")
        q = lq[0]
        g = gravita_corpo(st.imu)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(g @ p["g0"]) /
                                                   (np.linalg.norm(g) * np.linalg.norm(p["g0"]) + 1e-12)))))
        if ang > PACE_TILT_DEG:
            return self.pace_interrompi(f"trunk tilt changed {ang:.1f} deg (limit {PACE_TILT_DEG:.0f}): it is moving")
        tau = np.array([abs(float((st.ultimo.get(mid) or {}).get("torque") or 0.0)) for mid in self.pol.ids])
        if not p["dry"] and tau.max() >= 0.95 * PACE_COPPIA:
            if p["t_cap"] is None:
                p["t_cap"] = ora
            elif ora - p["t_cap"] > PACE_CAP_S:
                i = int(np.argmax(tau))
                return self.pace_interrompi(f"{self.pol.nomi[i]} at the torque cap for > {PACE_CAP_S} s")
        else:
            p["t_cap"] = None
        fp = p["file"]
        mob = fp.mobili if fp is not None else []
        if f == "pace_rampa":
            u = _liscio(min(1.0, t / PACE_RAMPA_S))
            b = p["q_home"].copy()
            b[mob] = p["q_start"][mob] + (fp.q[0][mob] - p["q_start"][mob]) * u
            p["bersaglio"] = b
            if t >= PACE_RAMPA_S:
                m["fase"], m["t0"] = "pace_tieni", ora
        elif f == "pace_tieni":
            if t >= PACE_TIENI_S:
                m["fase"], m["t0"] = "pace_play", ora
        elif f == "pace_play":
            tf = min(t, fp.durata)
            b = p["q_home"].copy()
            b[mob] = fp.a(tf)[mob]
            p["bersaglio"] = b
            p["tf"] = tf
            p["campioni"].append((ora, q.copy(), b.copy(), np.array(
                [float((st.ultimo.get(mid) or {}).get("torque") or 0.0) for mid in self.pol.ids]), g.copy()))
            if t >= fp.durata:
                m["fase"], m["t0"] = "pace_fine", ora
        elif f == "pace_fine":
            if t >= PACE_TIENI_S:
                ris = astra_pace.riassunto(p["campioni"], fp.mobili, self.pol.nomi, PACE_COPPIA)
                ris.update(run=p["k"] + 1, file=fp.nome, dry=p["dry"], result="completed")
                self.pace_esiti.append(ris)
                p["ultimo"] = ris
                st.dici(f"PACE end {fp.nome} (completed)", "pace")
                testo = "; ".join(f"{j['joint']} rms {j['track_rms_deg']} deg, peak {j['peak_torque_nm']} N m"
                                  for j in ris.get("joints", []))
                st.dici(f"PACE end {fp.nome} (completed{', dry run' if p['dry'] else ''}): trunk moved "
                        f"{ris.get('tilt_deg')} deg, {ris.get('rows_per_s')} rows/s. {testo}"
                        + (". FLAGS: " + " | ".join(ris["flags"]) if ris["flags"] else ". No flags"))
                st.bb_auto(f"pace: end {fp.nome}")
                p["campioni"] = []
                p["mob_rientro"] = list(mob)
                p["q_rientro0"] = q.copy()
                p["file"] = None
                if ris["ok"] and not p["dry"]:
                    p["k"] += 1
                self.pace_riprendi = p["k"]
                m["fase"], m["t0"] = "pace_rientro", ora       # the leg goes back to the homing pose, then stiff
                if p["k"] >= len(PACE_SESSIONE):
                    p["fine_dopo_rientro"] = True
                if not ris["ok"]:
                    st.dici("PACE: the run has flags: fix the cause (usually the strap) and press Ready to repeat it, "
                            "or Skip", "avviso")
                elif p["dry"]:
                    st.dici("PACE dry run: press Ready to repeat it or End; the dry run does not advance the session")
                if p["k"] < len(PACE_SESSIONE):
                    self._pace_istruzione()
        elif f == "pace_rientro":
            mr = p.get("mob_rientro", [])
            u = _liscio(min(1.0, t / PACE_RAMPA_S))
            b = p["q_home"].copy()
            b[mr] = p["q_rientro0"][mr] + (p["q_home"][mr] - p["q_rientro0"][mr]) * u
            p["bersaglio"] = b
            if t >= PACE_RAMPA_S:
                p["bersaglio"] = p["q_home"].copy()
                m["fase"], m["t0"] = "pace_posiziona", ora
                if p.get("fine_dopo_rientro"):
                    return self.pace_interrompi("session finished: 12/12 runs", fine=True)

    def _comandi_pace(self):
        m, st, p = self.m, self.st, self.m["pace"]
        kp_p, kd_p = self.pol.scale_guadagni()
        smorza = m["fase"] == "pace_smorza"                    # only after an abort / at the end
        b = None if smorza else p["bersaglio"]
        f_ = m["fase"]
        if f_ in ("pace_rampa", "pace_tieni", "pace_play", "pace_fine") and p.get("file") is not None:
            mob = set(p["file"].mobili)                         # the sweeping leg: policy gains (dry: zero)
            zero = p["dry"]
        elif f_ == "pace_rientro":
            mob, zero = set(p.get("mob_rientro", [])), False   # back to the homing pose at the policy gains
        else:
            mob, zero = set(), False                            # everything stiff in the homing pose
        p["tf_cmd"] = p.get("tf", 0.0) if m["fase"] == "pace_play" else None   # file time of THIS command (log)
        giri = self.pol.giri_da_q(b) if b is not None else None
        c = {}
        for i, mid in enumerate(self.pol.ids):
            if mid in st.esclusi:
                continue
            if smorza:                                   # damping: position ignored (kp 0)
                pos = (st.ultimo.get(mid) or {}).get("pos")
                if pos is None:
                    continue
                c[mid] = ("pos", float(pos), dict(velocity=0.0, maximum_torque=PACE_COPPIA, feedforward_torque=0.0,
                                                  kp_scale=0.0, kd_scale=float(kd_p[i]),
                                                  velocity_limit=-1.0, accel_limit=-1.0))
                continue
            gr, (lo, hi) = st.gradi(mid, float(giri[i])), st.corsa(mid)
            if not lo <= gr <= hi:
                p["tagli_corsa"] = p.get("tagli_corsa", 0) + 1
                giri[i] = st.giri(mid, max(lo, min(hi, gr)))
            if i in mob:
                kp_s, kd_s, cp = (0.0, 0.0, PACE_COPPIA) if zero else (float(kp_p[i]), float(kd_p[i]), PACE_COPPIA)
            else:
                kp_s, kd_s, cp = RIGIDO[0], RIGIDO[1], RIGIDO_COPPIA   # the other legs: stiff, as after ARM
            c[mid] = ("pos", float(giri[i]), dict(velocity=0.0, maximum_torque=cp, feedforward_torque=0.0,
                                                  kp_scale=kp_s, kd_scale=kd_s, velocity_limit=-1.0, accel_limit=-1.0))
        return c

    def _snapshot_pace(self):
        pc = self.pace
        out = {"stato": pc.stato if pc else "absent", "errore": pc.errore if pc else self.pace_errore,
               "riprendi": self.pace_riprendi, "n": len(PACE_SESSIONE), "esiti": self.pace_esiti[-12:]}
        m = self.m
        if not m:
            try:
                out["blocco"] = self.blocco_pace()
            except Exception as e:
                out["blocco"] = f"check failed ({type(e).__name__})"
        elif m.get("pace"):
            p = m["pace"]
            s, g = PACE_SESSIONE[min(p["k"], len(PACE_SESSIONE) - 1)]
            out["sessione"] = {"fase": m["fase"], "k": p["k"], "set": s, "leg": g, "dry": p["dry"],
                               "istruzione": p.get("istruzione", ""), "ultimo": p.get("ultimo"),
                               "conto_s": round(max(0.0, PACE_ATTESA_S - (time.monotonic() - m["t0"])), 1)
                               if m["fase"] == "pace_conto" else None,
                               "file_t": round(p.get("tf", 0.0), 1) if m["fase"] == "pace_play" else None}
        return out

    def avvia_da_gui(self, msg):
        """6 dic: dalla GUI non si avvia piu' da in piedi (i piedi non possono stringersi da appoggiati)."""
        self.st.dici("Start from standing removed: use the sequences (they start with the robot in hand)")

    def avvia(self, msg, auto=False):
        appeso = auto           # 6 dic: senza imbracatura. Appeso = solo la prova automatica (robot tenuto a mano);
                                # dalla GUI si avvia solo a terra, in piedi
        try:
            c = float(msg.get("coppia", 20.0))
        except (TypeError, ValueError):
            c = 20.0
        if c not in COPPIE:
            return self.st.dici(f"Policy refused: torque {c} not allowed ({COPPIE})")
        if self.m:
            return self.st.dici("Policy: already active")
        motivo = self.blocco(appeso)
        if motivo:
            return self.st.dici("Policy refused: " + motivo)
        lq = self.letture()
        if lq is None:
            return self.st.dici("Policy refused: a joint reading is missing")
        st = self.st
        self.coppia, self.alfa_voluto, self.comando = c, 0.0, np.zeros(3)
        q0 = lq[0]
        self.m = {"fase": "rampa", "t0": time.monotonic(), "appeso": appeso, "q_inizio": q0.copy(),
                  "q_tieni": self.pol.default.copy(), "bersaglio": q0.copy(), "alfa": 0.0, "guad": 0.0,
                  "ik_salvato": st.ik, "giunti_salvati": st.giunti, "ultima": np.zeros(12),
                  "q_policy": self.pol.default.copy(), "t_passo": None, "passi": 0, "tagli_limite": 0,
                  "tagli_passo": 0, "calcolo_ms": 0.0, "imu0": dict(st.imu), "t_imu": time.monotonic(),
                  "imu_ultima": st.imu, "wiggle": None}
        gs = st.giunti
        if all(mid in gs for mid in self.pol.ids):
            self.m["q_ritorno"] = self.pol.q_da_giri([gs[mid]["giri"] for mid in self.pol.ids])
        else:
            self.m["q_ritorno"] = q0.copy()
        st.ik, st.giunti = None, {}                  # da qui comanda solo la policy (vedi comandi())
        st.dici(f"Policy v1: {'robot held' if appeso else 'on the floor'}, {RAMPA_S:.1f} s ramp to its pose "
                f"(torque cap {c:.0f} N m, weight 0: shadow)")
        st.bb_auto("policy: inizio")

    def alfa(self, valore):
        try:
            v = float(valore)
        except (TypeError, ValueError):
            return
        if v not in (0.0, 0.25, 0.5, 1.0):
            return self.st.dici("Policy: allowed weights 0, 25, 50, 100%")
        if self.m and (self.m.get("wiggle") or self.m.get("auto") or self.m.get("seq") or self.m.get("mimic")
                       or self.m["fase"] == "conto"):
            return self.st.dici("Policy: weight locked during the automatic test and the sequences")
        self.alfa_voluto = v
        if self.m:
            self.st.dici(f"Policy: weight {v * 100:.0f}%" + (" (shadow)" if v == 0 else ""))

    def imposta_comando(self, msg):
        if self.m and (self.m.get("seq") or self.m.get("seq_nome") or self.m.get("mimic") or self.m.get("mimic_nome")):
            return                      # durante la sequenza il comando lo da' la sequenza
        try:
            v = [float(msg.get(k, 0.0)) for k in ("vx", "vy", "wz")]
        except (TypeError, ValueError):
            return
        if not all(math.isfinite(x) for x in v):
            return
        self.comando = np.array([max(-l, min(l, x)) for x, l in zip(v, COMANDO_MAX)])
        self.t_comando = time.monotonic()

    def esci(self, motivo="richiesto dalla GUI"):
        m = self.m
        if m and m.get("pace"):
            return self.pace_interrompi("session ended from the GUI", fine=True)
        if m and m["fase"] == "conto":
            self.m = None
            return self.st.dici(("SuperMimic" if m.get("mimic_nome") else "Automatic test") + " cancelled before starting")
        if not m or m["fase"] in ("esci_alfa", "esci_guad", "ritorno", "riappoggia"):
            return
        sq = m.get("seq")
        if sq and not m["appeso"] and not sq.get("fine") and m["fase"] == "attiva":
            if sq.get("solleva") is None:
                self._seq_solleva(time.monotonic(), "Esci")
            return
        m["wiggle"] = None
        self.alfa_voluto = 0.0
        if m.get("mimic") and m["fase"] in ("rampa", "guadagni"):    # prima dell'ombra: subito rigidi e rientro
            m["fase"], m["t0"], m["alfa"] = "esci_guad", time.monotonic(), 0.0
            return self.st.dici(f"SuperMimic: exiting ({motivo}) before the shadow, back to our pose")
        m["fase"], m["t0"], m["alfa0"] = "esci_alfa", time.monotonic(), m["alfa"]
        self.st.dici(f"Policy: exiting ({motivo}), back to the start pose")

    def etichetta(self):
        """7 dic: 'policy:<fase>:<cursore>' di questo giro del ciclo, per la black box (prima solo a ogni passo)."""
        m = self.m
        if m and m.get("pace"):
            p = m["pace"]
            if p.get("tf_cmd") is not None and p.get("file") is not None:
                return f"pace:{p['file'].nome}:{p['tf_cmd']:.4f}"     # the time of the command in this row
            return f"pace:{m['fase']}"
        return f"policy:{m['fase']}:{m['alfa']:.2f}" if m and "alfa" in m else None

    def annulla(self):
        """Chiamata dalla seduta e dal taglio del server: la policy smette subito di comandare."""
        self.m = None
        self.alfa_voluto = 0.0
        self.registro = None

    # ---------------------------------------------------------------- a ogni giro del ciclo
    def aggiorna(self):
        m, st = self.m, self.st
        if not m or st.fase != "armato":
            return
        ora = time.monotonic()
        if m.get("pace"):
            return self._aggiorna_pace(ora)
        if m["fase"] == "conto":                    # prova automatica o sequenza: si aspetta Matteo
            if m.get("mimic_nome"):
                if ora - m["t0"] >= SEQ_ATTESA_S:
                    nome = m["mimic_nome"]
                    self.m = None
                    self._avvia_mimic(nome)
                return
            seq = m.get("seq_nome")
            if seq:
                if ora - m["t0"] >= SEQ_ATTESA_S:
                    self.m = None
                    self.avvia({"coppia": SEQ_COPPIA}, auto=True)        # in aria (tenuto a mano)
                    if self.m:
                        self.m["seq"] = {"nome": seq, "k": -1, "t0": ora, "cmd": np.zeros(3), "partita": False}
                    else:
                        st.dici("Sequence cancelled: the policy did not start (see the message above)")
                return
            if ora - m["t0"] >= AUTO_ATTESA_S:
                self.m = None
                self.avvia({"appeso": True, "coppia": AUTO_COPPIA}, auto=True)
                if self.m:
                    self.m["auto"] = {"fase": "verso", "esiti": []}
                else:
                    st.dici("Automatic test cancelled: the policy did not start (see the message above). Put the robot down")
            return
        if st.imu is not m["imu_ultima"]:
            m["imu_ultima"], m["t_imu"] = st.imu, ora
        lq = self.letture()
        if lq is None:
            return st.accuccia("policy: a joint reading is missing")
        q, dq = lq
        if not st.imu or ora - m["t_imu"] > IMU_VECCHIA_S:
            return st.accuccia("policy: IMU not updating")
        g = gravita_corpo(st.imu)
        incl = inclinazione_deg(g)
        limite = INCL_MAX_DEG if (m["appeso"] or m.get("in_mano")) else INCL_MAX_TERRA_DEG
        if incl > limite:
            return st.accuccia(f"policy: body tilted {incl:.0f} deg (limit {limite:.0f})")
        f, t = m["fase"], ora - m["t0"]
        if f == "rampa":
            rs = m.get("rampa_s", RAMPA_S)
            u = _liscio(t / rs)
            m["bersaglio"] = m["q_inizio"] + (m["q_tieni"] - m["q_inizio"]) * u
            if t >= rs + TIENI_S:
                m["fase"], m["t0"] = "guadagni", ora
                st.dici("Policy: in its pose, switching to its gains")
        elif f == "guadagni":
            gs_ = m.get("guad_s", GUADAGNI_S)
            m["guad"] = _liscio(t / gs_)
            if t >= gs_:
                m["fase"], m["t0"], m["guad"] = "attiva", ora, 1.0
                st.dici("Policy: active in shadow (weight 0%)")
        elif f == "attiva" and m.get("mimic"):
            self._passo_mimic(ora, q, dq, g)
            if not self.m or self.m["fase"] != "attiva":
                return
            self._seq_mimic(ora)
            if not self.m or self.m["fase"] != "attiva":
                return
            d = self.alfa_voluto - m["alfa"]
            m["alfa"] += max(-ALFA_VEL * 0.02, min(ALFA_VEL * 0.02, d)) if abs(d) > 1e-9 else 0.0
            m["alfa"] = min(1.0, max(0.0, m["alfa"]))
            m["bersaglio"] = m["q_tieni"] + m["alfa"] * (m["q_policy"] - m["q_tieni"])
        elif f == "attiva":
            self._passo_policy(ora, q, dq, g)
            if m["wiggle"]:
                self._aggiorna_wiggle(ora, q)
            elif m.get("auto"):
                self._prossimo_auto(ora)
            else:
                if m.get("seq"):
                    self._passo_seq(ora)
                    if not self.m or self.m["fase"] != "attiva":
                        return
                d = self.alfa_voluto - m["alfa"]
                m["alfa"] += max(-ALFA_VEL * 0.02, min(ALFA_VEL * 0.02, d)) if abs(d) > 1e-9 else 0.0
                m["alfa"] = min(1.0, max(0.0, m["alfa"]))
                m["bersaglio"] = m["q_tieni"] + m["alfa"] * (m["q_policy"] - m["q_tieni"])
        elif f == "esci_alfa":
            if m.get("mimic"):
                self._passo_mimic(ora, q, dq, g)
                if not self.m:
                    return
            else:
                self._passo_policy(ora, q, dq, g)
            us = m.get("uscita_s", USCITA_ALFA_S)
            m["alfa"] = m["alfa0"] * (1.0 - _liscio(t / us))
            m["bersaglio"] = m["q_tieni"] + m["alfa"] * (m["q_policy"] - m["q_tieni"])
            if t >= us:
                if m.get("mimic"):                     # a terra, piedi larghi: si torna in piedi se le anche sono vicine
                    ds = np.degrees(q - m["q_ritorno"])
                    anca = {self.pol.gamba[i]: ds[i] for i, t_ in enumerate(self.pol.tipo) if t_ == "hip"}
                    anche = max(abs(v) for v in anca.values())
                    altri = max(abs(ds[i]) for i, t_ in enumerate(self.pol.tipo) if t_ != "hip")
                    largh = max(abs(anca["FL"] - anca["FR"]), abs(anca["RL"] - anca["RR"]))
                    testo = (f"hips FR {anca['FR']:+.1f} FL {anca['FL']:+.1f} RR {anca['RR']:+.1f} RL {anca['RL']:+.1f}, "
                             f"width {largh:.1f}, thighs/knees {altri:.1f} deg from our pose")
                    if largh > MIMIC_RIENTRO_LARGH_DEG or anche > MIMIC_RIENTRO_ANCA_DEG or altri > MIMIC_RIENTRO_ALTRI_DEG:
                        st.dici("SuperMimic: " + testo + ": to stand up again the feet would have to move")
                        return st.accuccia("richiesto dalla GUI (end of SuperMimic on the floor: sit with the hips fixed)")
                    m["fase"], m["t0"], m["alfa"] = "esci_guad", ora, 0.0
                    m["bersaglio"] = m["q_tieni"].copy()
                    return st.dici(f"SuperMimic: returning ({testo}). Stiff gains in {MIMIC_GUAD_S:.0f} s, then standing "
                                   "nella nostra posa")
                if not m["appeso"]:                    # a terra: niente ritorno alla nostra posa (piedi larghi)
                    return st.accuccia("richiesto dalla GUI (end of policy on the floor: sit with the hips fixed)")
                m["fase"], m["t0"], m["alfa"] = "esci_guad", ora, 0.0
                m["bersaglio"] = m["q_tieni"].copy()
        elif f == "esci_guad":
            gs_ = m.get("guad_s", GUADAGNI_S)
            m["guad"] = 1.0 - _liscio(t / gs_)
            if t >= gs_ + TIENI_S:
                m["fase"], m["t0"], m["guad"] = "ritorno", ora, 0.0
                m["q_da"] = m["bersaglio"].copy()
        elif f == "ritorno":
            u = _liscio(t / RAMPA_S)
            m["bersaglio"] = m["q_da"] + (m["q_ritorno"] - m["q_da"]) * u
            if t >= RAMPA_S + 0.3:
                if m.get("riappoggia"):
                    m["fase"], m["t0"] = "riappoggia", ora
                    return st.dici(f"Legs sitting. PUT IT DOWN ({SEQ_RIAPPOGGIA_S:.0f} s), then it crouches and disarms")
                return self._fine()
        elif f == "riappoggia":                        # tiene la posa seduto (guadagni rigidi) mentre lo si appoggia
            if t >= SEQ_RIAPPOGGIA_S:
                self._fine()
                return st.accuccia("richiesto dalla GUI (end of sequence)")

    def _passo_policy(self, ora, q, dq, g):
        """Un passo della rete ogni 20 ms (la posa attuale e' quella del robot, anche in ombra)."""
        m = self.m
        if m["t_passo"] is not None and ora - m["t_passo"] < self.pol.dt - 0.0035:
            return
        m["t_passo"] = ora
        cmd = self.comando if (ora - self.t_comando) < COMANDO_VECCHIO_S else np.zeros(3)
        obs = self.pol.osservazione(giroscopio_corpo(self.st.imu), g, cmd, q, dq, m["ultima"])
        t0 = time.perf_counter()
        a = self.pol.rete(obs)
        ms = (time.perf_counter() - t0) * 1000.0
        m["calcolo_ms"] = max(m["calcolo_ms"] * 0.98, ms)
        if not np.all(np.isfinite(a)):
            return self.st.accuccia("policy: invalid network output")
        if ms > CALCOLO_MAX_MS:
            return self.st.accuccia(f"policy: compute too slow ({ms:.0f} ms)")
        if ms > CALCOLO_AVVISO_MS:
            self.st.dici(f"Policy: slow compute ({ms:.1f} ms)", "avviso")
        m["ultima"] = a.astype(np.float64)
        nuovo = self.pol.bersaglio(a)
        limitato = self.pol.dentro_limiti(nuovo)
        m["tagli_limite"] += int(np.sum(np.abs(limitato - nuovo) > 1e-9))
        passo = np.clip(limitato - m["q_policy"], -PASSO_MAX_RAD, PASSO_MAX_RAD)
        m["tagli_passo"] += int(np.sum(np.abs(passo - (limitato - m["q_policy"])) > 1e-9))
        m["q_policy"] = m["q_policy"] + passo
        m["passi"] += 1
        self.registro = [";".join(f"{x:.3f}" for x in cmd), f"policy:{m['fase']}:{m['alfa']:.2f}",
                         ";".join(f"{x:.4f}" for x in a), ";".join(f"{x:.4f}" for x in obs),
                         ";".join(f"{x:.4f}" for x in m["q_policy"])]
        self.ultimo_passo = {"azione_max": float(np.max(np.abs(a))), "comando": cmd.round(2).tolist()}

    def _aggiorna_wiggle(self, ora, q):
        """Prova automatica a mano: un giunto alla volta (+5, fermo, ritorno, fermo) poi tutti +-5."""
        m, w = self.m, self.m["wiggle"]
        t = ora - w["t0"]
        if w["tipo"] == "tutti":
            T, r = AUTO_TUTTI_S, 1.0
            fase = np.arange(12) * (2 * math.pi / 12)
            amp = math.radians(WIGGLE_DEG) * min(1.0, t / r, max(0.0, (T - t) / r))
            m["bersaglio"] = w["q_base"] + amp * np.sin(2 * math.pi * WIGGLE_TUTTI_HZ * t + fase)
            if t > 0.3:
                err = float(np.degrees(np.abs(q - m["bersaglio"])).max())
                w["err_max"] = max(w["err_max"], err)
                if err > AUTO_INSEGUE_MAX:
                    j = int(np.argmax(np.abs(q - m["bersaglio"])))
                    return self._auto_fallita(f"{self.pol.nomi[j]} does not follow the all-joint +-5 (error {err:.1f} deg)")
            if t >= T:
                m["bersaglio"] = w["q_base"].copy()
                m["wiggle"] = None
                self.st.dici(f"All joints +-5 deg: done (max error {w['err_max']:.1f} deg)")
            return
        i = w["i"]
        d = math.radians(WIGGLE_DEG)
        b = w["q_base"].copy()
        f = w["fase"]
        if f == "andata":
            if w.get("q_ini") is None:
                w["q_ini"], w["c_su"], w["c_giu"] = q.copy(), [], []    # posa misurata prima di muovere il giunto
            b[i] += d * _liscio(t / AUTO_ANDATA_S)
            if t >= AUTO_ANDATA_S:
                w["fase"], w["t0"] = "su", ora
        elif f == "su":                                # fermo a +5: controllo sulle letture
            b[i] += d
            if t >= AUTO_FERMO_S - AUTO_MEDIA_S:
                self._campione(w["c_su"], i)
            if t >= AUTO_FERMO_S:
                dd = np.degrees(q - w["q_ini"])
                mossa = float(dd[i])
                altri = float(np.abs(np.delete(dd, i)).max())
                ok = AUTO_MOSSA_MIN <= mossa <= AUTO_MOSSA_MAX and altri <= AUTO_ALTRI_MAX
                ritardo = float(np.degrees(b[i] - q[i]))
                # esito: nome, mossa, altri, ok, attrito (Nm, dopo il ritorno), ritardo (gradi), carico (Nm)
                m["auto"]["esiti"].append([self.pol.nomi[i], round(mossa, 1), round(altri, 1), ok, None,
                                           round(ritardo, 2), None])
                avviso = ok and ritardo > AUTO_RITARDO_AVVISO
                if avviso:
                    m["auto"].setdefault("avvisi", []).append(self.pol.nomi[i])
                self.st.dici(f"Test {self.pol.nomi[i]}: moved {mossa:+.1f} deg (commanded +5), other joints max "
                             f"{altri:.1f}, lag {ritardo:.1f}: {'ok' if ok else 'FAILED'}"
                             + (" · WARNING: lags behind" if avviso else ""))
                if not ok:
                    return self._auto_fallita(f"{self.pol.nomi[i]} moved {mossa:+.1f} deg instead of +5"
                                              if not AUTO_MOSSA_MIN <= mossa <= AUTO_MOSSA_MAX else
                                              f"while {self.pol.nomi[i]} moved, another joint moved {altri:.1f} deg")
                w["fase"], w["t0"] = "ritorno", ora
        elif f == "ritorno":
            b[i] += d * (1.0 - _liscio(t / AUTO_ANDATA_S))
            if t >= AUTO_ANDATA_S:
                w["fase"], w["t0"] = "giu", ora
        elif f == "giu":                               # fermo dopo il ritorno: coppia per l'attrito
            if t >= AUTO_FERMO_S - AUTO_MEDIA_S:
                self._campione(w["c_giu"], i)
            if t >= AUTO_FERMO_S:
                self._attrito(w, i)
                w["i"], w["fase"], w["t0"], w["q_ini"] = i + 1, "andata", ora, None
                if w["i"] >= 12:
                    m["wiggle"] = None
                    m["bersaglio"] = w["q_base"].copy()
                    return self.st.dici("Automatic test: all 12 directions right on the readings")
        m["bersaglio"] = b

    def _campione(self, lista, i):
        u = self.st.ultimo.get(self.pol.ids[i]) or {}
        c = u.get("torque")
        if c is not None and c == c:
            lista.append(float(c))

    def _attrito(self, w, i):
        """Attrito = meta' della differenza di coppia tra fermo a +5 e fermo dopo il ritorno (il peso spinge sempre
        nello stesso verso, l'attrito si oppone al moto); carico = la media. Coppie nel verso della policy."""
        if not w["c_su"] or not w["c_giu"]:
            return
        s = self.pol.segno_cal[i] * self.pol.segno_spec[i]       # verso dei giri del moteus per +q
        su, giu = s * float(np.mean(w["c_su"])), s * float(np.mean(w["c_giu"]))
        attrito, carico = (su - giu) / 2.0, (su + giu) / 2.0
        e = self.m["auto"]["esiti"][-1]
        e[4], e[6] = round(attrito, 2), round(carico, 2)
        self.st.dici(f"Friction {self.pol.nomi[i]}: {attrito:.2f} N m (load {carico:+.2f} N m)")

    def _fine(self):
        """Ritorno finito: si riconsegna il robot al server come era prima."""
        st, m = self.st, self.m
        self.m = None
        self.registro = None
        st.giunti = m["giunti_salvati"]            # i bersagli di prima (posa in piedi o dell'homing)
        for g in st.giunti.values():
            g["t_blocco"], g["vff"], g["ff"] = None, 0.0, 0.0
        st.ik = m["ik_salvato"]
        st.dici("Policy finished: " + ("standing again in the previous pose (body mode)" if st.ik
                                     else "joints held in the homing pose"))
        st.bb_auto("policy: fine")

    # ---------------------------------------------------------------- verso i moteus
    def comandi(self):
        """{id: ("pos", giri, parametri)} per i 12 moteus, o {} se la modalita' non e' attiva."""
        m = self.m
        if m and m.get("pace") and self.st.fase == "armato":
            return self._comandi_pace()
        if not m or self.st.fase != "armato" or m["fase"] == "conto":
            return {}
        giri = self.pol.giri_da_q(m["bersaglio"])
        kp_p, kd_p = self.pol.scale_guadagni()
        u = m["guad"]
        wig = m.get("wiggle")                          # wiggle: guadagni della policy, coppia massima 10 Nm
        kp_s = RIGIDO[0] + (kp_p - RIGIDO[0]) * u
        kd_s = RIGIDO[1] + (kd_p - RIGIDO[1]) * u
        coppia = RIGIDO_COPPIA + (self.coppia - RIGIDO_COPPIA) * u
        c = {}
        st = self.st
        for i, mid in enumerate(self.pol.ids):
            if mid in st.esclusi:
                continue
            gr, (lo, hi) = st.gradi(mid, float(giri[i])), st.corsa(mid)   # anche dentro i limiti del server
            if not lo <= gr <= hi:
                m["tagli_corsa"] = m.get("tagli_corsa", 0) + 1
                giri[i] = st.giri(mid, max(lo, min(hi, gr)))
            cp = min(WIGGLE_COPPIA, coppia) if wig else coppia
            c[mid] = ("pos", float(giri[i]), dict(
                velocity=0.0, maximum_torque=cp, feedforward_torque=0.0,
                kp_scale=float(kp_s[i]), kd_scale=float(kd_s[i]), velocity_limit=-1.0, accel_limit=-1.0))
        return c

    # ---------------------------------------------------------------- GUI
    def snapshot(self):
        m = self.m
        out = {"errore": self.pol.errore, "verifica": self.stato_verifica() if self.verifica else None,
               "coppia": self.coppia, "alfa_voluto": self.alfa_voluto, "comando": self.comando.round(2).tolist(),
               "attiva": bool(m), "comandi_max": COMANDO_MAX, "coppie": COPPIE}
        if not self.pol.errore:
            out["diff_rete"] = self.pol.diff_rete
        if not m:                       # per la GUI: perche' Avvia e' spento (calcolo leggero)
            try:
                out["blocco_terra"], out["blocco_appeso"] = self.blocco(False), self.blocco(True)
            except Exception as e:      # mai far cadere lo snapshot del server
                out["blocco_terra"] = out["blocco_appeso"] = f"controllo non riuscito ({type(e).__name__})"
        mi = self.mimic
        out["pace"] = self._snapshot_pace()
        out["mimic"] = {"stato": mi.stato if mi else "assente", "errore": (mi.errore if mi else self.mimic_errore),
                        "nomi": MIMIC_NOMI}
        if not m:
            try:
                out["mimic"]["blocco"] = self.blocco_mimic()
            except Exception as e:
                out["mimic"]["blocco"] = f"controllo non riuscito ({type(e).__name__})"
        if m and m["fase"] == "conto" and m.get("mimic_nome"):
            out.update(fase="conto", conto_s=round(max(0.0, SEQ_ATTESA_S - (time.monotonic() - m["t0"])), 1))
            out["mimic"]["seq"] = {"nome": m["mimic_nome"], "k": -1, "n": len(MIMIC_SEQ[m["mimic_nome"]])}
        elif m and m["fase"] == "conto":
            if m.get("seq_nome"):
                out.update(fase="conto", conto_s=round(max(0.0, SEQ_ATTESA_S - (time.monotonic() - m["t0"])), 1),
                           seq={"nome": m["seq_nome"], "k": -1, "n": len(SEQUENZE[m["seq_nome"]])})
            else:
                out.update(fase="conto", conto_s=round(max(0.0, AUTO_ATTESA_S - (time.monotonic() - m["t0"])), 1),
                           auto={"fase": "conto", "esiti": []})
        elif m and m.get("pace"):
            out.update(fase=m["fase"], alfa=0.0, appeso=True, pace_attiva=True)
        elif m:
            w = m.get("wiggle")
            if m.get("auto"):
                out["auto"] = {"fase": m["auto"]["fase"], "esiti": m["auto"]["esiti"]}
            if m.get("seq"):
                sq = m["seq"]; passi = SEQUENZE[sq["nome"]]; k = min(max(sq["k"], 0), len(passi) - 1)
                ora_ = time.monotonic()
                out["seq"] = {"nome": sq["nome"], "k": sq["k"], "n": len(passi), "fine": bool(sq.get("fine")),
                              "solleva_s": None if sq.get("solleva") is None else
                              round(max(0.0, SEQ_SOLLEVA_S - (ora_ - sq["solleva"])), 1),
                              "riappoggia_s": round(max(0.0, SEQ_RIAPPOGGIA_S - (ora_ - m["t0"])), 1)
                              if m["fase"] == "riappoggia" else None,
                              "rimasti_s": round(max(0.0, passi[k][2] - (time.monotonic() - sq["t0"])), 1)
                              if sq["k"] >= 0 and not sq.get("fine") else None}
            out.update(fase=m["fase"], alfa=round(m["alfa"], 2), appeso=m["appeso"], passi=m["passi"],
                       tagli_limite=m["tagli_limite"], tagli_passo=m["tagli_passo"],
                       calcolo_ms=round(m["calcolo_ms"], 2), azione_max=self.ultimo_passo.get("azione_max"))
            mm = m.get("mimic")
            if mm:
                passi = MIMIC_SEQ[mm["nome"]]; k = min(max(mm["passo"], 0), len(passi) - 1)
                out["mimic"]["seq"] = {"nome": mm["nome"], "k": mm["passo"], "n": len(passi), "prog": mm["prog"],
                                       "fotogramma": mm["k"], "ritardi": mm["ritardi_tot"],
                                       "calcolo_max_ms": round(mm["calcolo_max"], 2),
                                       "coppia_max": round(mm["coppia_max"], 1),
                                       "rimasti_s": round(max(0.0, passi[k][2] - (time.monotonic() - mm["t0"])), 1)
                                       if mm["t0"] is not None and m["fase"] == "attiva" else None}
            if w:
                i = min(w.get("i", 0), 11)
                out["wiggle"] = {"tipo": w["tipo"], "fase": w["fase"], "giunto": self.pol.nomi[i] if w["tipo"] == "verso" else None,
                                 "descrizione": (f"{NOMI_GAMBE[self.pol.gamba[i]]}, {NOMI_TIPI[self.pol.tipo[i]]}: "
                                                 f"{DESCRIZIONE_PIU[self.pol.tipo[i]]}") if w["tipo"] == "verso" else None,
                                 "fatti": len((m.get("auto") or {}).get("esiti", []))}
        return out
