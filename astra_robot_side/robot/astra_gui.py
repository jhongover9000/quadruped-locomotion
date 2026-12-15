"""
Astra GUI - scheda Stato.

Mostra lo stato che arriva dal Raspberry Pi (astra_server.py): 12 moteus,
batteria, sistema e controlli di sicurezza. Si collega in SOLA LETTURA.
ARM chiede al Pi di passare in modalita' armata (puo' comandare i motori).
DISARM e STOP fanno accucciare il robot e tornano in sola lettura.
TAGLIA toglie subito la coppia a tutti i motori (il robot cade).
Scheda Controllo: comando dei singoli giunti con gli slider (bloccato finche' mancano
la prova del verso e l'allineamento degli zeri), poi i due test temporanei.

Avvio (Mac collegato alla rete Wi-Fi "astra"):
    python3 astra_gui.py
Altro indirizzo:
    python3 astra_gui.py --host 10.42.0.1
Prova senza robot: in un terminale  python3 astra_server.py --sim
                   in un altro      python3 astra_gui.py --host localhost
Serve:   pip install PySide6
"""

import argparse
import collections
import json
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.request

from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFrame, QGridLayout, QLineEdit, QProgressBar, QHBoxLayout, QInputDialog, QLabel, QMainWindow, QMenu, QMessageBox,
    QToolButton,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QTabWidget, QVBoxLayout, QWidget,
)

# ----------------------------------------------------------------- robot ----
LEGS = {  # numero gamba -> nome (vedi claude/08: ID = 10*gamba + joint)
    1: "Anteriore destra",
    2: "Anteriore sinistra",
    3: "Posteriore sinistra",
    4: "Posteriore destra",
}
# Disposizione vista dall'alto, muso in su: (riga, colonna) della griglia
LEG_GRID = {2: (0, 0), 1: (0, 1), 3: (1, 0), 4: (1, 1)}
NM_PER_A = 0.82
LIMIT_NAMES = {99: "LIM corrente", 100: "LIM temp", 103: "LIM posizione", 106: "LIM MOSFET"}
MODE_NAMES = {0: "STOP", 1: "FAULT", 10: "POS", 11: "TIMEOUT", 12: "VEL 0"}
MODO_FAULT = 1
PORTA = 5005
PORTA_FILE = 5006
CARTELLA_BB = (os.path.expanduser("~/Desktop/Astra/blackbox") if sys.platform == "darwin"
               else os.path.expanduser("~/astra_blackbox_mac"))

# ----------------------------------------------------------------- tema -----
BG = "#14161a"
CARD = "#1d2026"
CARD_EDGE = "#2a2e36"
TEXT = "#e6e8ec"
MUTED = "#8a909c"
BLUE = "#4a9eff"
GREEN = "#3ecf8e"
YELLOW = "#f5b83d"
RED = "#ff5c5c"
TRACK = "#2a2e36"

QSS = f"""
QMainWindow, QWidget#root {{ background: {BG}; }}
QLabel {{ color: {TEXT}; }}
QLabel[role="muted"] {{ color: {MUTED}; }}
QLabel[role="title"] {{ font-size: 13px; font-weight: 600; color: {TEXT}; }}
QLabel[role="caption"] {{ font-size: 10px; color: {MUTED}; letter-spacing: 1px; }}
QLabel[role="big"] {{ font-size: 26px; font-weight: 600; }}
QFrame#card {{ background: {CARD}; border: 1px solid {CARD_EDGE}; border-radius: 10px; }}
QTabWidget::pane {{ border: none; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {BG}; }}
QScrollBar:vertical, QScrollBar:horizontal {{ background: {BG}; width: 10px; height: 10px; }}
QScrollBar::handle {{ background: {CARD_EDGE}; border-radius: 5px; min-height: 30px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QTabBar::tab {{
    background: transparent; color: {MUTED}; padding: 8px 18px;
    font-size: 13px; border-bottom: 2px solid transparent;
}}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {BLUE}; }}
QPushButton {{
    background: {CARD}; color: {TEXT}; border: 1px solid {CARD_EDGE};
    border-radius: 8px; padding: 7px 14px; font-size: 12px;
}}
QPushButton:hover {{ border-color: {MUTED}; }}
QPushButton#rec:checked {{ background: #3a1f22; border-color: {RED}; color: {RED}; font-weight: 700; }}
QPushButton#small {{ padding: 4px 10px; font-size: 11px; }}
QPushButton#stop {{
    background: {RED}; color: #1a0d0d; border: none; font-weight: 700;
    padding: 7px 22px;
}}
QPushButton#stop:hover {{ background: #ff7676; }}
QPushButton#arm {{ border-color: {YELLOW}; color: {YELLOW}; font-weight: 700; padding: 7px 20px; }}
QPushButton#arm[armato="true"] {{ background: {RED}; color: #1a0d0d; border: none; }}
QToolButton {{
    background: {CARD}; color: {TEXT}; border: 1px solid {CARD_EDGE};
    border-radius: 8px; padding: 7px 14px; font-size: 12px;
}}
QToolButton:hover {{ border-color: {MUTED}; }}
QToolButton:disabled {{ color: #5a606b; }}
QToolButton#rec:checked {{ background: #3a1f22; border-color: {RED}; color: {RED}; font-weight: 700; }}
QToolButton::menu-button {{ border: none; width: 18px; }}
QToolButton::menu-indicator {{ image: none; }}
QMenu {{ background: {CARD}; color: {TEXT}; border: 1px solid {CARD_EDGE}; padding: 4px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 4px; }}
QMenu::item:selected {{ background: {CARD_EDGE}; }}
QMenu::item:disabled {{ color: #5a606b; }}
QPushButton#kill {{ border: 1px solid {RED}; color: {RED}; font-weight: 700; }}
QPushButton:disabled {{ color: #5a606b; border-color: {CARD_EDGE}; }}
QPushButton#arm:disabled, QPushButton#kill:disabled {{ color: #5a606b; border: 1px solid {CARD_EDGE}; background: {CARD}; }}
QPushButton#stop:disabled {{ background: #4a2a2c; color: #8a6a6a; }}
QPushButton#passo {{ padding: 3px 0; min-width: 40px; font-size: 11px; font-family: Menlo, monospace; }}
QPushButton#tieni {{ padding: 4px 0; min-width: 76px; font-size: 11px; }}
QPushButton#tieni:checked {{ background: #3a3020; border-color: {YELLOW}; color: {YELLOW}; font-weight: 700; }}
QPushButton#vel:checked {{ background: {BLUE}; color: #0b1626; border-color: {BLUE}; font-weight: 600; }}
QPushButton#grande {{ font-size: 17px; font-weight: 600; padding: 16px 10px; border-radius: 10px; border-width: 1px; }}
QPushButton#grande:hover {{ border-color: {BLUE}; }}
QPushButton#grande:disabled {{ color: #4a4f58; }}
QProgressBar {{ background: {TRACK}; border: none; border-radius: 4px; }}
QProgressBar::chunk {{ background: {BLUE}; border-radius: 4px; }}
QSlider::groove:horizontal {{ height: 6px; background: {TRACK}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {TRACK}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:disabled {{ background: #5a606b; }}
"""


def label(text="", role=None, align=None):
    w = QLabel(text)
    if role:
        w.setProperty("role", role)
    if align:
        w.setAlignment(align)
    return w


def card():
    f = QFrame()
    f.setObjectName("card")
    return f


class Thresholds:
    """Soglie dei colori ricavate dalla configurazione dei moteus."""

    def __init__(self, fault_temp=75.0, margin=25.0):
        self.fault = fault_temp
        self.derate = fault_temp - margin   # qui parte la riduzione di coppia
        self.yellow = self.derate - 3.0     # "carico alto"
        self.green = self.derate - 12.0     # sotto: "riposo"

    def color(self, t):
        if t >= self.derate:
            return RED
        if t >= self.yellow:
            return YELLOW
        if t >= self.green:
            return GREEN
        return BLUE

    def state(self, t):
        if t >= self.derate:
            return "OVERLOAD"
        if t >= self.yellow:
            return "CARICO ALTO"
        if t >= self.green:
            return "NORMALE"
        return "RIPOSO"


# ------------------------------------------------------------ dati dal Pi ----
class NetSource:
    """Riceve lo stato dal Pi (una riga JSON per messaggio) e manda i pochi comandi."""

    def __init__(self, host, port=PORTA):
        self.host, self.port = host, port
        self._ultimo, self._t_ultimo = None, 0.0
        self._sk = None
        self._lock = threading.Lock()
        self.scaricati = ""
        threading.Thread(target=self._run, daemon=True).start()
        threading.Thread(target=self._heartbeat, daemon=True).start()
        self._bb_subito = threading.Event()
        self._bb_stabile = {}                  # nome zip -> byte che non cambiano piu' (ultimo scaricato)
        threading.Thread(target=self._scarica_bb, daemon=True).start()

    def _run(self):
        while True:
            try:
                with socket.create_connection((self.host, self.port), timeout=3) as sk:
                    sk.settimeout(3)
                    with self._lock:
                        self._sk = sk
                    self.send("clock", t=time.time())   # il Pi senza internet non ha l'ora giusta
                    buf = b""
                    while True:
                        dati = sk.recv(65536)
                        if not dati:
                            break
                        buf += dati
                        *righe, buf = buf.split(b"\n")
                        if righe:
                            try:
                                msg = json.loads(righe[-1])
                            except ValueError:
                                continue
                            with self._lock:
                                self._ultimo, self._t_ultimo = msg, time.monotonic()
            except OSError:
                pass                       # 20 nov: niente collegamento automatico alla rete "astra"
            with self._lock:
                self._sk = None
            time.sleep(1.0)

    def _scarica_bb(self):
        """Scarica sul Mac i file nuovi della black box (il Pi li tiene anche lui)."""
        os.makedirs(CARTELLA_BB, exist_ok=True)
        while True:
            self._bb_subito.wait(1.0)          # ogni secondo, o subito dopo lo stop della registrazione
            self._bb_subito.clear()
            with self._lock:
                if self._sk is None:
                    continue
            try:
                url = f"http://{self.host}:{PORTA_FILE}"
                elenco = json.loads(urllib.request.urlopen(url + "/index.json", timeout=5).read())
                for f in elenco:
                    dest = os.path.join(CARTELLA_BB, f["nome"])
                    if os.path.exists(dest) and os.path.getsize(dest) == f["byte"]:
                        continue
                    # Registrazione in corso: lo zip cresce ogni 5 s e i primi "stabile" byte non
                    # cambiano piu'. Si scarica solo il resto.
                    prima = self._bb_stabile.get(f["nome"], 0)
                    testa = b""
                    if prima and os.path.exists(dest) and os.path.getsize(dest) >= prima:
                        with open(dest, "rb") as vecchio:
                            testa = vecchio.read(prima)
                        rq = urllib.request.Request(f"{url}/{f['nome']}", headers={"Range": f"bytes={prima}-"})
                    else:
                        rq = urllib.request.Request(f"{url}/{f['nome']}")
                    risp = urllib.request.urlopen(rq, timeout=60)
                    dati = risp.read()
                    if testa and risp.status != 206:
                        testa = b""
                    with open(dest + ".part", "wb") as out:
                        out.write(testa + dati)
                    os.replace(dest + ".part", dest)
                    self._bb_stabile[f["nome"]] = f.get("stabile", 0)
                    self.scaricati = f["nome"]
            except Exception:
                pass

    def _heartbeat(self):
        """Segnale di vita 5 volte al secondo: se manca, il Pi disarma."""
        while True:
            self.send("hb")
            time.sleep(0.2)

    def send(self, cmd, **campi):
        with self._lock:
            sk = self._sk
        if sk is None:
            return False
        try:
            sk.sendall((json.dumps(dict(cmd=cmd, **campi)) + "\n").encode())
            return True
        except OSError:
            return False

    def snapshot(self):
        """Ritorna (ultimo stato ricevuto o None, collegato si/no)."""
        with self._lock:
            collegato = self._ultimo is not None and (time.monotonic() - self._t_ultimo) < 1.0
            return self._ultimo, collegato


def fmt(v, spec, unita=""):
    if v is None:
        return "—"
    testo = f"{v:{spec}}"
    if testo.startswith("-") and float(testo) == 0:   # niente "-0.0"
        testo = testo[1:]
    return testo + unita


# --------------------------------------------------------------- widget -----
class ThermalBar(QWidget):
    """Barra di stato termico: zone blu / verde / giallo / rosso + indicatore."""

    T_MIN = 25.0

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(46)
        self.th = Thresholds()
        self.value = 40.0

    def set(self, value, th):
        self.value, self.th = value, th
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        t_max = self.th.fault + 5.0
        bar_y, bar_h = 14.0, 12.0

        def x(t):
            return max(0.0, min(1.0, (t - self.T_MIN) / (t_max - self.T_MIN))) * w

        zones = [(self.T_MIN, self.th.green, BLUE), (self.th.green, self.th.yellow, GREEN),
                 (self.th.yellow, self.th.derate, YELLOW), (self.th.derate, t_max, RED)]
        p.setPen(Qt.NoPen)
        for a, b, col in zones:
            c = QColor(col)
            c.setAlpha(60)
            p.setBrush(c)
            p.drawRect(QRectF(x(a) + 1, bar_y, x(b) - x(a) - 2, bar_h))
            if self.value > a:  # parte "accesa" fino alla temperatura attuale
                p.setBrush(QColor(col))
                p.drawRect(QRectF(x(a) + 1, bar_y, x(min(b, self.value)) - x(a) - 2, bar_h))

        # indicatore
        vx = x(self.value)
        p.setBrush(QColor(TEXT))
        p.drawPolygon(QPolygonF([QPointF(vx - 6, 4), QPointF(vx + 6, 4), QPointF(vx, 13)]))

        # tacche
        f = QFont(self.font())
        f.setPointSize(9)
        p.setFont(f)
        for t, name in ((self.th.derate, "riduzione"), (self.th.fault, "fault")):
            tx = x(t)
            p.setPen(QPen(QColor(TEXT), 1))
            p.drawLine(QPointF(tx, bar_y - 2), QPointF(tx, bar_y + bar_h + 2))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(tx - 60, bar_y + bar_h + 4, 120, 14), Qt.AlignCenter,
                       f"{name} {t:.0f} °C")
        p.end()


class MiniBar(QWidget):
    """Barretta orizzontale per la temperatura di un giunto."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(6)
        self.setMinimumWidth(36)
        self.frac, self.col = 0.0, BLUE

    def set(self, frac, col):
        self.frac, self.col = max(0.0, min(1.0, frac)), col
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        r = QRectF(0, 0, self.width(), self.height())
        p.setBrush(QColor(TRACK))
        p.drawRoundedRect(r, 3, 3)
        p.setBrush(QColor(self.col))
        p.drawRoundedRect(QRectF(0, 0, self.width() * self.frac, self.height()), 3, 3)
        p.end()


class Pill(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setFixedHeight(20)
        self.setMinimumWidth(74)

    def set(self, text, col):
        self.setText(text)
        self.setStyleSheet(
            f"color:{col}; border:1px solid {col}; border-radius:10px;"
            f"font-size:10px; font-weight:600; padding:0 8px;")
        f = QFont(self.font())
        f.setPixelSize(10)
        f.setBold(True)
        from PySide6.QtGui import QFontMetrics
        larghezza = QFontMetrics(f).horizontalAdvance(text) + 26
        self.setFixedWidth(max(74, larghezza))   # larga quanto il testo: mai tagliata, mai vuota


CORRENTE_MAX_A = 70.0       # servo.max_current_A
NM_PER_A_GIUNTO = 0.81      # 25 nov, black box: 39 A = 31,6 Nm sul J3


def coppia_disponibile(t, th):
    """Coppia massima che il moteus da' alla temperatura t: corrente piena fino a fault - margine, poi cala
    in linea retta fino a zero al fault (25 nov)."""
    if t is None:
        return CORRENTE_MAX_A * NM_PER_A_GIUNTO
    f = 1.0 if t <= th.derate else max(0.0, (th.fault - t) / max(th.fault - th.derate, 1.0))
    return CORRENTE_MAX_A * NM_PER_A_GIUNTO * f


class LegCard(QFrame):
    COLS = ("GIUNTO", "TEMPERATURA", "", "POSIZ.", "CORR.", "COPPIA", "STATO")

    def __init__(self, leg):
        super().__init__()
        self.setObjectName("card")
        self.leg = leg
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 8, 16, 9)
        lay.setSpacing(5)

        head = QHBoxLayout()
        head.addWidget(label(f"Gamba {leg}", "title"))
        sotto = label(f"{LEGS[leg]}  ·  bus {leg}", "muted")
        sotto.setMinimumWidth(10)
        head.addWidget(sotto)
        head.addStretch()
        lay.addLayout(head)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)
        for c, name in enumerate(self.COLS):
            if not name:
                continue
            allinea = Qt.AlignLeft if c in (0, 1) else (Qt.AlignCenter if c == 6 else Qt.AlignRight)
            # "TEMPERATURA" copre barra + valore, cosi' non allarga la colonna della barra
            grid.addWidget(label(name, "caption", allinea | Qt.AlignVCenter), 0, c, 1, 2 if c == 1 else 1)
        self.rows = {}
        right = Qt.AlignRight | Qt.AlignVCenter
        for j in (1, 2, 3):
            mid = 10 * leg + j
            name = label(f"J{j}  <span style='color:{MUTED}'>ID {mid}</span>")
            bar = MiniBar()
            temp, pos, cur, tor = (label(align=right) for _ in range(4))
            for w in (temp, pos, cur, tor):
                w.setMinimumWidth(50)
            pill = Pill()
            for c, w in enumerate((name, bar, temp, pos, cur, tor, pill)):
                grid.addWidget(w, j, c)
            self.rows[mid] = (bar, temp, pos, cur, tor, pill)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

    def update_data(self, motors, th):
        for mid, (bar, temp, pos, cur, tor, pill) in self.rows.items():
            m = motors.get(str(mid), {})
            p = m.get("pos")
            pos.setText(fmt(None if p is None else p * 360, "+.1f", "°"))
            t = m.get("temp")
            if t is None:
                bar.set(0.0, TRACK)
                temp.setText("—")
            else:
                col = th.color(t)
                bar.set((t - 25.0) / (th.fault - 25.0), col)
                temp.setText(f"<span style='color:{col}'>{t:.0f} °C</span>")
                temp.setToolTip(f"Coppia massima a questa temperatura: ~{coppia_disponibile(t, th):.0f} Nm "
                                f"(piena fino a {th.derate:.0f} °C)")
            cur.setText(fmt(m.get("q_A"), ".1f", " A"))
            tor.setText(fmt(m.get("torque"), ".1f", " Nm"))
            modo, fault = m.get("mode"), m.get("fault", 0)
            if m.get("anom"):
                pill.set(m["anom"].upper(), RED)
            elif not m.get("ok"):
                pill.set("NO RISPOSTA", RED)
            elif modo == MODO_FAULT:
                pill.set(f"FAULT {fault}", RED)
            elif fault:   # codice presente senza fault: e' un limite attivo
                pill.set(LIMIT_NAMES.get(fault, f"LIM {fault}"), YELLOW if fault == 99 else RED)
            else:
                nome = MODE_NAMES.get(modo, f"MODO {modo}")
                pill.set(nome, MUTED if modo == 0 else GREEN)


class KeyValueCard(QFrame):
    def __init__(self, title, keys, colonne=1):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 8, 16, 9)
        lay.setSpacing(4)
        lay.addWidget(label(title, "title"))
        griglia = QGridLayout()
        griglia.setHorizontalSpacing(10)
        griglia.setVerticalSpacing(3)
        self.values = {}
        per_col = math.ceil(len(keys) / colonne)
        for i, k in enumerate(keys):
            r, c = i % per_col, i // per_col
            v = label()
            v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.values[k] = v
            griglia.addWidget(label(k, "muted"), r, 3 * c)
            griglia.addWidget(v, r, 3 * c + 1)
            if c < colonne - 1:
                griglia.setColumnMinimumWidth(3 * c + 2, 22)
        lay.addLayout(griglia)
        lay.addStretch()

    def set(self, key, text, col=None):
        self.values[key].setText(f"<span style='color:{col}'>{text}</span>" if col else text)


class StatusTab(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 8, 0, 0)
        root.setSpacing(8)

        # --- barra termica
        therm = card()
        tl = QHBoxLayout(therm)
        tl.setContentsMargins(18, 8, 18, 8)
        tl.setSpacing(22)
        left = QVBoxLayout()
        left.setSpacing(0)
        left.addWidget(label("STATO TERMICO", "caption"))
        self.t_big = label("-- °C", "big")
        self.t_joint = label("", "muted")
        left.addWidget(self.t_big)
        left.addWidget(self.t_joint)
        tl.addLayout(left)
        self.t_bar = ThermalBar()
        tl.addWidget(self.t_bar, 1)
        right = QVBoxLayout()
        right.setSpacing(2)
        self.t_state = label("", "title", Qt.AlignRight)
        self.t_eta = label("", "muted", Qt.AlignRight)
        right.addStretch()
        right.addWidget(self.t_state)
        right.addWidget(self.t_eta)
        right.addStretch()
        tl.addLayout(right)
        for w in (self.t_big, self.t_joint):
            w.setMinimumWidth(130)
        self.t_state.setMinimumWidth(130)
        root.addWidget(therm)

        # --- schede
        self.legs = {leg: LegCard(leg) for leg in LEG_GRID}
        self.batt = KeyValueCard("Batteria", ["Tensione", "Corrente stimata", "Potenza"])
        chiavi_sys = ["Modalità", "Lettura moteus", "Ciclo più lungo", "Risposte perse (10 s)", "CPU Pi",
                      "Temperatura Pi", "Spazio /data", "Server acceso da", "Black box sul Pi", "Ultimo sul Mac"]
        self.sys = KeyValueCard("Sistema", chiavi_sys, colonne=2)
        self.imu = KeyValueCard("IMU (pi3hat)", ["Roll", "Pitch", "Yaw", "Velocità angolare", "Accelerazione"])
        self.sanity = card()
        sl = QVBoxLayout(self.sanity)
        sl.setContentsMargins(16, 8, 16, 9)
        sl.setSpacing(4)
        sh = QHBoxLayout()
        sh.addWidget(label("Sanity check", "title"))
        sh.addSpacing(10)
        self.go = Pill()
        sh.addWidget(self.go)
        sh.addStretch()
        sl.addLayout(sh)
        # striscia a tre colonne, una riga per voce (16 nov: in colonna a destra era piu' alta delle
        # gambe e lasciava buchi tra le schede)
        griglia_s = QGridLayout()
        griglia_s.setHorizontalSpacing(24)
        griglia_s.setVerticalSpacing(1)
        self.sanity_rows = []
        for i in range(15):
            row = label("", "muted")
            row.setWordWrap(False)
            row.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            row.setFixedHeight(row.fontMetrics().height() + 4)
            row.hide()
            self.sanity_rows.append(row)
            griglia_s.addWidget(row, i // 3, i % 3)
        for c in range(3):
            griglia_s.setColumnStretch(c, 1)
        sl.addLayout(griglia_s)
        root.addWidget(self.sanity)

        legs = QGridLayout()
        legs.setSpacing(8)
        for leg, (r, c) in LEG_GRID.items():
            legs.addWidget(self.legs[leg], r, c)
        root.addLayout(legs)
        basso = QHBoxLayout()
        basso.setSpacing(8)
        basso.addWidget(self.batt, 2)
        basso.addWidget(self.imu, 2)
        basso.addWidget(self.sys, 5)
        root.addLayout(basso)
        root.addStretch()

    def update_data(self, s):
        th = Thresholds(s["cfg"]["fault_temperature"], s["cfg"]["temperature_margin"])
        motors = s["motors"]
        temps = {k: m["temp"] for k, m in motors.items() if m.get("temp") is not None}
        if temps:
            hot = max(temps, key=temps.get)
            t = temps[hot]
            col = th.color(t)
            self.t_big.setText(f"<span style='color:{col}'>{t:.0f} °C</span>")
            self.t_joint.setText(f"J{int(hot) % 10} gamba {int(hot) // 10}  ·  ID {hot}")
            self.t_bar.set(t, th)
            self.t_state.setText(f"<span style='color:{col}'>{th.state(t)}</span>")
            self.t_eta.setText(("riduzione di coppia attiva" if t >= th.derate
                                else f"{max(1, math.ceil(th.derate - t))} °C alla riduzione")
                               + f" · coppia max ~{coppia_disponibile(t, th):.0f} Nm")
        else:
            self.t_big.setText("-- °C")
            self.t_joint.setText("nessuna lettura")
            self.t_state.setText("")
            self.t_eta.setText("")
        for leg in self.legs.values():
            leg.update_data(motors, th)

        y = s["sys"]
        v = y.get("voltage")
        self.batt.set("Tensione", fmt(v, ".1f", " V"), RED if (v is not None and v < 28.5) else None)
        self.batt.set("Corrente stimata", fmt(y.get("current"), ".1f", " A"))
        self.batt.set("Potenza", fmt(y.get("power"), ".0f", " W"))
        self.sys.set("Modalità", y.get("mode", "—"))
        self.sys.set("Lettura moteus", fmt(y.get("loop_hz"), ".0f", " Hz"))
        self.sys.set("Ciclo più lungo", fmt(y.get("loop_max_ms"), ".1f", " ms"))
        perse = y.get("lost_10s", 0)
        self.sys.set("Risposte perse (10 s)", str(perse), RED if perse else None)
        self.sys.set("CPU Pi", fmt(y.get("cpu"), ".0f", " %"))
        self.sys.set("Temperatura Pi", fmt(y.get("pi_temp"), ".0f", " °C"))
        self.sys.set("Spazio /data", fmt(y.get("data_free_gb"), ".1f", " GB liberi"))
        m, sec = divmod(int(y.get("uptime", 0)), 60)
        self.sys.set("Server acceso da", f"{m} min {sec:02d} s")
        bb = s.get("bb", {})
        if bb.get("recording"):
            self.sys.set("Black box sul Pi", "REGISTRA", RED)
        elif bb.get("auto"):
            self.sys.set("Black box sul Pi", "salvataggio automatico", YELLOW)
        else:
            self.sys.set("Black box sul Pi", f"{bb.get('files', 0)} file")
        imu = s.get("imu")
        if imu:
            self.imu.set("Roll", f"{imu['roll']:+.1f}°")
            self.imu.set("Pitch", f"{imu['pitch']:+.1f}°")
            self.imu.set("Yaw", f"{imu['yaw']:+.1f}°")
            g = math.sqrt(imu["gx"] ** 2 + imu["gy"] ** 2 + imu["gz"] ** 2)
            a = math.sqrt(imu["ax"] ** 2 + imu["ay"] ** 2 + imu["az"] ** 2)
            self.imu.set("Velocità angolare", f"{g:.1f} °/s")
            self.imu.set("Accelerazione", f"{a:.2f} m/s²")
        else:
            for k in ("Roll", "Pitch", "Yaw", "Velocità angolare", "Accelerazione"):
                self.imu.set(k, "—")

        stati = [c[1] for c in s["sanity"]]
        if "fail" in stati:
            self.go.set("NO-GO", RED)
        elif "pending" in stati or "warn" in stati:
            self.go.set("PARZIALE", YELLOW)
        else:
            self.go.set("GO", GREEN)
        segni = {"ok": ("✓", GREEN), "fail": ("✗", RED), "warn": ("!", YELLOW), "pending": ("…", MUTED)}
        for i, row in enumerate(self.sanity_rows):
            if i >= len(s["sanity"]):
                row.hide()
                continue
            nome, stato, dettaglio = s["sanity"][i]
            segno, c = segni.get(stato, ("?", MUTED))
            testo = f"<span style='color:{c}'>{segno}</span>&nbsp;&nbsp;"
            testo += f"<span style='color:{TEXT if stato != 'pending' else MUTED}'>{nome}</span>"
            col_d = c if stato != "ok" else MUTED
            if dettaglio:
                testo += f"&nbsp;&nbsp;<span style='color:{col_d}; font-size:11px'>{dettaglio}</span>"
            row.setText(testo)
            row.setToolTip(f"{nome}: {dettaglio}" if dettaglio else nome)
            row.show()


class ZeroCard(QFrame):
    """Allineamento degli zeri, TEMPORANEO: registra le posizioni di riferimento per gli offset.
    Solo lettura: i giunti si muovono a mano, nessun comando ai motori."""

    PASSI = [("riposo", "Posa di riposo: joint 1 e joint 3 di tutte le gambe allo zero meccanico",
              [10 * g + j for g in (1, 2, 3, 4) for j in (1, 3)])] + [
             (f"j2_{g}", f"Gamba {g} ({NOME}): coscia (joint 2) orizzontale, parallela al corpo — livella sulla coscia",
              [10 * g + 2]) for g, NOME in ((1, "anteriore destra"), (2, "anteriore sinistra"),
                                             (3, "posteriore sinistra"), (4, "posteriore destra"))]

    def __init__(self, source):
        super().__init__()
        self.setObjectName("card")
        self.source = source
        self.ultimo = None
        self.valori = {}                 # passo -> {id: gradi}
        self.salvati = set()             # 27 nov: passi gia' nel file (non registrati in questa sessione)
        try:                             # si parte dal file esistente: registrare un passo non cancella gli altri
            zg = json.loads(_leggi_con_copia("zeri_giunti.json"))
            for k, v in (zg.get("gradi_letti") or {}).items():
                if isinstance(v, dict):
                    self.valori[k] = {str(m): float(g) for m, g in v.items()}
                    self.salvati.add(k)
        except (OSError, ValueError, AttributeError, TypeError):
            pass
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        lay.addWidget(label("Da fare: allineamento degli zeri (temporaneo)", "title"))
        info = label("In sola lettura (motori liberi). Metti i giunti nella posizione indicata e premi Registra. "
                     "Alla fine il file va in Desktop/Astra/zeri_giunti.json: da lì preparo gli offset.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)
        griglia = QGridLayout()
        griglia.setHorizontalSpacing(14)
        griglia.setVerticalSpacing(8)
        self.righe = {}
        for i, (chiave, testo, ids) in enumerate(self.PASSI):
            segno = label("○", "muted")
            t = label(testo)
            t.setWordWrap(True)
            val = label("—", "muted")
            b = QPushButton("Registra")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, c=chiave, ids=ids: self.registra(c, ids))
            for c_, w in enumerate((segno, t, val, b)):
                griglia.addWidget(w, i, c_)
            self.righe[chiave] = (segno, val, b)
        griglia.setColumnStretch(1, 1)
        lay.addLayout(griglia)

    def registra(self, chiave, ids):
        s = self.ultimo
        if not s:
            return
        letti = {str(m): s["motors"].get(str(m), {}).get("pos") for m in ids}
        if any(v is None for v in letti.values()):
            return
        nuovi = {m: round(v * 360.0, 3) for m, v in letti.items()}
        self.source.send("marker", text=f"zero {chiave}: " + ", ".join(f"{m}={g:+.2f}°" for m, g in nuovi.items()))
        # 27 nov: prima il file veniva riscritto con i soli passi di questa sessione (cancellava gli altri).
        # Ora: si rilegge il file, si cambia solo questo passo, e prima di scrivere si fa una copia del vecchio.
        try:
            cartella = CARTELLA_ASTRA
            nome = os.path.join(cartella, "zeri_giunti.json")
            try:
                vecchio_testo = _leggi_con_copia("zeri_giunti.json")
                vecchi = json.loads(vecchio_testo).get("gradi_letti") or {}
            except (OSError, ValueError, AttributeError):
                vecchio_testo, vecchi = None, {}
            tutti = {k: v for k, v in vecchi.items() if isinstance(v, dict)}
            tutti[chiave] = nuovi
            if vecchio_testo:
                cart_bk = os.path.join(cartella, "zeri_backup")
                os.makedirs(cart_bk, exist_ok=True)
                with open(os.path.join(cart_bk, time.strftime("zeri_giunti_%Y-%m-%d_%H-%M-%S.json")), "w") as f:
                    f.write(vecchio_testo)
            with open(nome + ".tmp", "w") as f:
                json.dump({"data": time.strftime("%Y-%m-%d %H:%M"), "gradi_letti": tutti,
                           "nota": "riposo = J1/J3 a zero meccanico; j2_N = coscia orizzontale"}, f, indent=2)
            os.replace(nome + ".tmp", nome)
            self.valori = {k: {str(m): float(g) for m, g in v.items()} for k, v in tutti.items()}
            self.salvati.discard(chiave)
            ricarica_calibrazione()
        except OSError:
            pass

    def update_data(self, s):
        self.ultimo = s
        lettura = bool(s) and s.get("phase") == "lettura"
        for chiave, (segno, val, b) in self.righe.items():
            b.setEnabled(lettura)
            b.setToolTip("" if lettura else "Solo in sola lettura (DISARM prima)")
            v = self.valori.get(chiave)
            if v:
                segno.setText(f"<span style='color:{GREEN}'>✓</span>")
                testo = ("  ".join(f"{m}: {g:+.2f}°" for m, g in v.items()) if len(v) <= 2
                         else f"{len(v)} giunti registrati")
                val.setText(testo + (" (dal file)" if chiave in self.salvati else ""))
            else:
                segno.setText("○")
                val.setText("—")



class Cursore(QSlider):
    """Slider orizzontale che ignora la rotella / lo scorrimento a due dita del trackpad:
    lo scorrimento passa alla pagina, il cursore si muove solo trascinandolo o cliccandolo."""

    def __init__(self):
        super().__init__(Qt.Horizontal)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, e):
        e.ignore()


# ------------------------------------------------------- controllo giunti ----
CARTELLA_ASTRA = os.path.dirname(CARTELLA_BB)
PASSI_GIUNTO = (-5.0, -1.0, -0.1, 0.1, 1.0, 5.0)


def vista_positivo(m):
    """Da dove si guarda il giunto per il verso positivo (tabella del 10 novembre)."""
    g, j = m // 10, m % 10
    if j == 1:
        return "da davanti" if g in (1, 2) else "da dietro"
    return "da destra" if g in (1, 4) else "da sinistra"


# I due file stanno in Desktop/Astra. Leggerli 20 volte al secondo nel thread della finestra
# bloccava la GUI quando il Mac tardava a darli (16 novembre: Desktop sincronizzato, file non
# leggibili per secondi). Ora li legge un thread a parte ogni 2 s e la finestra usa l'ultima copia.
_CAL = {"val": (None, ["lettura dei file in corso"])}
_CAL_ORA = threading.Event()


def leggi_calibrazione():
    """Ultima calibrazione letta dai file (non tocca il disco)."""
    return _CAL["val"]


def ricarica_calibrazione():
    """Da chiamare dopo aver scritto uno dei due file: rilegge subito."""
    _CAL_ORA.set()


def _thread_calibrazione():
    while True:
        try:
            _CAL["val"] = _leggi_calibrazione_file()
        except Exception as e:
            _CAL["val"] = (None, [f"file di calibrazione non leggibili ({e})"])
        _CAL_ORA.wait(2.0)
        _CAL_ORA.clear()


CARTELLA_COPIA = os.path.expanduser("~/.astra")      # fuori da iCloud
CONFIG_TROTTO = os.path.join(CARTELLA_COPIA, "config_trotto.json")   # "Salva config" della scheda Cammina (21 nov)


def _leggi_con_copia(nome):
    """Legge un file di calibrazione dalla Scrivania e ne tiene una copia in ~/.astra. Se la Scrivania non
    lo da' (20 novembre: iCloud aveva lasciato i due file solo nel cloud, \"Resource deadlock avoided\"),
    usa la copia."""
    copia = os.path.join(CARTELLA_COPIA, nome)
    try:
        with open(os.path.join(CARTELLA_ASTRA, nome)) as f:
            testo = f.read()
        json.loads(testo)                            # solo se valido diventa la copia
        try:
            os.makedirs(CARTELLA_COPIA, exist_ok=True)
            vecchio = open(copia).read() if os.path.exists(copia) else None
            if vecchio != testo:
                with open(copia + ".tmp", "w") as f:
                    f.write(testo)
                os.replace(copia + ".tmp", copia)
        except OSError:
            pass
        return testo
    except (OSError, ValueError):
        with open(copia) as f:                       # se manca anche la copia: OSError come prima
            return f.read()


def _leggi_calibrazione_file():
    """Zeri e versi dai file dei due test. Ritorna (calibrazione, cosa manca)."""
    manca = []
    zeri, versi, data = {}, {}, []
    try:
        tv = json.loads(_leggi_con_copia("tabella_versi.json"))
        for k, r in tv.get("versi", {}).items():
            versi[int(k)] = 1 if r.get("positivo") == "antiorario" else -1
        data.append(tv.get("data", ""))
        if len(versi) < 12:
            manca.append(f"prova del verso incompleta ({len(versi)}/12)")
    except (OSError, ValueError, AttributeError):
        manca.append("prova del verso (manca tabella_versi.json)")
    try:
        zg = json.loads(_leggi_con_copia("zeri_giunti.json"))
        letti = zg.get("gradi_letti", {})
        passi = ["riposo"] + [f"j2_{g}" for g in (1, 2, 3, 4)]
        mancano = [p for p in passi if p not in letti]
        for p in passi:
            for k, v in letti.get(p, {}).items():
                zeri[int(k)] = float(v)
        data.append(zg.get("data", ""))
        if mancano:
            manca.append("allineamento degli zeri incompleto (" + ", ".join(mancano) + ")")
    except (OSError, ValueError, AttributeError):
        manca.append("allineamento degli zeri (manca zeri_giunti.json)")
    if manca:
        return None, manca
    return {"zeri": {str(m): v for m, v in zeri.items()}, "versi": {str(m): v for m, v in versi.items()},
            "data": " / ".join(d for d in data if d)}, []


class BarraCorsa(QWidget):
    """Corsa del giunto con lo zero sempre al centro (24 nov): la parte scura e' dove il giunto non arriva,
    il pallino bianco e' la misura, la tacca gialla il bersaglio."""

    def __init__(self):
        super().__init__()
        self.lo, self.hi, self.val, self.bers = -1.0, 1.0, None, None
        self.setMinimumSize(220, 34)

    def imposta(self, corsa, val, bers):
        if corsa:
            self.lo, self.hi = corsa
        self.val, self.bers = val, bers
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        m, y = 46, 12
        span = max(abs(self.lo), abs(self.hi), 1.0)

        def x(g):
            return m + (max(-span, min(span, g)) + span) / (2 * span) * (w - 2 * m)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#15181d"))
        p.drawRoundedRect(QRectF(m, y - 3, w - 2 * m, 6), 3, 3)
        p.setBrush(QColor(TRACK))
        p.drawRoundedRect(QRectF(x(self.lo), y - 3, x(self.hi) - x(self.lo), 6), 3, 3)
        if self.val is not None:
            a, b = sorted((0.0, self.val))
            p.setBrush(QColor(BLUE))
            p.drawRoundedRect(QRectF(x(a), y - 3, x(b) - x(a), 6), 3, 3)
        p.setPen(QPen(QColor(TEXT), 1.5))
        p.drawLine(QPointF(x(0), y - 8), QPointF(x(0), y + 8))
        f = QFont(self.font())
        f.setPointSize(9)
        p.setFont(f)
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(0, y - 8, m - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{self.lo:+.0f}°")
        p.drawText(QRectF(w - m + 6, y - 8, m - 6, 16), Qt.AlignLeft | Qt.AlignVCenter, f"{self.hi:+.0f}°")
        p.drawText(QRectF(x(0) - 20, y + 8, 40, 14), Qt.AlignCenter, "0")
        if self.bers is not None:
            p.setPen(QPen(QColor(YELLOW), 2.5))
            p.drawLine(QPointF(x(self.bers), y - 10), QPointF(x(self.bers), y + 10))
        if self.val is not None:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(TEXT))
            p.drawEllipse(QPointF(x(self.val), y), 7, 7)
        p.end()


class RigaGiunto(QWidget):
    """Un giunto (24 nov, proposta C2): numero grande, passi -10 -1 +1 +10, casella "vai a" e barra della corsa."""

    def __init__(self, m, pannello):
        super().__init__()
        self.m, self.p = m, pannello
        self.corsa = None              # arriva dal Pi con la calibrazione
        self.bersaglio = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(8)
        nome = label(f"J{m % 10} · {m}")
        nome.setToolTip(f"+ = antiorario visto {vista_positivo(m)}")
        nome.setFixedWidth(64)
        lay.addWidget(nome)
        self.tieni = QPushButton("Tieni")
        self.tieni.setObjectName("tieni")
        self.tieni.setCheckable(True)
        self.tieni.setCursor(Qt.PointingHandCursor)
        self.tieni.setToolTip("Tieni: il giunto resta dove e' e si puo' muovere.\n"
                              "Rilascia: coppia zero, il giunto torna libero (la gamba puo' cadere).")
        self.tieni.clicked.connect(self.premi_tieni)
        lay.addWidget(self.tieni)
        self.grande = QLabel("—")
        self.grande.setFixedWidth(92)
        self.grande.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.grande.setStyleSheet("font-family: Menlo, monospace; font-size: 18px; font-weight: 700;")
        lay.addWidget(self.grande)
        self.bottoni = []
        for d in (-10.0, -1.0, 1.0, 10.0):
            b = QPushButton(f"{d:+g}".replace("-", "−"))
            b.setObjectName("passo")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, d=d: self.vai((self.bersaglio or 0.0) + d))
            self.bottoni.append(b)
            lay.addWidget(b)
        self.casella = QLineEdit()
        self.casella.setPlaceholderText("vai a…")
        self.casella.setFixedWidth(80)
        self.casella.setToolTip("Scrivi l'angolo (es. 45 o -12,5) e premi Invio")
        self.casella.setStyleSheet(f"QLineEdit {{ background: {CARD}; color: {TEXT}; border: 1px solid {CARD_EDGE}; "
                                   f"border-radius: 6px; padding: 3px 6px; }} QLineEdit:disabled {{ color: #5a606b; }}")
        self.casella.returnPressed.connect(self.premi_casella)
        lay.addWidget(self.casella)
        self.barra = BarraCorsa()
        lay.addWidget(self.barra, 1)
        self.val = label("")
        self.val.setFixedWidth(120)
        self.val.setStyleSheet("font-family: Menlo, monospace; font-size: 11px;")
        lay.addWidget(self.val)

    def premi_casella(self):
        testo = self.casella.text().strip().replace(",", ".").replace("°", "")
        try:
            gradi = float(testo)
        except ValueError:
            self.casella.selectAll()
            return
        self.casella.clear()
        self.vai(gradi)

    def premi_tieni(self):
        tenuto = not self.tieni.isChecked()       # stato prima del clic
        if tenuto:
            self.p.source.send("giunto_rilascia", id=self.m)
        else:
            self.p.source.send("giunto_tieni", id=self.m)
        self.tieni.setChecked(tenuto)             # lo stato vero arriva dal Pi

    def vai(self, gradi):
        if self.bersaglio is None or self.corsa is None or not math.isfinite(gradi):
            return
        lo, hi = self.corsa
        gradi = round(max(lo, min(hi, gradi)), 1)
        self.bersaglio = gradi
        self.p.source.send("giunto_vai", id=self.m, gradi=gradi, vel=self.p.vel)

    def aggiorna(self, attivo, g):
        corsa = (g.get("corsa") or {}).get(str(self.m))
        if corsa:
            self.corsa = tuple(corsa)
        misura = (g.get("gradi") or {}).get(str(self.m))
        tenuto = (g.get("tenuti") or {}).get(str(self.m))
        self.tieni.setEnabled(attivo or bool(tenuto))
        self.tieni.setChecked(bool(tenuto))
        self.tieni.setText("Rilascia" if tenuto else "Tieni")
        mobile = attivo and bool(tenuto)
        for b in self.bottoni:
            b.setEnabled(mobile)
        self.casella.setEnabled(mobile)
        self.bersaglio = tenuto["bersaglio"] if tenuto else None
        self.barra.imposta(self.corsa, misura, self.bersaglio)
        self.grande.setText("—" if misura is None else f"{misura:+.1f}°")
        if tenuto:
            scarto = abs(misura - self.bersaglio) if misura is not None else 0
            col = YELLOW if scarto > 1.0 else MUTED
            self.val.setText(f"<span style='color:{col}'>→ {self.bersaglio:+.1f}°</span>")
        else:
            self.val.setText(f"<span style='color:{MUTED}'>libero</span>")


class GiuntiCard(QFrame):
    """Comando dei singoli giunti. Bloccato finche' mancano la prova del verso e l'allineamento
    degli zeri: senza i due file la GUI non manda la calibrazione e il Pi rifiuta ogni comando."""

    def __init__(self, source):
        super().__init__()
        self.setObjectName("card")
        self.source = source
        self.vel = "normale"           # 24 nov: a mano era troppo lento (prima "lento" 10 gradi/s)
        self.cal_firma = None          # calibrazione gia' mandata in questa connessione
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(4)
        testa = QHBoxLayout()
        testa.addWidget(label("Controllo dei giunti", "title"))
        testa.addStretch()
        self.vel_b = {}
        testa.addWidget(label("Velocità", "muted"))
        for chiave, testo in (("fine", "Fine 3°/s"), ("lento", "Lento 10°/s"), ("normale", "Normale 25°/s"),
                              ("veloce", "Veloce 60°/s")):
            b = QPushButton(testo)
            b.setObjectName("vel")
            b.setCheckable(True)
            b.setChecked(chiave == self.vel)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=chiave: self.scegli_vel(k))
            self.vel_b[chiave] = b
            testa.addWidget(b)
        self.home = QPushButton("Tutti a 0°")
        self.home.setCursor(Qt.PointingHandCursor)
        self.home.setToolTip("Tiene tutti i giunti e li porta allo zero dell'allineamento:\n"
                             "joint 1 e joint 3 allo zero meccanico, joint 2 con la coscia orizzontale.")
        self.home.clicked.connect(self.premi_home)
        testa.addWidget(self.home)
        self.rilascia = QPushButton("Rilascia tutti")
        self.rilascia.setCursor(Qt.PointingHandCursor)
        self.rilascia.clicked.connect(self.premi_rilascia)
        testa.addWidget(self.rilascia)
        lay.addLayout(testa)
        self.stato = label("")
        self.stato.setWordWrap(True)
        lay.addWidget(self.stato)
        info = label("Tieni blocca il giunto dov'è; poi lo sposti con i passi o scrivendo l'angolo nella casella (Invio). "
                     "La barra ha lo zero al centro: pallino = misura, tacca gialla = bersaglio, parte scura = dove il giunto "
                     "non arriva. Il Pi limita velocità, accelerazione e coppia (10 Nm), non supera i limiti dei moteus "
                     "e, se il giunto non arriva, smette di spingere. STOP accuccia anche i giunti tenuti.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.righe = {}
        for g in (1, 2, 3, 4):
            lay.addWidget(label(f"GAMBA {g} · {LEGS[g].upper()}", "caption"))
            for j in (1, 2, 3):
                r = RigaGiunto(10 * g + j, self)
                self.righe[r.m] = r
                lay.addWidget(r)

    def scegli_vel(self, k):
        self.vel = k
        for chiave, b in self.vel_b.items():
            b.setChecked(chiave == k)

    def premi_home(self):
        r = QMessageBox.question(self, "Portare tutti i giunti a 0°?",
                                 "Tutti i 12 giunti vengono tenuti e portati allo zero dell'allineamento "
                                 f"(velocità: {self.vel_b[self.vel].text()}).\n\n"
                                 "Joint 1 e joint 3: zero meccanico. Joint 2: coscia orizzontale.\n\nProcedere?",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("giunti_home", vel=self.vel)

    def premi_rilascia(self):
        r = QMessageBox.question(self, "Rilasciare tutti i giunti?",
                                 "I giunti tenuti tornano senza coppia: le gambe sollevate cadono.\n\n"
                                 "Per fermarti in sicurezza usa STOP (accuccia).\n\nRilasciare?",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("giunto_rilascia", id="tutti")

    def update_data(self, s):
        cal, manca = leggi_calibrazione()
        g = (s or {}).get("giunti") or {}
        # manda la calibrazione a ogni connessione e di nuovo se i file cambiano (anche se il Pi
        # ne ha gia' una: cosi' una correzione fatta ai file arriva senza riavviare il server)
        if not s:
            self.cal_firma = None
        elif cal and not g.get("tenuti"):     # con giunti tenuti il Pi non la cambia: si aspetta
            firma = json.dumps(cal, sort_keys=True)
            if firma != self.cal_firma:
                self.source.send("calibrazione", **cal)
                self.cal_firma = firma
        armato = bool(s) and s.get("phase") == "armato" and not s.get("micro_running") \
            and not s.get("home_running") and not (s.get("verso") or {}).get("running")
        attivo = armato and bool(g.get("cal"))
        if manca:
            testo = (f"<span style='color:{RED}'>Bloccato.</span> Mancano: " + "; ".join(manca) +
                     ". I file arrivano dai due test nell'archivio della scheda Taratura.")
        elif not s:
            testo = f"<span style='color:{MUTED}'>Non connesso</span>"
        elif not g.get("cal"):
            testo = f"<span style='color:{RED}'>Bloccato.</span> Calibrazione {g.get('cal_info', '')}"
        elif not armato:
            testo = (f"<span style='color:{GREEN}'>Calibrazione {g.get('cal_info', '')}.</span> "
                     f"<span style='color:{MUTED}'>Premi ARM e aspetta la fine del controllo encoder.</span>")
        else:
            n = len(g.get("tenuti") or {})
            testo = f"<span style='color:{GREEN}'>Pronto.</span> Giunti tenuti: {n}"
        self.stato.setText(testo)
        self.rilascia.setEnabled(bool(g.get("tenuti")))
        self.home.setEnabled(attivo)
        for r in self.righe.values():
            r.aggiorna(attivo, g)


# ---------------------------------------------------------------- corpo (IK) ----
ASSI_CORPO = (  # chiave, nome, unita', minimo, massimo, passo dello slider, aiuto
    ("h", "Altezza", "mm", 280, 440, 1, "altezza del centro del corpo da terra"),
    ("tx", "Avanti", "mm", -60, 140, 1, "+ sposta il corpo verso il muso"),
    ("ty", "Lato", "mm", -60, 60, 1, "+ sposta il corpo verso sinistra"),
    ("roll", "Roll", "°", -25, 25, 0.5, "+ alza il fianco sinistro"),
    ("pitch", "Pitch", "°", -20, 20, 0.5, "+ abbassa il muso"),
    ("yaw", "Yaw", "°", -20, 20, 0.5, "+ gira verso sinistra"),
)
NEUTRA_GUI = {"h": 400.0, "tx": 60.0, "ty": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}   # tx: baricentro indietro


class CorpoTab(QWidget):
    """Plancia di comando del robot: stato grande, Alzati / Siediti / Show / Ferma, e la posa del
    corpo con i cursori quando e' in piedi. (16 novembre: tolte la prova di una gamba, la
    calibrazione della posa e la tabella degli angoli.)"""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.fase = None
        self.modo = None
        self.attiva = False            # posa del corpo comandabile con i cursori
        self.da_mandare = False
        self.ik_dati = {}
        self.ultimo_s = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 20)
        root.setSpacing(14)

        # ---- plancia
        c = card()
        lay = QVBoxLayout(c)
        lay.setContentsMargins(22, 18, 22, 20)
        lay.setSpacing(12)
        riga = QHBoxLayout()
        sinistra = QVBoxLayout()
        sinistra.setSpacing(2)
        self.s_titolo = label("—", "caption")
        self.s_titolo.setText("STATO DEL ROBOT")
        sinistra.addWidget(self.s_titolo)
        self.s_grande = QLabel("—")
        self.s_grande.setStyleSheet("font-size: 30px; font-weight: 700; letter-spacing: 1px;")
        sinistra.addWidget(self.s_grande)
        self.s_dettaglio = label("", "muted")
        self.s_dettaglio.setWordWrap(True)
        sinistra.addWidget(self.s_dettaglio)
        riga.addLayout(sinistra, 1)
        destra = QVBoxLayout()
        destra.setSpacing(2)
        destra.addWidget(label("POSA", "caption", Qt.AlignRight))
        self.s_posa = QLabel("—")
        self.s_posa.setAlignment(Qt.AlignRight)
        self.s_posa.setStyleSheet("font-family: Menlo, monospace; font-size: 13px;")
        destra.addWidget(self.s_posa)
        destra.addStretch()
        riga.addLayout(destra)
        lay.addLayout(riga)
        self.barra = QProgressBar()
        self.barra.setRange(0, 1000)
        self.barra.setTextVisible(False)
        self.barra.setFixedHeight(8)
        lay.addWidget(self.barra)

        bottoni = QGridLayout()
        bottoni.setHorizontalSpacing(10)
        self.b_alzati = QPushButton("Alzati")
        self.b_siediti = QPushButton("Siediti")
        self.b_show = QPushButton("Show")
        self.b_ferma = QPushButton("Pausa")
        for i, (b, sotto) in enumerate(((self.b_alzati, "1,5 s, poi giù piano a 400 mm"),
                                        (self.b_siediti, "~3 s, piano all'atterraggio"),
                                        (self.b_show, "~20 s: roll, pitch, yaw, cerchio"),
                                        (self.b_ferma, "pausa dell'alzata / ferma lo show"))):
            b.setObjectName("grande")
            b.setCursor(Qt.PointingHandCursor)
            bottoni.addWidget(b, 0, i)
            bottoni.addWidget(label(sotto, "muted", Qt.AlignCenter), 1, i)
            bottoni.setColumnStretch(i, 1)
        self.b_alzati.clicked.connect(self.premi_alzati)
        self.b_siediti.clicked.connect(lambda: self.source.send("siediti"))
        self.b_show.clicked.connect(self.premi_show)
        self.b_ferma.clicked.connect(self.premi_ferma)
        lay.addLayout(bottoni)
        self.s_problemi = label("")
        self.s_problemi.setWordWrap(True)
        lay.addWidget(self.s_problemi)
        nota = label("STOP (in alto) ferma tutto e fa sedere il robot. Se un giunto resta indietro di oltre 5° "
                     "l'alzata si mette in pausa; dopo 3 s si ferma.", "muted")
        nota.setWordWrap(True)
        lay.addWidget(nota)
        root.addWidget(c)

        # ---- posa del corpo
        c2 = card()
        l2 = QVBoxLayout(c2)
        l2.setContentsMargins(18, 14, 18, 16)
        l2.setSpacing(10)
        testa = QHBoxLayout()
        testa.addWidget(label("Posa del corpo", "title"))
        testa.addStretch()
        self.b_riassesta = QPushButton("Riassesta (su e giù 15 mm)")
        self.b_riassesta.setCursor(Qt.PointingHandCursor)
        self.b_riassesta.setToolTip("Il corpo sale di 15 mm e torna giù (~2 s): dopo una spinta ritrova l'attrito\n"
                                    "a favore e i joint 3 tornano a ~4,4 Nm invece di 7-9.")
        self.b_riassesta.clicked.connect(lambda: self.source.send("riassesta"))
        testa.addWidget(self.b_riassesta)
        # 25 nov sera: atterraggio dimostrativo (profilo migliore trovato finora); ripremuto torna in piedi normale
        self.b_atterra = QPushButton("Atterraggio")
        self.b_atterra.setObjectName("vel")
        self.b_atterra.setCheckable(True)
        self.b_atterra.setCursor(Qt.PointingHandCursor)
        self.b_atterra.setToolTip("Il robot va a 440 mm e ogni volta che lo sollevi e lo lasci atterra frenando con il "
                                  "profilo migliore trovato finora. Al massimo ~20 cm dai piedi.\nRipremi: torna in piedi normale.")
        self.b_atterra.clicked.connect(self.premi_atterra)
        testa.addWidget(self.b_atterra)
        # 27 nov: salto (si abbassa, spinta, volo, atterraggio H); altezze a salire
        self.b_salto = QPushButton("Salto")
        self.b_salto.setObjectName("vel")
        self.b_salto.setCheckable(True)
        self.b_salto.setCursor(Qt.PointingHandCursor)
        self.b_salto.setToolTip("Il robot va a 440 mm; scegli l'altezza e premi Salta: si abbassa a 320 mm, spinge a "
                                "tutta coppia fino a 420 e stacca, in volo allunga le gambe e atterra con H.\n"
                                "Prima volta 5 cm, poi al massimo +5 cm oltre l'ultimo riuscito. Ripremi: torna in piedi.")
        self.b_salto.clicked.connect(self.premi_salto)
        testa.addWidget(self.b_salto)
        self.b_atterra.hide()                          # 30 nov: Atterraggio e Salto nella scheda Dinamica
        self.b_salto.hide()
        self.b_neutra = QPushButton("Posa in piedi")
        self.b_neutra.setCursor(Qt.PointingHandCursor)
        self.b_neutra.setToolTip("Riporta i cursori a 400 mm, avanti 60 mm, senza rotazioni")
        self.b_neutra.clicked.connect(self.premi_neutra)
        testa.addWidget(self.b_neutra)
        l2.addLayout(testa)
        self.p_stato = label("", "muted")
        self.p_stato.setWordWrap(True)
        l2.addWidget(self.p_stato)
        self.riga_salto = QWidget()
        rs = QHBoxLayout(self.riga_salto)
        rs.setContentsMargins(0, 0, 0, 0)
        rs.setSpacing(6)
        rs.addWidget(label("Altezza del salto"))
        self.salto_cm = 5
        self.b_salto_meno = QPushButton("−")
        self.b_salto_piu = QPushButton("+")
        self.l_salto_cm = QLabel("5 cm")
        self.l_salto_cm.setStyleSheet("font-family: Menlo, monospace; font-size: 15px; font-weight: 700; padding: 0 6px;")
        for b, d in ((self.b_salto_meno, -1), (self.b_salto_piu, 1)):
            b.setObjectName("passo")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, d=d: self.cambia_salto(d))
        rs.addWidget(self.b_salto_meno)
        rs.addWidget(self.l_salto_cm)
        rs.addWidget(self.b_salto_piu)
        self.b_salta = QPushButton("Salta")
        self.b_salta.setObjectName("grande")
        self.b_salta.setStyleSheet("padding: 8px 26px; font-size: 15px;")
        self.b_salta.setCursor(Qt.PointingHandCursor)
        self.b_salta.clicked.connect(self.premi_salta)
        rs.addWidget(self.b_salta)
        self.l_salto_info = label("", "muted")
        self.l_salto_info.setWordWrap(True)
        rs.addWidget(self.l_salto_info, 1)
        self.riga_salto.setVisible(False)
        l2.addWidget(self.riga_salto)
        self.cursori, self.valori, self.reali = {}, {}, {}
        griglia = QGridLayout()
        griglia.setHorizontalSpacing(12)
        griglia.setVerticalSpacing(6)
        for r, (k, nome, u, lo, hi, passo, aiuto) in enumerate(ASSI_CORPO):
            n = label(f"{nome}<br><span style='color:{MUTED}; font-size:10px'>{aiuto}</span>")
            n.setFixedWidth(190)
            griglia.addWidget(n, r, 0)
            sl = Cursore()
            scala = 1 / passo
            sl.setRange(int(lo * scala), int(hi * scala))
            sl.setValue(int(round(NEUTRA_GUI[k] * scala)))
            sl.valueChanged.connect(lambda _v, k=k: self.cambiato(k))
            sl.setProperty("scala", scala)
            griglia.addWidget(sl, r, 1)
            v = label("")
            v.setFixedWidth(80)
            v.setStyleSheet("font-family: Menlo, monospace; font-size: 12px;")
            griglia.addWidget(v, r, 2)
            reale = label("", "muted")
            reale.setFixedWidth(130)
            reale.setStyleSheet(f"font-family: Menlo, monospace; font-size: 11px; color: {MUTED};")
            griglia.addWidget(reale, r, 3)
            self.cursori[k], self.valori[k], self.reali[k] = sl, v, reale
        griglia.setColumnStretch(1, 1)
        l2.addLayout(griglia)
        info = label("Piedi fermi a terra: il corpo segue i cursori a velocità limitata (30 mm/s, 10°/s). "
                     "Se una posa supera i limiti o porta a collisioni, il Pi si ferma all'ultima posa valida. "
                     "Durante lo show, la discesa dopo l'alzata e il riassesta i cursori non contano. "
                     "Riassesta: dopo una spinta i joint 3 salgono a 7-9 Nm; un su e giù di 15 mm li riporta a ~4,4.",
                     "muted")
        info.setWordWrap(True)
        l2.addWidget(info)
        root.addWidget(c2)
        root.addStretch()

        self.timer = QTimer(self)                # al massimo 20 invii al secondo
        self.timer.timeout.connect(self.invia)
        self.timer.start(50)
        for k in self.cursori:
            self.cambiato(k, invia=False)

    # ---- comandi
    def premi_alzati(self):
        if self.modo == "alzati":             # in pausa: riprende senza chiedere
            return self.source.send("alzati")
        r = QMessageBox.question(self, "Alzarsi?",
                                 "Tutte le gambe si estendono insieme in 1,5 s fino a 415 mm, poi il corpo scende "
                                 "piano a 400 mm (coppia max 25 Nm).\n\nImbracatura pronta?\n\nProcedere?",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("alzati")

    def premi_show(self):
        durata = self.ik_dati.get("show_durata")
        r = QMessageBox.question(self, "Fare lo show?",
                                 "Sequenza completa" + (f" di circa {durata:.0f} s" if durata else "") + ": alzata "
                                 "(se seduto), roll ±25°, pitch ±17°, yaw ±20°, cerchio, seduta.\n"
                                 "I giunti girano fino a ~115°/s, più in fretta dei cursori.\n\n"
                                 "Spazio libero intorno e imbracatura pronta?\n\nProcedere?",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("show")

    def premi_ferma(self):
        if self.ik_dati.get("show"):
            self.source.send("show_ferma")
        elif self.modo == "alzati":
            self.source.send("alzati_pausa")

    def premi_atterra(self):
        demo = bool((self.ultimo_s or {}).get("caduta") or {}) and bool(((self.ultimo_s or {}).get("caduta") or {}).get("demo"))
        self.b_atterra.setChecked(demo)                 # lo stato vero arriva dal Pi
        if demo:
            self.source.send("caduta_fine")
        else:
            self.source.send("caduta", demo=True)

    def premi_salto(self):
        cd = (self.ultimo_s or {}).get("caduta") or {}
        on = bool(cd.get("salto"))
        self.b_salto.setChecked(on)                     # lo stato vero arriva dal Pi
        if on:
            self.source.send("caduta_fine")
            return
        r = QMessageBox.question(self, "Salto",
                                 "Il robot va a 440 mm. Poi a ogni Salta: si abbassa a 320 mm, spinge a tutta coppia, "
                                 "stacca, in volo allunga le gambe e atterra con H.\n\nSpazio libero, tappetino, giunti "
                                 "sotto 50 °C. Procedere?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("salto")

    def cambia_salto(self, d):
        mx = ((self.ultimo_s or {}).get("caduta") or {}).get("salto_max_cm") or 5
        self.salto_cm = max(1, min(int(mx), self.salto_cm + d))
        self.l_salto_cm.setText(f"{self.salto_cm} cm")

    def premi_salta(self):
        self.source.send("salto_via", cm=self.salto_cm)

    def premi_neutra(self):
        for k, sl in self.cursori.items():
            sl.setValue(int(round(NEUTRA_GUI[k] * sl.property("scala"))))

    # ---- cursori
    def posa(self):
        return {k: sl.value() / sl.property("scala") for k, sl in self.cursori.items()}

    def cambiato(self, k, invia=True):
        _, nome, u, *_ = next(a for a in ASSI_CORPO if a[0] == k)
        v = self.posa()[k]
        self.valori[k].setText(f"{v:+.1f} {u}" if k != "h" else f"{v:.0f} {u}")
        if invia:
            self.da_mandare = True

    def invia(self):
        if self.da_mandare and self.attiva:
            self.source.send("ik_posa", posa=self.posa())
        self.da_mandare = False

    # ---- stato
    def update_data(self, s):
        s = s or {}
        self.ultimo_s = s
        ik = s.get("ik") or {}
        self.ik_dati = ik
        self.fase, self.modo = ik.get("fase"), ik.get("modo")
        armato = s.get("phase") == "armato"
        sh = ik.get("show")
        blocco = ik.get("blocco", "")
        problemi = ik.get("problemi") or []
        st = ik.get("set") or {}
        col, grande, dett, prog = MUTED, "—", "", 0.0
        if not s:
            grande, dett = "NON CONNESSO", "La GUI non raggiunge il Pi."
        elif s.get("phase") == "accuccia":
            col, grande, dett = RED, "SI ACCUCCIA", "STOP o anomalia: il robot si siede e va in sola lettura."
        elif not armato:
            grande, dett = "NON ARMATO", "Premi ARM: controllo encoder e homing, poi i comandi si sbloccano."
        elif s.get("micro_running") or s.get("home_running"):
            col, grande, dett = YELLOW, "PREPARAZIONE", "Controllo encoder e homing in corso…"
        elif sh and self.modo == "corpo" and not ik.get("assesta") and sh.get("fase") != "Alzata":
            col, grande = YELLOW, "SHOW · " + (sh.get("fase") or "").upper()
            dett = f"{sh.get('t', 0):.1f} / {sh.get('tot', 0):.1f} s di mosse, poi seduta."
            prog = sh.get("t", 0) / max(sh.get("tot", 1), 0.1)
        elif self.modo == "alzati":
            v = ik.get("verso", 0)
            prog = ik.get("s", 0)
            if v > 0:
                col, grande = YELLOW, "SI ALZA" + (" · SHOW" if sh else "")
            elif v < 0:
                col, grande = YELLOW, "SI SIEDE"
            else:
                col, grande = (RED if problemi else MUTED), "IN PAUSA"
            dett = f"{100 * prog:.0f}% · anca a ~{ik.get('altezza', 0):.0f} mm da terra"
        elif self.modo == "corpo" and (s.get("trotto") or {}).get("attivo"):
            tr = s["trotto"]
            col = RED if tr.get("emergenza") else YELLOW
            grande = "EMERGENZA" if tr.get("emergenza") else ("PASSO SUL POSTO" if tr.get("sul_posto") else "TROTTO")
            dett, prog = "Comandi nella scheda Cammina (Ferma, Siediti).", tr.get("p", 0.0)
        elif self.modo == "corpo" and ik.get("poi_trotto"):
            col, grande, dett, prog = YELLOW, "POSA DI MARCIA", "Il corpo va nella posa di marcia, poi parte il trotto.", 1.0
        elif self.modo == "corpo" and s.get("caduta"):
            cd = s["caduta"]
            col = YELLOW if cd.get("fase") in ("sospeso", "cade", "impatto") else GREEN
            grande = ("SALTO" if cd.get("salto") else ("ATTERRAGGIO " + str(cd.get("profilo", ""))) if cd.get("demo")
                      else "SERIE DI CADUTE")
            dett, prog = s.get("event", ""), 1.0
        elif self.modo == "corpo" and (s.get("attrito") or {}).get("attivo"):
            col, grande = YELLOW, "TARATURA ATTRITO"
            dett, prog = "Il corpo sale e scende di 20 mm (scheda Taratura).", s["attrito"]["attivo"].get("avanz", 0.0)
        elif self.modo == "corpo" and ik.get("riassesta"):
            col, grande, prog = YELLOW, "RIASSESTA", 1.0
            dett = "Sale di 15 mm e torna giù, per ritrovare l'attrito a favore."
        elif self.modo == "corpo" and ik.get("assesta"):
            col, grande, prog = YELLOW, "ARRIVA", 1.0
            dett = "Scende piano alla posa in piedi (arrivo da sopra)" + (", poi parte lo show." if sh else ".")
        elif self.modo == "corpo" and ik.get("fase") == "transizione":
            col, grande, prog = YELLOW, "IN MOVIMENTO", 1.0
            dett = "I giunti vanno alla posa scelta…"
        elif self.modo == "corpo":
            col, grande, prog = GREEN, "IN PIEDI", 1.0
            dett = "Il corpo segue i cursori qui sotto."
        elif self.modo == "gamba":
            col, grande, dett = YELLOW, "PROVA GAMBA", f"Gamba {ik.get('gamba')} in prova."
        elif blocco:
            col, grande, dett = RED, "BLOCCATO", blocco
        else:
            col, grande, dett = GREEN, "SEDUTO", "Pronto: Alzati o Show."
        self.s_grande.setText(grande)
        self.s_grande.setStyleSheet(f"font-size: 30px; font-weight: 700; letter-spacing: 1px; color: {col};")
        self.s_dettaglio.setText(dett)
        self.barra.setValue(int(1000 * max(0.0, min(1.0, prog))))
        if st and self.modo == "corpo":
            self.s_posa.setText(f"h {st.get('h', 0):.0f} mm · avanti {st.get('tx', 0):+.0f}<br>"
                                f"roll {st.get('roll', 0):+.1f}° · pitch {st.get('pitch', 0):+.1f}° · "
                                f"yaw {st.get('yaw', 0):+.1f}°")
        else:
            self.s_posa.setText("—")
        self.s_problemi.setText(f"<span style='color:{RED}'>Fermo:</span> " + "; ".join(problemi)
                                if problemi and armato else "")

        seduto_pronto = armato and self.modo is None and not blocco and not s.get("home_running") \
            and not s.get("micro_running")
        occupato = bool((s.get("trotto") or {}).get("attivo") or (s.get("attrito") or {}).get("attivo")
                        or ik.get("poi_trotto") or s.get("caduta") or s.get("peso"))
        in_piedi = self.modo == "corpo" and ik.get("fase") == "attiva" and not occupato
        self.b_alzati.setEnabled(seduto_pronto or (self.modo == "alzati" and ik.get("verso", 0) <= 0))
        self.b_alzati.setText("Riprendi" if self.modo == "alzati" and ik.get("verso", 0) == 0 else "Alzati")
        self.b_siediti.setEnabled(armato and self.modo in ("alzati", "corpo"))
        self.b_show.setEnabled(not sh and (seduto_pronto or in_piedi))
        if sh:
            self.b_ferma.setText("Ferma show")
            self.b_ferma.setEnabled(True)
        else:
            self.b_ferma.setText("Pausa")
            self.b_ferma.setEnabled(self.modo == "alzati" and ik.get("verso", 0) != 0)

        # posa del corpo
        self.attiva = in_piedi and not sh and not ik.get("assesta") and not ik.get("riassesta")
        if not s:
            t = "Non connesso."
        elif self.attiva:
            t = f"<span style='color:{GREEN}'>Attiva:</span> il corpo segue i cursori."
        elif in_piedi or occupato:
            t = "In attesa: show, discesa, riassesta, trotto o taratura in corso."
        else:
            t = "Si attiva quando il robot è in piedi (dopo Alzati)."
        self.p_stato.setText(t)
        for sl in self.cursori.values():
            sl.setEnabled(self.attiva)
        self.b_neutra.setEnabled(self.attiva)
        self.b_riassesta.setEnabled(self.attiva)
        cd_ = s.get("caduta") or {}
        salto_on = bool(cd_.get("salto"))
        demo_on = bool(cd_.get("demo")) and not salto_on
        self.b_atterra.setChecked(demo_on)
        self.b_atterra.setText(f"Atterraggio {cd_.get('profilo', '')} ON" if demo_on else
                               f"Atterraggio {s.get('caduta_migliore', '')}".strip())
        self.b_atterra.setEnabled(demo_on or (self.attiva and not cd_))
        in_volo = cd_.get("fase") in ("abbassa", "spinta", "cade", "impatto")
        self.b_salto.setChecked(salto_on)
        self.b_salto.setText("Salto ON" if salto_on else "Salto")
        self.b_salto.setEnabled((salto_on and not in_volo) or (self.attiva and not cd_))
        self.riga_salto.setVisible(False)              # 30 nov: il salto si comanda dalla scheda Dinamica
        if salto_on:
            mx = int(cd_.get("salto_max_cm") or 5)
            if self.salto_cm > mx:
                self.salto_cm = mx
            self.l_salto_cm.setText(f"{self.salto_cm} cm")
            pronto = cd_.get("fase") == "attesa" and not cd_.get("ris_attesa") and bool(st) and all(
                abs(st[k] - (ik.get("target") or {}).get(k, st[k])) < 0.5 for k in st)
            self.b_salta.setEnabled(pronto)
            self.b_salto_meno.setEnabled(self.salto_cm > 1)
            self.b_salto_piu.setEnabled(self.salto_cm < mx)
            fasi = {"posa": "va a 440 mm…", "attesa": "pronto", "abbassa": "si abbassa…", "spinta": "SPINTA",
                    "cade": "in volo", "impatto": "atterra", "ritorno": "torna ai guadagni normali…"}
            info = (f"{fasi.get(cd_.get('fase'), cd_.get('fase'))} · massimo ora {mx} cm"
                    + (f" · migliore riuscito {cd_['salto_ok_cm']} cm" if cd_.get("salto_ok_cm") else ""))
            if cd_.get("avviso"):
                info += f"<br><span style='color:{RED}'>{cd_['avviso']}</span>"
            self.l_salto_info.setText(info)
        for k, l in self.reali.items():
            v = st.get(k) if self.modo == "corpo" else None
            l.setText("" if v is None else f"ora {v:+.1f}" if k != "h" else f"ora {v:.0f}")


class ProvaJ3Card(QFrame):
    """Prova del joint 3 (16 novembre): gioco della cinghia, tibia tenuta a mano."""

    def __init__(self, source):
        super().__init__()
        self.setObjectName("card")
        self.source = source
        self.gamba = 1
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(10)
        testa = QHBoxLayout()
        testa.addWidget(label("Prova joint 3", "title"))
        testa.addStretch()
        testa.addWidget(label("Gamba", "muted"))
        self.b_gamba = {}
        for g in (1, 2, 3, 4):
            b = QPushButton(str(g))
            b.setObjectName("vel")
            b.setCheckable(True)
            b.setChecked(g == self.gamba)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, g=g: self.scegli(g))
            self.b_gamba[g] = b
            testa.addWidget(b)
        self.b_gioco = QPushButton("Gioco (±3 Nm)")
        self.b_ferma = QPushButton("Ferma prova")
        for b in (self.b_gioco, self.b_ferma):
            b.setCursor(Qt.PointingHandCursor)
            testa.addWidget(b)
        self.b_gioco.clicked.connect(self.premi_gioco)
        self.b_ferma.clicked.connect(lambda: self.source.send("prova_j3_ferma"))
        lay.addLayout(testa)
        self.stato = label("")
        self.stato.setWordWrap(True)
        lay.addWidget(self.stato)
        self.ris = label("")
        self.ris.setWordWrap(True)
        self.ris.setStyleSheet("font-family: Menlo, monospace; font-size: 11px;")
        lay.addWidget(self.ris)
        info = label("Robot seduto dopo ARM e homing, una gamba alla volta: tieni ferma la tibia con la mano, "
                     "il motore spinge avanti e indietro fino a 3 Nm per 12 s (12 N alla punta) e misura il gioco "
                     "della cinghia. Se la tibia scappa di oltre 20° la prova si ferma. "
                     "I risultati finiscono anche nella black box.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)

    def scegli(self, g):
        self.gamba = g
        for k, b in self.b_gamba.items():
            b.setChecked(k == g)

    def premi_gioco(self):
        r = QMessageBox.question(self, "Prova del gioco",
                                 f"Joint 3 della gamba {self.gamba}: tieni ferma la tibia con la mano.\n"
                                 "Il motore spinge avanti e indietro fino a 3 Nm per 12 s.\n\nPronto?",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("prova_j3", tipo="gioco", gamba=self.gamba)

    def update_data(self, s):
        s = s or {}
        pj, ris = s.get("prova_j3"), s.get("prova_j3_ris")
        armato = s.get("phase") == "armato"
        if not s:
            t = f"<span style='color:{MUTED}'>Non connesso</span>"
        elif pj:
            t = (f"<span style='color:{YELLOW}'>Prova del gioco in corso</span> su "
                 f"{', '.join(map(str, pj['ids']))}: {pj['t']:.0f} / {pj['tot']:.0f} s")
        elif armato:
            t = f"<span style='color:{GREEN}'>Pronta.</span> Scegli la gamba e tieni la tibia."
        else:
            t = f"<span style='color:{MUTED}'>Serve ARMATO (dopo l'homing).</span>"
        self.stato.setText(t)
        if ris and ris.get("tipo") == "gioco":          # 25 nov: le prove nuove hanno la loro scheda
            testo = ris["testo"].replace("; ", "<br>")
            self.ris.setText("Ultimo gioco: " + testo)
        libero = bool(s) and armato and not pj and not s.get("home_running") and not (s.get("ik") or {}).get("modo")
        self.b_gioco.setEnabled(libero)
        self.b_ferma.setEnabled(bool(pj))


# ------------------------------------------------- cammina e taratura -----
# (19 novembre) trotto a coppie diagonali, passo sul posto e taratura dell'attrito dei joint 3
TROTTO_PARTENZA = {"x": 30.0, "tv": 0.30, "tp": 0.30, "h": 40.0, "s": 10.0, "sp": 5.0, "av": 0.0, "dir": 0.0}
# chiave, nome, aiuto, minimo, massimo, scala (valore = intero / scala), formato
TROTTO_CURSORI = (
    ("x", "Passo x", "trotto continuo: parte e si ferma a rampa, in qualche passo (di lato massimo 5 cm)", 0, 80, 1.0,
     lambda v: f"{v / 10:.1f} cm"),
    ("tv", "Tempo di volo", "su due piedi il robot non sta fermo: il volo deve essere breve", 0.15, 0.80, 100.0,
     lambda v: f"{v:.2f} s"),
    ("tp", "Pausa tra le fasi", "con i 4 piedi a terra, tra un volo e lo spostamento del corpo", 0.0, 2.0, 100.0,
     lambda v: f"{v:.2f} s"),
    ("h", "Altezza del passo", "quanto si alzano i piedi in volo", 10, 60, 1.0, lambda v: f"{v / 10:.1f} cm"),
    ("s", "Spinta gambe a terra", "nel volo le gambe a terra si allungano di tanto (migliore trovato: 10)",
     0, 15, 1.0, lambda v: f"{v:.0f} mm"),
    ("sp", "Spinta in più dietro", "solo gambe posteriori, oltre la spinta: il dietro cede di più",
     0, 10, 1.0, lambda v: f"+{v:.0f} mm"),
    ("av", "Avanzamento nel volo", "parte dell'avanzamento del corpo fatta mentre le altre gambe volano, spinta dalle "
     "gambe a terra (0 = come prima; 100% = trotto continuo, corpo a velocità costante anche nelle pause)", 0.0, 1.0, 100.0, lambda v: f"{100 * v:.0f}%"),
    ("dir", "Correzione direzione", "+ curva a sinistra (corregge la deriva a destra): passo più lungo per le gambe "
     "di destra; − il contrario. Solo in avanti e con la direzione IMU spenta", -0.10, 0.10, 100.0, lambda v: f"{100 * v:+.0f}%"),
)


# verso del trotto: (x avanti, y sinistra), come TROTTO_VERSI nel server
_D = math.sqrt(0.5)
VERSI_TROTTO = {"avanti": (1.0, 0.0), "indietro": (-1.0, 0.0), "sinistra": (0.0, 1.0), "destra": (0.0, -1.0),
                "avanti_sinistra": (_D, _D), "avanti_destra": (_D, -_D),
                "indietro_sinistra": (-_D, _D), "indietro_destra": (-_D, -_D)}
VERSI_SPAZIO = {"avanti": "davanti", "indietro": "dietro", "sinistra": "a sinistra", "destra": "a destra",
                "avanti_sinistra": "davanti a sinistra", "avanti_destra": "davanti a destra",
                "indietro_sinistra": "dietro a sinistra", "indietro_destra": "dietro a destra"}
VERSI_TESTO = {"avanti": "avanti", "indietro": "indietro", "sinistra": "a sinistra", "destra": "a destra",
               "avanti_sinistra": "avanti a sinistra", "avanti_destra": "avanti a destra",
               "indietro_sinistra": "indietro a sinistra", "indietro_destra": "indietro a destra"}
VERSI_BOTTONE = {"avanti": "↑ Avanti", "indietro": "↓ Indietro", "sinistra": "← Sinistra", "destra": "→ Destra",
                 "avanti_sinistra": "↖", "avanti_destra": "↗", "indietro_sinistra": "↙", "indietro_destra": "↘"}
# Partenza per un verso mai salvato (23 nov, prove 12:48): indietro passo 55 e pausa 0,05 (all'indietro i J2
# anteriori portavano molto di piu'); di lato 40 mm (J1 a 16 Nm); in diagonale 50 mm (65 a volo 0,25 e' troppo
# veloce per i giunti). Il resto come avanti, direzione con l'IMU accesa.
# Rotazione sul posto (24 nov): il passo x e' in GRADI per passo (massimo 8 nel Pi). Partenza 6 gradi, volo 0,25,
# pausa 0,05: ~20 gradi/s; a 6 gradi i piedi posteriori si spostano di ~37 mm di lato, come nel passo laterale.
ROTAZIONI = ("ruota_sinistra", "ruota_destra")
VERSI_TESTO.update({"ruota_sinistra": "gira a sinistra", "ruota_destra": "gira a destra"})
VERSI_BOTTONE.update({"ruota_sinistra": "↺ Gira sx", "ruota_destra": "↻ Gira dx"})
VERSI_SPAZIO.update({"ruota_sinistra": "intorno", "ruota_destra": "intorno"})
VERSI_TUTTI = list(VERSI_TROTTO) + list(ROTAZIONI)
VERSI_TESTO.update({"curva_avanti": "avanti in curva", "curva_indietro": "indietro in curva"})
GIRA_DI = (("45", 45.0), ("90", 90.0), ("180", 180.0), ("continuo", 0.0))
VERSI_PARTENZA = {"ruota_sinistra": {"x": 10.0, "tv": 0.25, "tp": 0.05, "h": 30.0},   # 24 nov sera: 10° (~30°/s)
                  "ruota_destra": {"x": 10.0, "tv": 0.25, "tp": 0.05, "h": 30.0},
                  "indietro": {"x": 50.0, "tp": 0.05, "h": 30.0}, "sinistra": {"x": 40.0}, "destra": {"x": 40.0},
                  "avanti_sinistra": {"x": 50.0, "tv": 0.28}, "avanti_destra": {"x": 50.0, "tv": 0.28},
                  "indietro_sinistra": {"x": 50.0, "tv": 0.30, "tp": 0.05, "h": 30.0},
                  "indietro_destra": {"x": 50.0, "tv": 0.30, "tp": 0.05, "h": 30.0}}
# 13:33: indietro con piedi a 40 mm non migliorava; posa di marcia 420/70 (vedi server), passo 50, piedi 30
# (23 nov, 13:16: in diagonale a volo 0,25 il Pi accetta al massimo 45 mm; a 0,28 fino a 55, 50 con la correzione IMU.
#  Indietro: piedi piu' alti, 40 mm: dondolava di lato il doppio che in avanti; in diagonale indietro con 40 mm
#  serve volo 0,30 per lasciare margine alla correzione IMU)


def verso_vettore(verso):
    """(avanti, sinistra) di un verso: nome oppure "a<gradi>" della pallina (0 = avanti, 90 = sinistra)."""
    if verso in VERSI_TROTTO:
        return VERSI_TROTTO[verso]
    try:
        a = math.radians(float(str(verso)[1:])) if str(verso).startswith("a") else None
    except ValueError:
        a = None
    return (math.cos(a), math.sin(a)) if a is not None else (1.0, 0.0)


def verso_testo(verso):
    if verso in VERSI_TESTO:
        return VERSI_TESTO[verso]
    try:
        return f"a {float(str(verso)[1:]):.0f}°"
    except ValueError:
        return str(verso)


def posa_marcia_testo(_verso=None):
    return "420 mm, avanti 65 mm"          # 24 nov sera: una posa sola per tutti i versi (corpo 15 mm piu' indietro)


PALLINA_MORTA = 0.35        # frazione del raggio: dentro, il robot non parte (e si ferma)
PALLINA_AGGANCIO = 20.0     # gradi: vicino ad avanti / indietro / sinistra / destra va dritto
PALLINA_CAMBIO = 15.0       # gradi: direzione cambiata di piu' -> si ferma e riparte


class Pallina(QWidget):
    """Controllo a pallina (23 nov): si trascina la pallina nel cerchio; l'angolo decide la direzione, la
    distanza serve solo a non partire per sbaglio (zona centrale). Lasciata, torna al centro."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(190, 190)
        self.p = None                         # (x, y) normalizzati -1..1, None = al centro
        self.setCursor(Qt.OpenHandCursor)

    def _geo(self):
        r = min(self.width(), self.height()) / 2 - 12
        return self.width() / 2, self.height() / 2, r

    def verso(self):
        """Verso voluto ("avanti", ..., oppure "a<gradi>") o None se la pallina e' al centro."""
        if self.p is None or math.hypot(*self.p) < PALLINA_MORTA:
            return None
        avanti, sinistra = -self.p[1], -self.p[0]
        a = math.degrees(math.atan2(sinistra, avanti))
        for nome, c in (("avanti", 0.0), ("sinistra", 90.0), ("indietro", 180.0), ("destra", -90.0)):
            if abs((a - c + 180.0) % 360.0 - 180.0) <= PALLINA_AGGANCIO:
                return nome
        return f"a{5 * round(a / 5):.0f}"

    def _muovi(self, e):
        cx, cy, r = self._geo()
        x, y = (e.position().x() - cx) / r, (e.position().y() - cy) / r
        d = math.hypot(x, y)
        if d > 1.0:
            x, y = x / d, y / d
        self.p = (x, y)
        self.update()

    def mousePressEvent(self, e):
        self._muovi(e)

    def mouseMoveEvent(self, e):
        self._muovi(e)

    def mouseReleaseEvent(self, e):
        self.p = None
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        cx, cy, r = self._geo()
        acceso = self.isEnabled()
        p.setPen(QPen(QColor(CARD_EDGE), 1.5))
        p.setBrush(QColor("#232730"))
        p.drawEllipse(QPointF(cx, cy), r, r)
        p.setPen(QPen(QColor(CARD_EDGE), 1, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx, cy), r * PALLINA_MORTA, r * PALLINA_MORTA)
        # settori di aggancio (dritto)
        p.setPen(Qt.NoPen)
        col = QColor(BLUE)
        col.setAlpha(28)
        p.setBrush(col)
        for c in (0, 90, 180, 270):
            p.drawPie(QRectF(cx - r, cy - r, 2 * r, 2 * r), int((c + 90 - PALLINA_AGGANCIO) * 16),
                      int(2 * PALLINA_AGGANCIO * 16))
        p.setPen(QColor(MUTED))
        for t, (dx, dy) in (("avanti", (0, -1)), ("indietro", (0, 1)), ("sx", (-1, 0)), ("dx", (1, 0))):
            p.drawText(QRectF(cx + dx * (r - 22) - 30, cy + dy * (r - 12) - 9, 60, 18), Qt.AlignCenter, t)
        v = self.verso()
        if self.p is not None:
            x, y = cx + self.p[0] * r, cy + self.p[1] * r
            p.setPen(QPen(QColor(BLUE if v else MUTED), 2))
            p.drawLine(QPointF(cx, cy), QPointF(x, y))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(BLUE if v else MUTED))
            p.drawEllipse(QPointF(x, y), 13, 13)
        else:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(MUTED if acceso else CARD_EDGE))
            p.drawEllipse(QPointF(cx, cy), 13, 13)
        p.end()


CURVA_SETTORE = 60.0        # gradi dalla verticale: oltre la pallina curva non va (tutta di lato = curva piu' stretta)
CURVA_DRITTO = 8.0          # gradi: vicino alla verticale va dritto
CURVA_X_MAX = 55.0          # mm: passo massimo in curva (24 nov: a 75 e volo 0,25 i giunti esterni vanno troppo veloci)
RUOTA_MORTA = 0.15          # frazione dello slider: dentro, fermo
RUOTA_X = (3.0, 10.0)       # gradi per passo: dal bordo della zona morta a tutto slider


class PallinaCurva(Pallina):
    """Guida (24 nov sera): pallina della camminata in curva. Va solo in due settori, sopra (avanti) e sotto
    (indietro), larghi CURVA_SETTORE dalla verticale; si toccano solo al centro, quindi da avanti a indietro si
    passa per forza dal centro (il robot si ferma). Piu' di lato = curva piu' stretta verso quel lato."""

    def _muovi(self, e):
        cx, cy, r = self._geo()
        x, y = (e.position().x() - cx) / r, (e.position().y() - cy) / r
        d = min(1.0, math.hypot(x, y))
        if d < 1e-6:
            self.p = (0.0, 0.0)
            return self.update()
        a = math.degrees(math.atan2(x, -y if y <= 0 else y))       # angolo dalla verticale del proprio settore
        a = max(-CURVA_SETTORE, min(CURVA_SETTORE, a))
        sy = -1.0 if y <= 0 else 1.0
        self.p = (d * math.sin(math.radians(a)), sy * d * math.cos(math.radians(a)))
        self.update()

    def comando(self):
        """(verso, curva -1..1 con + = sinistra) o None al centro."""
        if self.p is None or math.hypot(*self.p) < PALLINA_MORTA:
            return None
        x, y = self.p
        a = math.degrees(math.atan2(x, abs(y)))                     # + = destra
        c = 0.0 if abs(a) <= CURVA_DRITTO else -math.copysign((abs(a) - CURVA_DRITTO) / (CURVA_SETTORE - CURVA_DRITTO), a)
        return ("curva_avanti" if y < 0 else "curva_indietro"), round(max(-1.0, min(1.0, c)), 2)

    def verso(self):
        c = self.comando()
        return c[0] if c else None

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        cx, cy, r = self._geo()
        acceso = self.isEnabled()
        p.setPen(QPen(QColor(CARD_EDGE), 1.5))
        p.setBrush(QColor("#1b1e24"))
        p.drawEllipse(QPointF(cx, cy), r, r)
        p.setPen(Qt.NoPen)
        col = QColor(BLUE)
        col.setAlpha(40 if acceso else 18)
        p.setBrush(col)
        for c in (90, 270):                                          # settori permessi (sopra, sotto)
            p.drawPie(QRectF(cx - r, cy - r, 2 * r, 2 * r), int((c - CURVA_SETTORE) * 16), int(2 * CURVA_SETTORE * 16))
        p.setPen(QPen(QColor(CARD_EDGE), 1, Qt.DashLine))
        p.setBrush(QColor("#1b1e24"))
        p.drawEllipse(QPointF(cx, cy), r * PALLINA_MORTA, r * PALLINA_MORTA)
        p.setPen(QColor(MUTED))
        for t, (dx, dy) in (("avanti", (0, -1)), ("indietro", (0, 1))):
            p.drawText(QRectF(cx + dx * (r - 22) - 40, cy + dy * (r - 12) - 9, 80, 18), Qt.AlignCenter, t)
        for t, sx in (("↰ sx", -1), ("dx ↱", 1)):
            p.drawText(QRectF(cx + sx * r * 0.72 - 25, cy - r * 0.62, 50, 18), Qt.AlignCenter, t)
        on = self.comando()
        if self.p is not None:
            x, y = cx + self.p[0] * r, cy + self.p[1] * r
            p.setPen(QPen(QColor(BLUE if on else MUTED), 2))
            p.drawLine(QPointF(cx, cy), QPointF(x, y))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(BLUE if on else MUTED))
            p.drawEllipse(QPointF(x, y), 12, 12)
        else:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(MUTED if acceso else CARD_EDGE))
            p.drawEllipse(QPointF(cx, cy), 12, 12)
        p.end()


class SliderRuota(QWidget):
    """Guida (24 nov sera): slider della rotazione sul posto. Trascinato a sinistra gira a sinistra, piu' lontano
    dal centro piu' veloce; lasciato torna al centro (il robot si ferma)."""

    def __init__(self):
        super().__init__()
        self.v = None                                   # -1..1 (+ = destra), None = lasciato
        self.setMinimumHeight(64)
        self.setCursor(Qt.OpenHandCursor)

    def _muovi(self, e):
        m = 22
        w = max(1.0, self.width() - 2 * m)
        self.v = max(-1.0, min(1.0, (e.position().x() - m) / w * 2 - 1))
        self.update()

    def mousePressEvent(self, e):
        self._muovi(e)

    def mouseMoveEvent(self, e):
        self._muovi(e)

    def mouseReleaseEvent(self, e):
        self.v = None
        self.update()

    def comando(self):
        """(verso, gradi per passo) o None nella zona centrale."""
        if self.v is None or abs(self.v) < RUOTA_MORTA:
            return None
        f = (abs(self.v) - RUOTA_MORTA) / (1 - RUOTA_MORTA)
        return ("ruota_destra" if self.v > 0 else "ruota_sinistra"), round(RUOTA_X[0] + f * (RUOTA_X[1] - RUOTA_X[0]), 1)

    def verso(self):
        c = self.comando()
        return c[0] if c else None

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        m, cy = 22, self.height() / 2
        w = self.width() - 2 * m
        acceso = self.isEnabled()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#232730"))
        p.drawRoundedRect(QRectF(m, cy - 7, w, 14), 7, 7)
        col = QColor(BLUE)
        col.setAlpha(45 if acceso else 18)
        p.setBrush(col)
        z = w / 2 * RUOTA_MORTA
        p.drawRoundedRect(QRectF(m, cy - 7, w / 2 - z, 14), 7, 7)
        p.drawRoundedRect(QRectF(m + w / 2 + z, cy - 7, w / 2 - z, 14), 7, 7)
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(m, cy + 10, 90, 18), Qt.AlignLeft, "↺ sinistra")
        p.drawText(QRectF(m + w - 90, cy + 10, 90, 18), Qt.AlignRight, "destra ↻")
        p.drawText(QRectF(m + w / 2 - 40, cy - 28, 80, 18), Qt.AlignCenter, "fermo")
        c = self.comando()
        x = m + w / 2 + (self.v or 0.0) * w / 2
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(BLUE if c else (MUTED if acceso else CARD_EDGE)))
        p.drawEllipse(QPointF(x, cy), 13, 13)
        if c:
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(x - 40, cy - 30, 80, 18), Qt.AlignCenter, f"{c[1]:.0f}°/passo")
        p.end()


def numero(v, fmt=".1f", unita=""):
    return "—" if v is None else f"{v:{fmt}}{unita}".replace(".", ",")


class PiediVista(QWidget):
    """I quattro piedi visti dall'alto: verdi a terra, blu in volo, spostati di quanto sono
    avanti o indietro rispetto al corpo. Gamba 1 avanti a destra, 2 avanti a sinistra,
    3 dietro a sinistra, 4 dietro a destra."""

    def __init__(self):
        super().__init__()
        self.rel, self.volo, self.verso = {g: 0.0 for g in (1, 2, 3, 4)}, set(), "avanti"
        self.setMinimumSize(240, 200)

    def imposta(self, rel, volo, verso="avanti"):
        self.rel, self.volo, self.verso = rel, set(volo), verso
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2 + 4
        bw, bh = 96, 158                              # corpo (in proporzione: largo ~300, lungo ~500 mm)
        scala = bh / 524.0                             # px per mm (anche anteriori-posteriori a ±262 mm)
        p.setPen(QPen(QColor(CARD_EDGE), 1.5))
        p.setBrush(QColor("#232730"))
        p.drawRoundedRect(QRectF(cx - bw / 2, cy - bh / 2, bw, bh), 8, 8)
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(cx - 60, cy - bh / 2 - 24, 120, 18), Qt.AlignCenter, "avanti ↑")
        neutri = {1: (1, -1), 2: (-1, -1), 3: (-1, 1), 4: (1, 1)}
        pos = {}
        ex, ey = verso_vettore(self.verso)                     # x avanti (su), y sinistra (a sinistra)
        for g, (sx, sy) in neutri.items():
            d = self.rel.get(g, 0.0) * scala * 2.0             # x2: spostamenti leggibili
            x = cx + sx * (bw / 2 + 22) - ey * d
            y = cy + sy * (bh / 2 - 6) - ex * d
            pos[g] = (x, y)
        a_terra = [g for g in (1, 2, 3, 4) if g not in self.volo]
        if len(a_terra) == 2:                          # su due piedi: la linea di appoggio
            p.setPen(QPen(QColor(GREEN), 1.2, Qt.DashLine))
            p.drawLine(QPointF(*pos[a_terra[0]]), QPointF(*pos[a_terra[1]]))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(YELLOW))
        p.drawEllipse(QPointF(cx, cy), 6, 6)
        f = QFont()
        f.setBold(True)
        p.setFont(f)
        for g, (x, y) in pos.items():
            col = QColor(BLUE if g in self.volo else GREEN)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            r = 14 if g in self.volo else 12
            p.drawEllipse(QPointF(x, y), r, r)
            p.setPen(QColor("#0b1626"))
            p.drawText(QRectF(x - 12, y - 12, 24, 24), Qt.AlignCenter, str(g))
        p.setFont(QFont())
        y0 = h - 16
        for i, (col, t) in enumerate(((GREEN, "a terra"), (BLUE, "in volo"), (YELLOW, "centro del corpo"))):
            x0 = 14 + i * 84
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(col))
            p.drawEllipse(QPointF(x0, y0), 4, 4)
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(x0 + 8, y0 - 9, 130, 18), Qt.AlignLeft | Qt.AlignVCenter, t)
        p.end()


STILE_NUMERO = "font-size: 20px; font-weight: 700;"


class CamminaTab(QWidget):
    """Trotto a coppie diagonali (schema di Matteo, 19 novembre): una coppia vola in avanti
    con una cicloide, poi il corpo avanza con i 4 piedi a terra, poi l'altra coppia."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.par_letti = False
        self.par_versi = {}          # 23 nov: parametri separati per verso (avanti, indietro, sinistra, destra)
        self.cambiati_t = None
        self.comp_ok = False
        root = QVBoxLayout(self)
        # 24 nov (proposta B scelta da Matteo): pallina grande a sinistra, a destra stato, verso, comandi e numeri;
        # i parametri in un pannello che si apre. Tolti la vista dei piedi e il riquadro "ultimo trotto" separato.
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(8)
        su = QHBoxLayout()
        su.setSpacing(8)

        # ---- Guida (24 nov sera, idea di Matteo): sopra pallina, pallina curva e slider della rotazione; un
        # interruttore li accende (e spegne i pulsanti sotto) e mette il robot nella posa di marcia, dove resta tra
        # un movimento e l'altro. Spenta: torna nella posa in piedi.
        cb = card()
        lb = QVBoxLayout(cb)
        lb.setContentsMargins(14, 8, 14, 8)
        lb.setSpacing(4)
        tb = QHBoxLayout()
        tb.addWidget(label("Guida", "title"))
        self.b_guida = QPushButton("Off")
        self.b_guida.setObjectName("vel")
        self.b_guida.setCheckable(True)
        self.b_guida.setCursor(Qt.PointingHandCursor)
        self.b_guida.setToolTip("Accesa: il robot va nella posa di marcia e ci resta; pallina, curva e rotazione lo "
                                "muovono subito, i pulsanti sotto sono spenti. Spenta: torna nella posa in piedi.")
        self.b_guida.clicked.connect(self.premi_guida)
        tb.addWidget(self.b_guida)
        # 25 nov: modalita' dinamica (bloccata nel server finche' non la sblocchi; si accende da disarmato)
        self.b_din = QPushButton("Dinamica 🔒")
        self.b_din.setObjectName("vel")
        self.b_din.setCheckable(True)
        self.b_din.setCursor(Qt.PointingHandCursor)
        self.b_din.clicked.connect(self.premi_dinamica)
        tb.addWidget(self.b_din)
        self.b_din.hide()                              # 30 nov: nella scheda Dinamica
        self.pallina_nota = label("", "muted")
        tb.addWidget(self.pallina_nota, 1)
        lb.addLayout(tb)
        gc = QHBoxLayout()
        gc.setSpacing(14)
        self.pallina = Pallina()
        self.pallina_curva = PallinaCurva()
        self.slider_ruota = SliderRuota()
        for w_, nome in ((self.pallina, "Direzione"), (self.pallina_curva, "Curva")):
            col_ = QVBoxLayout()
            col_.setSpacing(2)
            t_ = label(nome, "muted")
            t_.setAlignment(Qt.AlignCenter)
            col_.addWidget(t_)
            w_.setEnabled(False)
            w_.setFixedSize(230, 230)
            col_.addWidget(w_)
            gc.addLayout(col_)
        cr = QVBoxLayout()
        cr.setSpacing(6)
        cr.addWidget(label("Rotazione sul posto", "muted"))
        self.slider_ruota.setEnabled(False)
        cr.addWidget(self.slider_ruota)
        aiuto = label("Direzione: trotta dove trascini (al centro o lasciata si ferma). Curva: su avanti, giù indietro; "
                      "più di lato, curva più stretta (fino a ~40 cm di raggio, passo che cala da solo fino a 45 mm); da avanti a indietro passa dal centro e "
                      "si ferma. Rotazione: più lontano dal centro, più veloce (3–10° per passo). Una cosa alla volta: "
                      "cambiando comando il robot si ferma in posa di marcia e riparte.", "muted")
        aiuto.setWordWrap(True)
        aiuto.setStyleSheet("font-size: 11px;")
        cr.addWidget(aiuto)
        cr.addStretch(1)
        gc.addLayout(cr, 1)
        lb.addLayout(gc)
        root.addWidget(cb)
        self.gv_t, self.gv_inviato, self.guida_vista = 0.0, None, False
        self.pad_t, self.pad_partito, self.pad_rifiutato, self.pad_gestisce = 0.0, None, None, False
        self.pad_fermato_io, self.pad_rilascia = False, False
        self.pad_tv_extra, self.pad_tv_per = 0.0, None
        self.pad_ev_invio = ""

        # ---- comandi
        c = card()
        lay = QVBoxLayout(c)
        lay.setContentsMargins(18, 12, 18, 12)
        lay.setSpacing(9)
        riga = QHBoxLayout()
        self.s_grande = QLabel("—")
        self.s_grande.setStyleSheet("font-size: 26px; font-weight: 700; letter-spacing: 1px;")
        riga.addWidget(self.s_grande)
        self.s_dettaglio = label("", "muted")
        self.s_dettaglio.setWordWrap(True)
        riga.addWidget(self.s_dettaglio, 1, Qt.AlignVCenter)
        lay.addLayout(riga)
        self.barra = QProgressBar()
        self.barra.setRange(0, 1000)
        self.barra.setTextVisible(False)
        self.barra.setFixedHeight(6)
        lay.addWidget(self.barra)
        self.s_strada = label("", "muted")
        lay.addWidget(self.s_strada)
        rv = QHBoxLayout()
        rv.setSpacing(6)
        rv.addWidget(label("Verso"))
        self.b_versi = {}
        self.gruppo_versi = QButtonGroup(self)
        self.gruppo_versi.setExclusive(True)
        for v in VERSI_TUTTI:
            b = QPushButton(VERSI_BOTTONE[v])
            b.setToolTip(VERSI_TESTO[v] + ": si sceglie da fermo e carica i parametri salvati per questo verso. "
                         + ("Gira sul posto: il passo x e' in gradi per passo (massimo 10°)." if v in ROTAZIONI else
                            "Di lato passo massimo 5 cm, in diagonale ~5 cm con volo 0,28 s"))
            b.setObjectName("vel")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self.gruppo_versi.addButton(b)   # uno solo acceso (gruppo suo: 24 nov, con autoExclusive i pulsanti
                                             # "Gira di" spegnevano il verso e il robot partiva in avanti)
            b.clicked.connect(lambda _=False, v=v: self.scegli_verso(v))
            rv.addWidget(b)
            self.b_versi[v] = b
        rv.addStretch(1)
        self.verso = "avanti"
        self.b_versi["avanti"].setChecked(True)
        lay.addLayout(rv)
        rg = QHBoxLayout()
        rg.setSpacing(6)
        self.l_gira = label("Gira di")
        rg.addWidget(self.l_gira)
        self.b_gira = {}
        self.gruppo_gira = QButtonGroup(self)
        self.gruppo_gira.setExclusive(True)
        for testo, gradi in GIRA_DI:
            b = QPushButton(testo + ("°" if gradi else ""))
            b.setObjectName("vel")
            b.setCheckable(True)
            self.gruppo_gira.addButton(b)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip("Rotazione: si ferma da solo quando l'IMU arriva all'angolo (continuo: finche' premi Ferma)")
            rg.addWidget(b)
            self.b_gira[gradi] = b
        self.b_gira[90.0].setChecked(True)
        rg.addStretch(1)
        lay.addLayout(rg)
        self.b_posto = QPushButton("Passo sul posto")
        self.b_avvia = QPushButton("Avvia trotto")
        self.b_ferma = QPushButton("Ferma (in piedi)")
        self.b_siediti = QPushButton("Siediti")
        nota = ("Ferma chiude il passo in corso, riallinea i piedi e resta in piedi; Siediti fa lo stesso e poi "
                "si siede. STOP (in alto) fa sedere subito. Un giunto indietro di oltre 5° chiude il passo e ferma il robot "
                "in piedi; oltre 8°, o per più di 0,3 s, piedi a terra e seduta. A 60 °C chiude il passo.")
        for b in (self.b_posto, self.b_avvia, self.b_ferma, self.b_siediti):
            b.setObjectName("grande")
            b.setStyleSheet("padding: 12px 10px; font-size: 15px;")
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(nota)
        self.b_posto.clicked.connect(lambda: self.premi_avvia(True))
        self.b_avvia.clicked.connect(lambda: self.premi_avvia(False))
        self.b_ferma.clicked.connect(lambda: self.source.send("trotto_ferma"))
        self.b_siediti.clicked.connect(lambda: self.source.send("siediti"))
        bottoni = QGridLayout()
        bottoni.setSpacing(8)
        for i, b in enumerate((self.b_posto, self.b_avvia, self.b_ferma, self.b_siediti)):
            bottoni.addWidget(b, i // 2, i % 2)
        lay.addLayout(bottoni)
        # numeri del trotto (durante; a trotto finito quelli dell'ultimo) in riquadri
        self.n_titolo = label("", "muted")
        gn = QGridLayout()
        gn.setSpacing(8)
        self.numeri = {}
        for i, (k, nome) in enumerate((("j3", "J3 coppia max"), ("j1", "J1 coppia max"), ("temp", "Temperatura max"),
                                       ("err", "Errore giunto max"), ("impara", "Coppia imparata max"),
                                       ("girato", "Girato (+ destra)"), ("ciclo", "Ciclo"))):
            f = QFrame()
            f.setObjectName("riquadro")
            f.setStyleSheet(f"QFrame#riquadro {{ background: #191c22; border: 1px solid {CARD_EDGE}; border-radius: 8px; }}")
            fl = QVBoxLayout(f)
            fl.setContentsMargins(12, 7, 12, 7)
            fl.setSpacing(1)
            n = label(nome, "muted")
            n.setStyleSheet("font-size: 11px;")
            fl.addWidget(n)
            v = label("—")
            v.setStyleSheet(STILE_NUMERO)
            fl.addWidget(v)
            gn.addWidget(f, 0, i)
            self.numeri[k] = v
        lay.addLayout(gn)
        lay.addStretch(1)
        su.addWidget(c, 1)
        root.addLayout(su)            # sotto la Guida: stato, pulsanti e numeri

        # ---- parametri: pannello che si apre
        cp = card()
        lp = QVBoxLayout(cp)
        lp.setContentsMargins(16, 8, 16, 10)
        lp.setSpacing(6)
        testa = QHBoxLayout()
        self.b_apri = QPushButton("▸ Parametri del passo")
        self.b_apri.setCursor(Qt.PointingHandCursor)
        self.b_apri.setStyleSheet("QPushButton { border: none; background: transparent; font-size: 13px; font-weight: 600;"
                                  " padding: 4px 0; text-align: left; } QPushButton:hover { color: #4a9eff; }")
        self.b_apri.clicked.connect(self.apri_parametri)
        testa.addWidget(self.b_apri)
        self.riassunto = label("", "muted")
        testa.addWidget(self.riassunto, 1)
        self.salvata_nota = label("", "muted")
        testa.addWidget(self.salvata_nota)
        self.b_partenza = QPushButton("Valori di partenza")
        self.b_partenza.setCursor(Qt.PointingHandCursor)
        self.b_partenza.setToolTip("Riporta i cursori e gli interruttori alla config salvata (o ai valori di base se non ce n'è una)")
        self.b_partenza.clicked.connect(self.premi_partenza)
        testa.addWidget(self.b_partenza)
        self.b_salva = QPushButton("Salva config")
        self.b_salva.setCursor(Qt.PointingHandCursor)
        self.b_salva.setToolTip("Salva cursori e interruttori di tutti i versi: la GUI parte sempre con questi valori")
        self.b_salva.clicked.connect(self.premi_salva)
        testa.addWidget(self.b_salva)
        lp.addLayout(testa)
        self.corpo_par = QWidget()
        corpo_l = QVBoxLayout(self.corpo_par)
        corpo_l.setContentsMargins(0, 0, 0, 0)
        corpo_l.setSpacing(6)
        griglia = QGridLayout()
        griglia.setHorizontalSpacing(12)
        griglia.setVerticalSpacing(2)
        self.cursori, self.valori = {}, {}
        for r, (k, nome, aiuto, lo, hi, scala, fmt) in enumerate(TROTTO_CURSORI):
            n = label(nome)
            n.setToolTip(aiuto)
            n.setFixedWidth(165)
            griglia.addWidget(n, r, 0)
            sl = Cursore()
            sl.setToolTip(aiuto)
            sl.setRange(int(round(lo * scala)), int(round(hi * scala)))
            sl.setValue(int(round(TROTTO_PARTENZA[k] * scala)))
            sl.setProperty("scala", scala)
            sl.valueChanged.connect(lambda _v, k=k: self.cambiato(k))
            griglia.addWidget(sl, r, 1)
            v = label("")
            v.setFixedWidth(70)
            v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            v.setStyleSheet("font-family: Menlo, monospace; font-size: 12px; font-weight: 600;")
            griglia.addWidget(v, r, 2)
            self.cursori[k], self.valori[k] = sl, v
        griglia.setColumnStretch(1, 1)
        corpo_l.addLayout(griglia)

        gi = QGridLayout()                     # interruttori: 3 per riga, aiuto nel suggerimento
        gi.setHorizontalSpacing(14)
        gi.setVerticalSpacing(4)

        def interruttore(i, nome, aiuto, acceso):
            box = QHBoxLayout()
            box.setSpacing(4)
            n = label(nome)
            n.setToolTip(aiuto)
            box.addWidget(n, 1)
            off_b, on_b = QPushButton("Off"), QPushButton("On")
            for b in (off_b, on_b):
                b.setObjectName("vel")
                b.setCheckable(True)
                b.setCursor(Qt.PointingHandCursor)
                b.setToolTip(aiuto)
                b.setStyleSheet("padding: 3px 9px;")
                box.addWidget(b)
            (on_b if acceso else off_b).setChecked(True)
            gi.addLayout(box, i // 3, i % 3)
            return off_b, on_b, n

        self.b_uoff, self.b_uon, _ = interruttore(0, "Direzione IMU", "Tiene la direzione della partenza in tutti i versi "
                                                  "(al posto della correzione a mano); si spegne da sola se l'IMU non risponde "
                                                  "o la correzione non basta", True)
        self.b_moff, self.b_mon, _ = interruttore(1, "Posa di marcia", "Prima di partire il corpo va a 420 mm, avanti 65 mm "
                                                  "(tutti i versi); Off: parte dalla posa attuale", True)
        self.b_poff, self.b_pon, _ = interruttore(2, "Coppia di peso", f"Nel volo, alle gambe a terra il quarto di peso in più "
                                                  f"({17} kg stimati)", True)
        self.b_ioff, self.b_ion, _ = interruttore(3, "Coppia imparata", "A ogni volo corregge l'errore delle gambe a terra "
                                                  "(max 12 Nm)", True)
        self.b_off, self.b_on, self.comp_nota = interruttore(4, "Compensazione J3", "Compensazione dell'attrito dei J3", False)
        self.comp_nota.setText("Compensazione J3")
        self.b_uoff.clicked.connect(lambda: (self.b_uon.setChecked(False), self.b_uoff.setChecked(True)))
        self.b_uon.clicked.connect(lambda: (self.b_uon.setChecked(True), self.b_uoff.setChecked(False)))
        self.b_moff.clicked.connect(lambda: (self.b_mon.setChecked(False), self.b_moff.setChecked(True)))
        self.b_mon.clicked.connect(lambda: (self.b_mon.setChecked(True), self.b_moff.setChecked(False)))
        self.b_poff.clicked.connect(lambda: self.scegli_peso(False))
        self.b_pon.clicked.connect(lambda: self.scegli_peso(True))
        self.b_ioff.clicked.connect(lambda: self.scegli_impara(False))
        self.b_ion.clicked.connect(lambda: self.scegli_impara(True))
        self.b_off.clicked.connect(lambda: self.scegli_comp(False))
        self.b_on.clicked.connect(lambda: self.scegli_comp(True))
        corpo_l.addLayout(gi)
        self.corpo_par.setVisible(False)
        self.b_partenza.setVisible(False)
        lp.addWidget(self.corpo_par)
        self.p_stato = label("", "muted")
        self.p_stato.setWordWrap(True)
        lp.addWidget(self.p_stato)
        root.addWidget(cp)
        self.piedi = PiediVista()                 # non piu' mostrata (24 nov), resta per compatibilita'
        root.addStretch()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.invia)
        self.timer.start(100)
        for k in self.cursori:
            self.cambiato(k, invia=False)
        if self.applica_config(self.leggi_config()):
            self.par_letti = True                      # la config salvata vale piu' dei valori che ha il Pi
        self._aggiorna_riassunto()
        try:
            with open(os.path.join(CARTELLA_COPIA, "parametri_aperti")) as f:
                if f.read().strip() == "1":
                    self.apri_parametri()
        except OSError:
            pass

    # ---- config salvata
    def leggi_config(self):
        try:
            with open(CONFIG_TROTTO) as f:
                cfg = json.load(f)
            return cfg if isinstance(cfg, dict) else None
        except (OSError, ValueError):
            return None

    def applica_config(self, cfg):
        """Legge la config salvata (un gruppo di parametri per verso) e mette nei cursori quelli del verso
        scelto. Una config vecchia, senza versi, vale per avanti."""
        if not cfg:
            return False
        versi = cfg.get("versi") if isinstance(cfg.get("versi"), dict) else {}
        self.par_versi = {v: dict(p) for v, p in versi.items() if v in VERSI_TUTTI and isinstance(p, dict)}
        if "avanti" not in self.par_versi:
            self.par_versi["avanti"] = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "versi"}
        self._metti(self.par_versi.get(self.verso) or self._di_base(self.verso))
        self.salvata_data = cfg.get("_data", "")
        self._nota_config()
        return True

    def _di_base(self, verso):
        """Parametri per un verso mai salvato: quelli di avanti con passo e pausa di VERSI_PARTENZA."""
        base = dict(self.par_versi.get("avanti") or self.parametri())
        base.update(VERSI_PARTENZA.get(verso, {}))
        base["imu"] = True
        return base

    def _nota_config(self):
        data = getattr(self, "salvata_data", "")
        self.salvata_nota.setText(f"salvata {data}  " if data else "")
        self._aggiorna_riassunto()

    def _metti(self, cfg):
        """Mette nei cursori e negli interruttori i valori di cfg (chiavi mancanti: restano come sono)."""
        for k, sl in self.cursori.items():
            try:
                v = float(cfg[k])
            except (KeyError, TypeError, ValueError):
                continue
            sl.blockSignals(True)
            sl.setValue(int(round(v * sl.property("scala"))))
            sl.blockSignals(False)
            self.cambiato(k, invia=False)
        for chiave, on_b, off_b in (("peso", self.b_pon, self.b_poff), ("impara", self.b_ion, self.b_ioff),
                                    ("marcia", self.b_mon, self.b_moff), ("comp", self.b_on, self.b_off),
                                    ("imu", self.b_uon, self.b_uoff)):
            if chiave in cfg:
                on = bool(cfg[chiave]) and (chiave != "comp" or self.comp_ok)
                on_b.setChecked(on)
                off_b.setChecked(not on)

    def premi_salva(self):
        # salva tutti i versi: quello in vista dai cursori, gli altri come lasciati l'ultima volta
        self.par_versi[self.verso] = self.parametri()
        avanti = self.par_versi.get("avanti") or self.parametri()
        cfg = dict(avanti, versi=self.par_versi, _data=time.strftime("%d/%m %H:%M"))
        try:
            os.makedirs(CARTELLA_COPIA, exist_ok=True)
            with open(CONFIG_TROTTO + ".tmp", "w") as f:
                json.dump(cfg, f, indent=2)
            os.replace(CONFIG_TROTTO + ".tmp", CONFIG_TROTTO)
            self.salvata_data = cfg["_data"]
            self._nota_config()
        except OSError as e:
            QMessageBox.warning(self, "Config non salvata", f"Non riesco a scrivere {CONFIG_TROTTO}:\n{e}")

    # ---- parametri
    def parametri(self):
        out = {k: sl.value() / sl.property("scala") for k, sl in self.cursori.items()}
        out["comp"] = self.b_on.isChecked()
        out["peso"] = self.b_pon.isChecked()
        out["impara"] = self.b_ion.isChecked()
        out["marcia"] = self.b_mon.isChecked()
        out["imu"] = self.b_uon.isChecked()
        return out

    def cambiato(self, k, invia=True):
        fmt = next(c[6] for c in TROTTO_CURSORI if c[0] == k)
        if k == "x" and getattr(self, "verso", None) in ROTAZIONI:
            fmt = lambda v: f"{v:.0f}° / passo"
        self.valori[k].setText(fmt(self.cursori[k].value() / self.cursori[k].property("scala")).replace(".", ","))
        if invia:
            self.cambiati_t = time.monotonic()
        if hasattr(self, "riassunto") and hasattr(self, "b_uon"):
            self._aggiorna_riassunto()

    def invia(self):
        # i cambi partono 0,4 s dopo l'ultimo movimento del cursore: il Pi li controlla (pose e
        # velocita') e li usa dal blocco di passi successivo
        if self.cambiati_t and time.monotonic() - self.cambiati_t > 0.4:
            self.cambiati_t = None
            self.source.send("trotto_param", **self.parametri())

    def scegli_verso(self, v):
        if v != self.verso:
            # i cursori del verso lasciato restano in memoria (si salvano con Salva config); arrivano
            # quelli del verso scelto
            self.par_versi[self.verso] = self.parametri()
            self.verso = v                      # prima di _metti: il passo si mostra in gradi per le rotazioni
            self._metti(self.par_versi.get(v) or self._di_base(v))
        self.verso = v
        for k, b in self.b_versi.items():
            b.setChecked(k == v)
        self._nota_config()

    # ---- Guida (pallina, curva, rotazione)
    def premi_dinamica(self):
        on = self.b_din.isChecked()
        self.b_din.setChecked(not on)                  # lo stato vero arriva dal Pi
        if on:
            r = QMessageBox.question(self, "Modalità dinamica",
                                     "Sblocca coppia piena (70 A), potenza 900 W, controlli del volo larghi, passo fino "
                                     "a 120 mm e IMU veloce. Temperature, STOP e controlli restano.\n"
                                     "Torna normale allo STOP. Accendo?", QMessageBox.Yes | QMessageBox.No,
                                     QMessageBox.No)
            if r != QMessageBox.Yes:
                return
        self.source.send("dinamica", on=on)

    def premi_guida(self):
        on = self.b_guida.isChecked()
        if on:
            r = QMessageBox.question(self, "Guida",
                                     "Il robot va nella posa di marcia (" + posa_marcia_testo() + ") e ci resta.\n\n"
                                     "Trascinando la pallina, la pallina curva o lo slider della rotazione parte SUBITO, "
                                     "senza altre domande, con i parametri salvati per quel verso. Lasciando si ferma "
                                     "(in posa di marcia). Cambiando comando in corsa si ferma e riparte.\n\n"
                                     "Spazio libero intorno?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            on = r == QMessageBox.Yes
        self.b_guida.setChecked(on)
        self.b_guida.setText("On" if on else "Off")
        self.pad_partito, self.pad_rifiutato = None, None
        self.guida_vista = False
        self.source.send("guida", on=on)

    def _guida_voluto(self):
        """(verso, valori in corsa) del comando che si sta trascinando, o (None, {})."""
        v = self.pallina.verso()
        if v:
            return v, {}
        c = self.pallina_curva.comando()
        if c:
            return c[0], {"curva": c[1]}
        r = self.slider_ruota.comando()
        if r:
            return r[0], {"x": r[1]}
        return None, {}

    def _parametri_guida(self, verso, vivo):
        if verso in ("curva_avanti", "curva_indietro"):
            p = self._parametri_per("avanti" if verso == "curva_avanti" else "indietro")
            p["x"] = min(float(p.get("x", 50.0)), CURVA_X_MAX)
            p.update(curva=vivo.get("curva", 0.0), vivo=True, imu=False)
        elif verso in ROTAZIONI:
            p = dict(self.parametri() if verso == self.verso else (self.par_versi.get(verso) or self._di_base(verso)))
            p["tv"] = round(float(p.get("tv", 0.25)) + self.pad_tv_extra, 2)
            p.update(x=vivo.get("x", 6.0), vivo=True, gira_di=0.0)
        else:
            p = self._parametri_per(verso)
        return p

    def _parametri_per(self, verso):
        """Parametri per un verso della pallina: quelli del verso con nome piu' vicino (8 direzioni)."""
        ex, ey = verso_vettore(verso)
        vicino = max((v for v in VERSI_TROTTO), key=lambda v: VERSI_TROTTO[v][0] * ex + VERSI_TROTTO[v][1] * ey)
        p = self.parametri() if vicino == self.verso else dict(self.par_versi.get(vicino) or self._di_base(vicino))
        if verso not in VERSI_TROTTO:
            # angolo libero: passo al massimo sull'ellisse tra avanti (o indietro) e di lato
            def x_di(v):
                return float((self.parametri() if v == self.verso else
                              (self.par_versi.get(v) or self._di_base(v))).get("x", 40.0))
            a = x_di("avanti" if ex >= 0 else "indietro")
            b = min(x_di("sinistra"), x_di("destra"))
            ell = 1.0 / math.sqrt((ex / max(a, 1.0)) ** 2 + (ey / max(b, 1.0)) ** 2)
            p["x"] = min(float(p.get("x", 40.0)), round(ell))
        p["tv"] = round(float(p.get("tv", 0.25)) + self.pad_tv_extra, 2)
        return p

    @staticmethod
    def _stesso_verso(a, b):
        if not a or not b:
            return False
        speciali = ROTAZIONI + ("curva_avanti", "curva_indietro")
        if a in speciali or b in speciali:
            return a == b
        (x1, y1), (x2, y2) = verso_vettore(a), verso_vettore(b)
        return math.degrees(math.acos(max(-1.0, min(1.0, x1 * x2 + y1 * y2)))) <= PALLINA_CAMBIO

    def _pallina_aggiorna(self, s, tr, ik, in_piedi, attivo):
        guida = bool(ik.get("guida"))
        if guida:
            self.guida_vista = True
        elif self.b_guida.isChecked() and not self.guida_vista and (s or {}).get("event", "").startswith("Guida rifiutat"):
            self.b_guida.setChecked(False)                 # il Pi non l'ha accesa: il motivo resta nella nota
            self.b_guida.setText("Off")
            self.pallina_nota.setText(s["event"])
            return
        elif self.b_guida.isChecked() and self.guida_vista and not ik.get("poi_trotto"):
            self.b_guida.setChecked(False)                 # spenta dal Pi (seduta, STOP, ...)
            self.b_guida.setText("Off")
            self.guida_vista = False
        acceso = self.b_guida.isChecked() and guida
        for w_ in (self.pallina, self.pallina_curva, self.slider_ruota):
            if w_.isEnabled() != acceso:
                w_.setEnabled(acceso)
                if not acceso:
                    if hasattr(w_, "p"):
                        w_.p = None
                    if hasattr(w_, "v"):
                        w_.v = None
        if not self.b_guida.isChecked():
            self.pallina_nota.setText("Accendi per guidare con pallina, curva e rotazione.")
            return
        if not guida:
            self.pallina_nota.setText("Accensione: il robot va nella posa di marcia…")
            return
        voluto, vivo = self._guida_voluto()
        ora = time.monotonic()
        ev = (s or {}).get("event", "")
        if voluto != self.pad_tv_per:
            self.pad_tv_extra, self.pad_tv_per = 0.0, voluto
        # 24 nov: un "Trotto rifiutato" rimasto da prima veniva preso per il rifiuto della nuova partenza; la GUI
        # smetteva di seguire il trotto e lasciando la pallina il robot continuava. Conta solo un evento nuovo.
        if self.pad_partito and self.pad_gestisce and ev.startswith("Trotto rifiutato") and ora - self.pad_t < 2.0 \
                and ev != self.pad_ev_invio:
            if "ancora muovendo" in ev:                      # riprova tra poco
                pass
            elif "troppo veloce" in ev and self.pad_tv_extra < 0.055:
                self.pad_tv_extra += 0.03                    # volo piu' lungo e riprova subito
                self.pad_t = ora - 1.0
            else:
                self.pad_rifiutato = self.pad_partito
            self.pad_partito, self.pad_gestisce = None, False
        if voluto != self.pad_rifiutato:
            self.pad_rifiutato = None
        if attivo:
            # pallina accesa = comanda lei: lasciata o direzione cambiata ferma QUALSIASI trotto in corso
            if not tr.get("stop") and ora - self.pad_t > 0.3 and \
                    (voluto is None or not self._stesso_verso(voluto, tr.get("verso"))):
                self.source.send("trotto_ferma")             # lasciata o direzione cambiata: si ferma
                self.pad_t, self.pad_fermato_io = ora, True
            elif vivo and tr.get("vivo") and not tr.get("stop") and self._stesso_verso(voluto, tr.get("verso")) \
                    and vivo != self.gv_inviato and ora - self.gv_t > 0.15:
                self.source.send("trotto_vivo", **vivo)      # passo della rotazione o curvatura, in corsa
                self.gv_t, self.gv_inviato = ora, dict(vivo)
            testo = f"Trotta {verso_testo(tr.get('verso', 'avanti'))}" + (
                f" · {tr['x']:.0f}°/passo" if tr.get("vivo") and tr.get("rotazione") and tr.get("x") else "") + (
                f" · raggio {tr['curva_r'] / 1000:.1f} m".replace(".", ",") if tr.get("curva_r") else
                " · dritto" if str(tr.get("verso", "")).startswith("curva") else "") + (
                " · si ferma" if tr.get("stop") else "")
        elif ik.get("poi_trotto"):
            if ora - self.pad_t > 0.3 and (voluto is None or not self._stesso_verso(voluto, self.pad_partito)):
                self.source.send("trotto_ferma")             # annulla la partenza (posa di marcia)
                self.pad_t, self.pad_fermato_io = ora, True
            testo = "Va nella posa di marcia…"
        else:
            if ora - self.pad_t < 1.5 and self.pad_gestisce:
                self.pallina_nota.setText(f"Parte {verso_testo(self.pad_partito or '')}…")
                return                        # il Pi non ha ancora risposto alla partenza: si aspetta
            if self.pad_gestisce and not self.pad_fermato_io and self.pad_partito:
                self.pad_rilascia = True      # si e' fermato da solo (sicurezza): riparte solo dopo aver lasciato
            self.pad_gestisce = False
            if voluto is None:
                self.pad_rilascia = False
            st, tg = ik.get("set") or {}, ik.get("target") or {}
            fermo = bool(st) and all(abs(st[k] - tg.get(k, st[k])) < 0.6 for k in st)
            if in_piedi and fermo and voluto and voluto != self.pad_rifiutato and not self.pad_rilascia \
                    and ora - self.pad_t > 1.0:
                p = self._parametri_guida(voluto, vivo)
                self.gv_inviato = dict(vivo)
                self.cambiati_t = None
                self.pad_ev_invio = ev
                self.source.send("trotto", sul_posto=False, verso=voluto, **p)
                self.pad_t, self.pad_partito, self.pad_gestisce, self.pad_fermato_io = ora, voluto, True, False
            if self.pad_rilascia:
                testo = "Fermato dal Pi: lascia la pallina per ripartire"
            elif self.pad_rifiutato:
                testo = f"Rifiutato {verso_testo(self.pad_rifiutato)}: sposta la pallina"
            elif not in_piedi:
                testo = "Serve il robot in piedi e fermo."
            else:
                testo = "Pronta: in posa di marcia, trascina un comando." if not voluto else f"Parte {verso_testo(voluto)}…"
        self.pallina_nota.setText(testo)

    def gira_di(self):
        return next((g for g, b in self.b_gira.items() if b.isChecked()), 0.0) if self.verso in ROTAZIONI else 0.0

    def apri_parametri(self):
        aperto = not self.corpo_par.isVisible()
        self.corpo_par.setVisible(aperto)
        self.b_partenza.setVisible(aperto)
        self.b_apri.setText(("▾ " if aperto else "▸ ") + "Parametri del passo")
        try:
            os.makedirs(CARTELLA_COPIA, exist_ok=True)
            with open(os.path.join(CARTELLA_COPIA, "parametri_aperti"), "w") as f:
                f.write("1" if aperto else "0")
        except OSError:
            pass

    def _aggiorna_riassunto(self):
        p = self.parametri()
        passo = f"{p['x']:.0f}° per passo" if self.verso in ROTAZIONI else f"passo {numero(p['x'] / 10, '.1f', ' cm')}"
        self.riassunto.setText(f"· {verso_testo(self.verso)}: {passo} · volo "
                               f"{numero(p['tv'], '.2f', ' s')} · pausa {numero(p['tp'], '.2f', ' s')} · altezza "
                               f"{numero(p['h'] / 10, '.1f', ' cm')} · IMU {'On' if p['imu'] else 'Off'}")

    def scegli_comp(self, on):
        on = on and self.comp_ok
        self.b_on.setChecked(on)
        self.b_off.setChecked(not on)
        self.cambiati_t = time.monotonic()

    def scegli_impara(self, on):
        self.b_ion.setChecked(on)
        self.b_ioff.setChecked(not on)
        self.cambiati_t = time.monotonic()

    def scegli_peso(self, on):
        self.b_pon.setChecked(on)
        self.b_poff.setChecked(not on)
        self.cambiati_t = time.monotonic()

    def premi_partenza(self):
        if self.applica_config(self.leggi_config()):
            self.cambiati_t = time.monotonic()
            return
        for k, sl in self.cursori.items():
            sl.setValue(int(round(TROTTO_PARTENZA[k] * sl.property("scala"))))

    def premi_avvia(self, sul_posto):
        # il verso e' quello del pulsante acceso (non si fida solo di self.verso)
        acceso = next((k for k, b in self.b_versi.items() if b.isChecked()), "avanti")
        if acceso != self.verso:
            self.scegli_verso(acceso)
        p = self.parametri()
        cm, s_ = (lambda v: numero(v / 10, ".1f", " cm")), (lambda v: numero(v, ".2f", " s"))
        if sul_posto:
            testo = (f"Le coppie diagonali si alzano di {cm(p['h'])} e si riappoggiano senza avanzare "
                     f"(volo {s_(p['tv'])}, pausa {s_(p['tp'])}, spinta delle gambe a terra {p['s']:.0f} mm), "
                     "finché non premi Ferma.")
        elif self.verso in ROTAZIONI:
            g = self.gira_di()
            testo = (f"Il robot {VERSI_TESTO[self.verso]} sul posto " + (f"di {g:.0f}° (si ferma da solo, misura dell'IMU)"
                                                                         if g else "finché non premi Ferma")
                     + f", {p['x']:.0f}° per passo, volo {s_(p['tv'])}, pausa {s_(p['tp'])}, altezza {cm(p['h'])}."
                     "\n\nSpazio libero intorno?")
        else:
            va = "avanza" if self.verso == "avanti" else f"va {VERSI_TESTO[self.verso]}"
            testo = (f"Il robot {va} a passi di {cm(p['x'])} (i piedi di {cm(2 * p['x'])}), volo {s_(p['tv'])}, "
                     f"altezza {cm(p['h'])}, pausa {s_(p['tp'])}, spinta {p['s']:.0f} mm, finché non premi Ferma."
                     f"\n\nSpazio libero {VERSI_SPAZIO[self.verso]}?")
        if p["comp"]:
            testo += "\n\nCompensazione dell'attrito dei joint 3 attiva."
        testo += ("\n\nCoppia di peso sulle gambe a terra attiva." if p["peso"] else "")
        testo += ("\n\nCoppia imparata attiva." if p["impara"] else "")
        testo += ("\n\nDirezione tenuta con l'IMU." if p["imu"] and not sul_posto else "")
        testo += (f"\n\nPrima il corpo va da solo nella posa di marcia ({posa_marcia_testo(self.verso)}); alla fine torna dov'era."
                  if p["marcia"] else "\n\nParte dalla posa attuale del corpo (posa di marcia automatica spenta).")
        r = QMessageBox.question(self, "Passo sul posto?" if sul_posto else f"Avviare il trotto ({self.verso})?",
                                 testo + "\n\nProcedere?", QMessageBox.Yes | QMessageBox.No,
                                 QMessageBox.No)
        if r == QMessageBox.Yes:
            self.cambiati_t = None
            self.source.send("trotto", sul_posto=sul_posto, verso=self.verso, gira_di=self.gira_di(), **p)

    # ---- stato
    def update_data(self, s):
        s = s or {}
        tr = s.get("trotto") or {}
        ik = s.get("ik") or {}
        at = (s.get("attrito") or {}).get("attivo")
        armato = s.get("phase") == "armato"
        if tr and not self.par_letti:                  # all'apertura: i valori che ha il Pi
            self.par_letti = True
            for k, sl in self.cursori.items():
                if k in (tr.get("par") or {}):
                    sl.blockSignals(True)
                    sl.setValue(int(round(tr["par"][k] * sl.property("scala"))))
                    sl.blockSignals(False)
                    self.cambiato(k, invia=False)
            if "peso" in (tr.get("par") or {}):
                self.b_pon.setChecked(bool(tr["par"]["peso"]))
                self.b_poff.setChecked(not tr["par"]["peso"])
            if "impara" in (tr.get("par") or {}):
                self.b_ion.setChecked(bool(tr["par"]["impara"]))
                self.b_ioff.setChecked(not tr["par"]["impara"])
        din, din_ok = bool(s.get("dinamica")), bool(s.get("dinamica_abilitata"))
        self.b_din.setChecked(din)
        self.b_din.setText("Dinamica ON" if din else ("Dinamica" if din_ok else "Dinamica 🔒"))
        self.b_din.setEnabled(din or (din_ok and s.get("phase") == "lettura"))
        self.b_din.setToolTip("Bloccata nel server (DINAMICA_ABILITATA = False)" if not din_ok else
                              "Si accende da disarmato; torna normale allo STOP")
        sx = self.cursori["x"]
        x_max = int(round((120.0 if din else 80.0) * sx.property("scala")))
        if sx.maximum() != x_max:
            sx.setMaximum(x_max)
        self.comp_ok = bool(tr.get("comp_ok"))
        if not self.comp_ok and self.b_on.isChecked():
            self.scegli_comp(False)
        self.b_on.setEnabled(self.comp_ok)
        rr = ((s.get("attrito") or {}).get("ris") or {})
        self.comp_nota.setToolTip("Compensazione dell'attrito dei J3: " + (f"taratura del {rr['data']}" if rr
                                  else "prima la taratura (scheda Taratura)"))
        attivo = bool(tr.get("attivo"))
        in_piedi = (armato and ik.get("modo", "corpo") == "corpo" and ik.get("modo") is not None
                    and ik.get("fase") == "attiva" and not ik.get("show") and not ik.get("assesta")
                    and not ik.get("riassesta") and not at and not ik.get("poi_trotto"))
        col, grande, dett, prog = MUTED, "—", "", 0.0
        nome = "PASSO SUL POSTO" if tr.get("sul_posto") else VERSI_TESTO[tr["verso"]].upper() if tr.get("verso") in ROTAZIONI \
            else "TROTTO" + (
            "" if tr.get("verso", "avanti") == "avanti" else " " + verso_testo(tr["verso"]).upper())
        if not s:
            grande, dett = "NON CONNESSO", "La GUI non raggiunge il Pi."
        elif s.get("phase") == "accuccia":
            col, grande, dett = RED, "SI ACCUCCIA", s.get("event", "")
        elif attivo and tr.get("emergenza"):
            col, grande, dett = RED, "EMERGENZA", f"{tr['emergenza']}: piedi a terra, poi seduta."
        elif attivo:
            col = YELLOW if tr.get("stop") else BLUE
            grande = ("PROVA METODO " + str(tr.get("metodo")) if tr.get("prova") else nome) \
                + (" · SI FERMA" if tr.get("stop") else "")
            fase, cor = tr.get("fase"), tr.get("corso") or {}
            if fase == "volo":
                cop = tr.get("volo") or []
                dett = (f"passo {tr.get('passi', 0)} · volo diagonale {'–'.join(map(str, cop))} "
                        f"({tr.get('p', 0) * cor.get('tv', 0):.2f} / {cor.get('tv', 0):.2f} s)")
            elif fase == "sposta":
                dett = f"passo {tr.get('passi', 0)} · corpo {verso_testo(tr.get('verso', 'avanti'))} con i 4 piedi a terra"
            else:
                dett = f"passo {tr.get('passi', 0)} · pausa con i 4 piedi a terra"
            if tr.get("chiusura"):
                dett += " · riallinea i piedi"
            if not tr.get("sul_posto") and not tr.get("rotazione"):
                dett += (f" · girato {tr.get('yaw', 0.0):+.1f}° (+ destra)"
                         + (f", correzione IMU {100 * tr.get('yaw_k', 0.0):+.0f}%" if tr.get("imu") else ""))
            prog = tr.get("p", 0.0)
        elif at:
            col, grande, dett = YELLOW, "TARATURA", "Taratura dell'attrito in corso (scheda Taratura)."
        elif ik.get("poi_trotto"):
            col, grande, dett = YELLOW, "POSA DI MARCIA", f"Il corpo va a {posa_marcia_testo(self.verso)}, poi parte. Ferma annulla."
        elif in_piedi and ik.get("guida"):
            col, grande, dett = GREEN, "GUIDA", "In posa di marcia: pallina, curva o rotazione (sopra)."
        elif in_piedi:
            col, grande, dett = GREEN, "PRONTO", "In piedi: Passo sul posto o Avvia trotto."
        elif armato and ik.get("modo") == "corpo":
            col, grande, dett = YELLOW, "ATTENDI", "Il corpo sta finendo un movimento (scheda Corpo)."
        elif armato:
            grande, dett = "NON IN PIEDI", "Prima Alzati dalla scheda Corpo."
        else:
            grande, dett = "NON ARMATO", "Premi ARM, poi Alzati dalla scheda Corpo."
        self.s_grande.setText(grande)
        self.s_grande.setStyleSheet(f"font-size: 30px; font-weight: 700; letter-spacing: 1px; color: {col};")
        self.s_dettaglio.setText(dett)
        self.barra.setValue(int(1000 * max(0.0, min(1.0, prog))))
        ris = tr.get("ris") or {}
        st = ik.get("set") or {}
        if attivo and tr.get("rotazione"):
            d = tr.get("durata_s") or 0.0
            gd = tr.get("gira_di") or 0.0
            self.s_strada.setText(f"Girato {numero(tr.get('girato'), '.0f', '°')}" + (f" di {gd:.0f}°" if gd else "")
                                  + f" · comandati {numero(tr.get('avanzato_mm'), '.0f', '°')} · {d:.0f} s")
        elif not attivo and ris.get("rotazione"):
            self.s_strada.setText(f"Ultimo: {ris['passi']} passi, girato {numero(ris.get('girato'), '.0f', '°')} "
                                  f"(comandati {ris['avanzato_mm']:.0f}°) in {ris['durata_s']:.0f} s")
        elif attivo:
            d = tr.get("durata_s") or 0.0
            av = (tr.get("avanzato_mm") or 0) / 1000
            self.s_strada.setText(f"{'Avanzato' if tr.get('verso', 'avanti') == 'avanti' else 'Spostato ' + verso_testo(tr['verso'])} "
                                  f"{numero(av, '.2f', ' m')} · velocità media "
                                  f"{numero(av / d if d > 0 else 0, '.2f', ' m/s')} · {d:.0f} s"
                                  + (f" · corpo a {st['h']:.0f} mm" if st.get("h") else ""))
        elif ris:
            vr = ris.get("verso", "avanti")
            self.s_strada.setText(f"Ultimo: {ris['passi']} passi, {'avanzato' if vr == 'avanti' else 'spostato ' + verso_testo(vr)} "
                                  f"{numero(ris['avanzato_mm'] / 1000, '.2f', ' m')} "
                                  f"in {ris['durata_s']:.0f} s"
                                  + (f" · girato {ris['yaw']:+.1f}°" if ris.get("yaw") is not None else "")
                                  + (" con l'IMU" if ris.get("imu") else "")
                                  + (f" (IMU spenta: {ris['imu_nota']})" if ris.get("imu_nota") else ""))
        else:
            self.s_strada.setText("")
        libero = in_piedi and not attivo
        self._pallina_aggiorna(s, tr, ik, in_piedi, attivo)
        g_on = self.b_guida.isChecked() or bool(ik.get("guida"))     # Guida accesa: pulsanti sotto spenti
        self.b_posto.setEnabled(libero and not g_on)
        self.b_avvia.setEnabled(libero and not g_on)
        for b in self.b_versi.values():
            b.setEnabled(not attivo and not g_on)
        for b in self.b_gira.values():
            b.setEnabled(not attivo and not g_on and self.verso in ROTAZIONI)
        self.l_gira.setEnabled(self.verso in ROTAZIONI)
        self.b_ferma.setEnabled((attivo and not tr.get("stop")) or bool(ik.get("poi_trotto")))
        self.b_siediti.setEnabled(armato and ik.get("modo") in ("alzati", "corpo") and not tr.get("emergenza"))
        ev = s.get("event", "") if s else ""
        if ev.startswith(("Trotto rifiutato", "Passo sul posto rifiutato", "Parametri del trotto rifiutati",
                          "Prova del metodo di comando rifiutat", "Trotto fermato")):
            self.p_stato.setText(f"<span style='color:{RED}'>{ev}</span>")      # il motivo del rifiuto, qui in vista
        else:
            self.p_stato.setText("I cambi valgono dal passo successivo, dopo il controllo del Pi (pose nei limiti, "
                                 "velocità dei giunti). Durante il trotto il corpo non segue i cursori della scheda Corpo."
                                 if attivo else "I valori vanno al Pi quando lasci il cursore.")
        rel = {int(g): v for g, v in (tr.get("rel") or {}).items()} if attivo else {g: 0.0 for g in (1, 2, 3, 4)}
        self.piedi.imposta(rel, tr.get("volo") or [] if attivo else [], tr.get("verso", "avanti") if attivo else "avanti")
        mx = tr.get("max") if attivo else None
        if not mx and ris:
            mx = {"j3": ris.get("j3_max"), "j1": ris.get("j1_max"), "temp": ris.get("temp_max"), "err": ris.get("err_max"),
                  "impara": ris.get("impara_max")}
        self.n_titolo.setText("Durante il trotto" if attivo else "Ultimo trotto" if ris else "Durante il trotto")
        mx = mx or {}
        self.numeri["j3"].setText(numero(mx.get("j3"), ".1f", " Nm"))
        self.numeri["j1"].setText(numero(mx.get("j1"), ".1f", " Nm"))
        t = mx.get("temp")
        self.numeri["temp"].setText(numero(t, ".0f", " °C"))
        self.numeri["temp"].setStyleSheet(STILE_NUMERO + f" color: {RED if t and t >= 55 else YELLOW if t and t >= 45 else TEXT};")
        self.numeri["err"].setText(numero(mx.get("err"), ".1f", "°"))
        self.numeri["impara"].setText(numero(mx.get("impara"), ".1f", " Nm"))
        y = s.get("sys") or {}
        hz, mxms = y.get("loop_hz"), y.get("loop_max_ms")
        lento = mxms is not None and mxms > 40
        self.numeri["ciclo"].setText(f"{numero(hz, '.0f', ' Hz')} · {numero(mxms, '.0f', ' ms')}" if s else "—")
        self.numeri["ciclo"].setStyleSheet(STILE_NUMERO + f" color: {RED if lento else GREEN if s else TEXT};")
        rot = tr.get("rotazione") if attivo else (ris.get("rotazione") if ris else False)
        yaw = tr.get("yaw") if attivo else (ris.get("yaw") if ris else None)
        imu = tr.get("imu") if attivo else (ris.get("imu") if ris else False)
        if rot:                                # girando: i gradi girati nel verso della rotazione
            g_ = tr.get("girato") if attivo else ris.get("girato")
            self.numeri["girato"].setText(numero(g_, ".0f", "° girati"))
            self.numeri["girato"].setStyleSheet(STILE_NUMERO + f" color: {TEXT};")
        else:
            self.numeri["girato"].setText(numero(yaw, "+.1f", "°") + (" IMU" if imu and yaw is not None else ""))
            self.numeri["girato"].setStyleSheet(STILE_NUMERO + f" color: {TEXT if yaw is None else GREEN if abs(yaw) <= 3 else YELLOW};")


class AttritoCard(QFrame):
    """Taratura dell'attrito dei joint 3: in piedi il corpo sale e scende di 20 mm, 3 volte senza
    e 3 con la compensazione; il Pi salva i valori per la camminata."""

    def __init__(self, source):
        super().__init__()
        self.setObjectName("card")
        self.source = source
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        testa = QHBoxLayout()
        testa.addWidget(label("Attrito joint 3", "title"))
        testa.addStretch()
        self.b_avvia, self.b_ferma = QPushButton("Avvia"), QPushButton("Ferma")
        for b in (self.b_avvia, self.b_ferma):
            b.setCursor(Qt.PointingHandCursor)
            testa.addWidget(b)
        self.b_avvia.clicked.connect(self.premi_avvia)
        self.b_ferma.clicked.connect(lambda: self.source.send("attrito_ferma"))
        lay.addLayout(testa)
        self.stato = label("")
        self.stato.setWordWrap(True)
        lay.addWidget(self.stato)
        self.barra = QProgressBar()
        self.barra.setRange(0, 1000)
        self.barra.setTextVisible(False)
        self.barra.setFixedHeight(6)
        lay.addWidget(self.barra)
        self.griglia = QGridLayout()
        self.griglia.setHorizontalSpacing(22)
        self.griglia.setVerticalSpacing(3)
        for c_, n in enumerate(("GIUNTO", "ATTRITO", "COMPENSAZIONE", "ERRORE SENZA", "ERRORE CON")):
            self.griglia.addWidget(label(n, "caption"), 0, c_)
        self.righe = {}
        for i, m in enumerate((13, 23, 33, 43), start=1):
            celle = [label(str(m))] + [label("—") for _ in range(4)]
            for c_, w in enumerate(celle):
                w.setStyleSheet("font-family: Menlo, monospace; font-size: 12px;")
                self.griglia.addWidget(w, i, c_)
            self.righe[m] = celle
        self.griglia.setColumnStretch(5, 1)
        lay.addLayout(self.griglia)
        info = label("Robot in piedi: il corpo sale e scende di 20 mm a 20 mm/s, 3 volte senza compensazione e 3 con "
                     "(~12 s). L'attrito di ogni joint 3 è metà della differenza di coppia tra salita e discesa; la "
                     "compensazione è il 65% (massimo 2,5 Nm), nel verso del movimento. Se con la compensazione "
                     "l'errore del ginocchio cala, funziona: i valori vanno al trotto (interruttore nella scheda "
                     "Cammina).", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)

    def premi_avvia(self):
        r = QMessageBox.question(self, "Taratura dell'attrito",
                                 "Robot in piedi: il corpo sale e scende di 20 mm, 6 volte (~12 s).\n\nProcedere?",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("attrito")

    def update_data(self, s):
        s = s or {}
        a = s.get("attrito") or {}
        at, ris = a.get("attivo"), a.get("ris")
        ik = s.get("ik") or {}
        armato = s.get("phase") == "armato"
        tr = (s.get("trotto") or {}).get("attivo")
        in_piedi = (armato and ik.get("modo") == "corpo" and ik.get("fase") == "attiva" and not ik.get("show")
                    and not ik.get("assesta") and not ik.get("riassesta") and not tr)
        if not s:
            t = f"<span style='color:{MUTED}'>Non connesso</span>"
        elif at:
            t = (f"<span style='color:{YELLOW}'>In corso:</span> {'senza' if at['fase'] == 'senza' else 'con'} "
                 f"compensazione, giro {at['giro']} di {at['giri']}, {'sale' if at['dir'] == 'su' else 'scende'}")
        elif ris:
            t = f"<span style='color:{GREEN}'>Ultima taratura: {ris['data']}</span>"
        elif in_piedi:
            t = f"<span style='color:{GREEN}'>Pronta.</span> Mai fatta: i valori servono alla compensazione."
        else:
            t = f"<span style='color:{MUTED}'>Serve il robot in piedi (Alzati dalla scheda Corpo).</span>"
        self.stato.setText(t)
        self.barra.setVisible(bool(at))
        self.barra.setValue(int(1000 * (at or {}).get("avanz", 0.0)))
        righe = (ris or {}).get("righe", {})
        for m, celle in self.righe.items():
            r = righe.get(str(m))
            val = (numero(r["attrito"], ".1f", " Nm"), numero(r["comp"], ".1f", " Nm"),
                   numero(r["errore_senza"], ".2f", "°"), numero(r.get("errore_con"), ".2f", "°")) if r else ("—",) * 4
            for w, v in zip(celle[1:], val):
                w.setText(v)
        self.b_avvia.setEnabled(bool(in_piedi and not at))
        self.b_ferma.setEnabled(bool(at))


class PassoPostoCard(QFrame):
    """Passo sul posto: le coppie diagonali si alzano e si riappoggiano senza avanzare, con i
    parametri della scheda Cammina."""

    def __init__(self, source, cammina):
        super().__init__()
        self.setObjectName("card")
        self.source = source
        self.cammina = cammina
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        testa = QHBoxLayout()
        testa.addWidget(label("Passo sul posto", "title"))
        testa.addStretch()
        self.b_avvia, self.b_ferma = QPushButton("Avvia"), QPushButton("Ferma")
        for b in (self.b_avvia, self.b_ferma):
            b.setCursor(Qt.PointingHandCursor)
            testa.addWidget(b)
        self.b_avvia.clicked.connect(lambda: self.cammina.premi_avvia(True))
        self.b_ferma.clicked.connect(lambda: self.source.send("trotto_ferma"))
        lay.addLayout(testa)
        self.stato = label("")
        self.stato.setWordWrap(True)
        lay.addWidget(self.stato)
        info = label("In piedi: alza e riappoggia le coppie diagonali senza avanzare, con i parametri della scheda "
                     "Cammina. Prova tempo di volo, altezza del passo, atterraggio e calore. Se nel volo il robot si "
                     "inclina sempre avanti o sempre indietro, sposta il corpo con il cursore \"avanti\" della "
                     "scheda Corpo.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)

    def update_data(self, s):
        s = s or {}
        tr = s.get("trotto") or {}
        p = self.cammina.parametri()
        if not s:
            t = f"<span style='color:{MUTED}'>Non connesso</span>"
        elif tr.get("attivo") and tr.get("sul_posto"):
            t = (f"<span style='color:{BLUE}'>In corso:</span> passo {tr.get('passi', 0)}, "
                 f"{tr.get('durata_s', 0):.0f} s" + (" · si ferma" if tr.get("stop") else ""))
        elif tr.get("attivo"):
            t = f"<span style='color:{YELLOW}'>Trotto o prova in corso.</span>"
        else:
            t = (f"Volo {numero(p['tv'], '.2f', ' s')}, altezza {numero(p['h'] / 10, '.1f', ' cm')}, pausa "
                 f"{numero(p['tp'], '.2f', ' s')}, spinta delle gambe a terra {p['s']:.0f} mm"
                 + (", compensazione J3" if p["comp"] else ""))
        self.stato.setText(t)
        self.b_avvia.setEnabled(self.cammina.b_posto.isEnabled())
        self.b_ferma.setEnabled(bool(tr.get("attivo") and tr.get("sul_posto") and not tr.get("stop")))


class MetodiCard(QFrame):
    """Prova del metodo di comando (20 novembre): passo sul posto, 10 voli per metodo A/B/C/D, il Pi misura
    scatti del ginocchio, errore e coppie. Serve a scegliere come mandare i comandi nel trotto (ronzio)."""

    COLONNE = (("METODO", None), ("SCATTI", "scatti"), ("ERRORE MEDIO", "err"), ("ERRORE MAX", "err_max"),
               ("J3 IN VOLO", "j3_volo"), ("J3 A TERRA", "j3_terra"))

    def __init__(self, source, cammina):
        super().__init__()
        self.setObjectName("card")
        self.source, self.cammina = source, cammina
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        testa = QHBoxLayout()
        testa.addWidget(label("Metodo di comando", "title"))
        testa.addStretch()
        self.b_avvia, self.b_ferma = QPushButton("Avvia"), QPushButton("Ferma")
        for b in (self.b_avvia, self.b_ferma):
            b.setCursor(Qt.PointingHandCursor)
            testa.addWidget(b)
        self.b_avvia.clicked.connect(self.premi_avvia)
        self.b_ferma.clicked.connect(lambda: self.source.send("trotto_ferma"))
        lay.addLayout(testa)
        self.grande = QLabel("")
        self.grande.setStyleSheet("font-size: 22px; font-weight: 700;")
        lay.addWidget(self.grande)
        self.stato = label("")
        self.stato.setWordWrap(True)
        lay.addWidget(self.stato)
        g = QGridLayout()
        g.setHorizontalSpacing(22)
        g.setVerticalSpacing(3)
        for c_, (n, _) in enumerate(self.COLONNE):
            g.addWidget(label(n, "caption"), 0, c_)
        self.righe = {}
        for i, m in enumerate("ABCD", start=1):
            celle = [label("—") for _ in self.COLONNE]
            for c_, w in enumerate(celle):
                w.setStyleSheet("font-family: Menlo, monospace; font-size: 12px;")
                g.addWidget(w, i, c_)
            self.righe[m] = celle
        g.setColumnStretch(len(self.COLONNE), 1)
        lay.addLayout(g)
        info = label("Robot in piedi: passo sul posto con i parametri della scheda Cammina, 10 voli per metodo (~25 s con volo e pausa da 0,3 s). "
                     "Trotto e passo sul posto usano C. A = come prima (posa a 100 Hz, comando a scalini, 30 giri/s²); B = senza scalini (il bersaglio "
                     "avanza alla velocità prevista a ogni ciclo); C = senza scalini e senza limiti nel moteus; "
                     "D = senza scalini, 15 giri/s². Scatti = quanto la velocità vera di J2 e J3 in volo salta "
                     "rispetto a quella comandata (meno = meno ronzio). Ascolta quale metodo ronza: in alto c'è "
                     "quello in corso. Stesse sicurezze del trotto; Ferma chiude il passo.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)

    def premi_avvia(self):
        p = self.cammina.parametri()
        r = QMessageBox.question(self, "Prova del metodo di comando",
                                 f"Passo sul posto con volo {numero(p['tv'], '.2f', ' s')}, altezza "
                                 f"{numero(p['h'] / 10, '.1f', ' cm')}, spinta {p['s']:.0f} mm: 10 voli per ognuno "
                                 "dei metodi A, B, C, D (~25 s), poi si ferma in piedi.\n\nProcedere?",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("prova_metodi", **p)

    def update_data(self, s):
        s = s or {}
        tr = s.get("trotto") or {}
        pr = tr.get("prova") if tr.get("attivo") else None
        ris = tr.get("metodi_ris")
        if pr:
            self.grande.setText(f"<span style='color:{BLUE}'>Metodo {pr['metodo']}</span>"
                                f"<span style='color:{MUTED}; font-size:14px; font-weight:400'>  {pr['nome']} · "
                                f"{pr['i']} di {pr['n']} · volo {min(pr['voli'], pr['voli_metodo'])}/{pr['voli_metodo']}</span>")
            self.stato.setText("Si ferma da solo alla fine." + (" Si sta fermando." if tr.get("stop") else ""))
        else:
            self.grande.setText("")
            if not s:
                self.stato.setText(f"<span style='color:{MUTED}'>Non connesso</span>")
            elif ris:
                self.stato.setText(f"<span style='color:{GREEN}'>Ultima prova: {ris['data']}</span>"
                                   + (f" <span style='color:{YELLOW}'>(interrotta: {ris['interrotta']})</span>"
                                      if ris.get("interrotta") else ""))
            else:
                self.stato.setText("Mai fatta." if self.cammina.b_posto.isEnabled()
                                   else f"<span style='color:{MUTED}'>Serve il robot in piedi (Alzati dalla scheda Corpo).</span>")
        righe = (ris or {}).get("righe", {})
        migliore = min(righe, key=lambda m: righe[m]["scatti"]) if righe else None
        for m, celle in self.righe.items():
            r = righe.get(m)
            celle[0].setText(m + ("  ✓" if m == migliore else ""))
            celle[0].setStyleSheet("font-family: Menlo, monospace; font-size: 12px;"
                                   + (f" color: {GREEN}; font-weight: 700;" if m == migliore else ""))
            for w, (_, k) in zip(celle[1:], self.COLONNE[1:]):
                if not r:
                    w.setText("—")
                elif k == "scatti":
                    w.setText(f"{r[k]} °/s")
                elif k.startswith("err"):
                    w.setText(numero(r[k], ".2f" if k == "err" else ".1f", "°"))
                else:
                    w.setText(numero(r[k], ".1f", " Nm"))
        self.b_avvia.setEnabled(self.cammina.b_posto.isEnabled())
        self.b_ferma.setEnabled(bool(pr) and not tr.get("stop"))


# ------------------------------------------- 25 nov: prove per la parte dinamica -----
CARTELLA_TARATURE = os.path.join(CARTELLA_ASTRA, "tarature")


def salva_taratura(nome, dati):
    """Copia sul Mac dei risultati (il Pi li salva anche suoi)."""
    try:
        os.makedirs(CARTELLA_TARATURE, exist_ok=True)
        with open(os.path.join(CARTELLA_TARATURE, nome), "w") as f:
            json.dump(dati, f, indent=1)
    except Exception as e:
        print(f"Taratura non salvata sul Mac: {e}")


def tabella_html(intestazione, righe):
    st = "font-family: Menlo, monospace; font-size: 11px;"
    h = "".join(f"<th align='right' style='color:{MUTED}; padding:0 7px; font-weight:500'>{x}</th>"
                for x in intestazione)
    r = "".join("<tr>" + "".join(f"<td align='right' style='padding:0 7px'>{x}</td>" for x in riga) + "</tr>"
                for riga in righe)
    return f"<table style='{st}' cellspacing='0'><tr>{h}</tr>{r}</table>"


def bottone(testo, cb, checkable=False):
    b = QPushButton(testo)
    b.setCursor(Qt.PointingHandCursor)
    if checkable:
        b.setObjectName("vel")
        b.setCheckable(True)
    b.clicked.connect(cb)
    return b


class SceltaGamba(QWidget):
    def __init__(self, gamba=2):
        super().__init__()
        self.gamba = gamba
        l = QHBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(4)
        l.addWidget(label("Gamba", "muted"))
        self.b = {}
        for g in (1, 2, 3, 4):
            b = bottone(str(g), lambda _=False, g=g: self.scegli(g), True)
            b.setChecked(g == gamba)
            self.b[g] = b
            l.addWidget(b)

    def scegli(self, g):
        self.gamba = g
        for k, b in self.b.items():
            b.setChecked(k == g)


class ConfigProvaCard(QFrame):
    """Valori di prova scritti dal Pi nei moteus (solo in sola lettura). Tornano da soli come sempre allo STOP."""

    def __init__(self, source):
        super().__init__()
        self.setObjectName("card")
        self.source = source
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        t = QHBoxLayout()
        t.addWidget(label("Config di prova dei moteus", "title"))
        t.addStretch()
        self.gamba = SceltaGamba(2)
        t.addWidget(self.gamba)
        lay.addLayout(t)
        r = QHBoxLayout()
        r.setSpacing(6)
        self.b_kd = bottone("kd di prova: gamba", lambda: self.invia("kd_gamba"))
        self.b_kdt = bottone("kd di prova: tutti", lambda: self.invia("kd_tutti"))
        self.b_pot = bottone("Potenza J3: 900 W", lambda: self.invia("potenza_j3"))
        self.b_rip = bottone("Rimetti come sempre", lambda: self.invia("ripristina"))
        for b in (self.b_kd, self.b_kdt, self.b_pot, self.b_rip):
            r.addWidget(b)
        r.addStretch()
        lay.addLayout(r)
        self.stato = label("")
        self.stato.setWordWrap(True)
        lay.addWidget(self.stato)
        info = label("Config atterraggio AUTOMATICA (dal 25 nov sera): in sola lettura il Pi scrive da solo kd 240 su "
                     "tutti e 900 W sui J3 (all'avvio, dopo le prove, quando un moteus torna dopo essere sparito); i "
                     "pulsanti restano per casi particolari. "
                     "Solo da disarmato: il Pi scrive nei moteus (conf set, senza salvare). kd di prova = 240: è solo "
                     "il tetto, i movimenti di sempre restano identici; serve ai profili morbidi (kd vero ≤ kp × kd di "
                     "config / 2000). Dopo averli usati da armato, allo STOP tornano da soli 45 e 500 W; spegnendo "
                     "i moteus tornano comunque.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)

    def invia(self, azione):
        self.source.send("conf_prova", azione=azione, gamba=self.gamba.gamba)

    def update_data(self, s):
        s = s or {}
        lettura = s.get("phase") == "lettura"
        scrive = bool(s.get("conf_scrive"))
        cp = s.get("conf_prova") or {}
        for b in (self.b_kd, self.b_kdt, self.b_pot):
            b.setEnabled(lettura and not scrive)
        self.b_rip.setEnabled(lettura and not scrive and bool(cp))
        if not s:
            self.stato.setText(f"<span style='color:{MUTED}'>Non connesso</span>")
            return
        if cp:
            per = collections.defaultdict(list)
            for m, d in cp.items():
                for nome, v in d.items():
                    per[f"{nome.split('.')[-1]} {v:g}"].append(m)
            testo = "; ".join(f"<b>{k}</b> su {', '.join(sorted(ids))}" for k, ids in per.items())
            col = YELLOW
        else:
            testo, col = "come sempre (kd 45, 500 W)", GREEN
        if s.get("conf_auto"):
            col = GREEN if not scrive and not s.get("conf_rileggi") else YELLOW
            testo = "<b>config atterraggio automatica</b> · " + testo
        if s.get("conf_rileggi"):
            testo += " · da riscrivere: " + ", ".join(map(str, s["conf_rileggi"]))
        extra = " — scrivo..." if scrive else ""
        self.stato.setText(f"<span style='color:{col}'>●</span> {testo}{extra}"
                           + (f"<br><span style='color:{MUTED}'>{s.get('conf_esito', '')}</span>"
                              if s.get("conf_esito") else ""))


class GinocchioCard(QFrame):
    """Prove sul J3 di una gamba, robot seduto dopo ARM: profili kd (ronza?), movimenti, coppia-velocità."""

    def __init__(self, source):
        super().__init__()
        self.setObjectName("card")
        self.source = source
        self.salvati = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        t = QHBoxLayout()
        t.addWidget(label("Ginocchio: kd e coppia-velocità", "title"))
        t.addStretch()
        self.gamba = SceltaGamba(2)
        t.addWidget(self.gamba)
        lay.addLayout(t)
        r = QHBoxLayout()
        r.setSpacing(6)
        self.b_kd = bottone("Prova kd (A–D)", self.premi_kd)
        self.b_mov = bottone("Movimenti", self.premi_mov)
        r.addWidget(self.b_kd)
        r.addWidget(self.b_mov)
        r.addSpacing(14)
        r.addWidget(label("Verso", "muted"))
        self.b_piu = bottone("+", lambda: self.verso(1), True)
        self.b_meno = bottone("−", lambda: self.verso(-1), True)
        self.b_piu.setChecked(True)
        r.addWidget(self.b_piu)
        r.addWidget(self.b_meno)
        r.addWidget(label("Arco", "muted"))
        self.arco = Cursore()
        self.arco.setRange(30, 180)
        self.arco.setSingleStep(10)
        self.arco.setValue(90)
        self.arco.setFixedWidth(110)
        self.arco_v = label("90°")
        self.arco.valueChanged.connect(lambda v: self.arco_v.setText(f"{v}°"))
        r.addWidget(self.arco)
        r.addWidget(self.arco_v)
        self.b_cv = bottone("Coppia-velocità", self.premi_cv)
        self.b_ok = bottone("Continua", lambda: self.source.send("prova_j3_continua"))
        self.b_stop = bottone("Ferma", lambda: self.source.send("prova_j3_ferma"))
        for b in (self.b_cv, self.b_ok, self.b_stop):
            r.addWidget(b)
        r.addStretch()
        lay.addLayout(r)
        self.stato = label("")
        self.stato.setWordWrap(True)
        lay.addWidget(self.stato)
        self.ris = label("")
        self.ris.setWordWrap(True)
        lay.addWidget(self.ris)
        info = label("Robot seduto dopo ARM e homing; gli altri giunti restano nella posa. Prova kd: il ginocchio tiene "
                     "la posizione 3 s con ogni profilo di atterraggio (A 2000/45, B 2000/80, C 1000/80, D 500/60) e "
                     "misura se ronza; per B–D serve prima il kd di prova sulla gamba. Movimenti: scalini di 10° nel "
                     "verso scelto con i profili che non ronzano. Coppia-velocità: prima un giro lento sull'arco "
                     "(guarda che sia libero), poi con Continua corse sempre più veloci (3–24 rad/s) a coppia piena; "
                     "si ferma da sola quando non arriva più alla velocità (limite trovato). Potenza J3 900 W dalla "
                     "config di prova.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)

    def verso(self, v):
        self.b_piu.setChecked(v > 0)
        self.b_meno.setChecked(v < 0)

    def _v(self):
        return 1 if self.b_piu.isChecked() else -1

    def premi_kd(self):
        self.source.send("prova_j3", tipo="kd", gamba=self.gamba.gamba)

    def premi_mov(self):
        self.source.send("prova_j3", tipo="kd_mov", gamba=self.gamba.gamba, verso=self._v())

    def premi_cv(self):
        r = QMessageBox.question(self, "Coppia-velocità",
                                 f"J3 della gamba {self.gamba.gamba}: la tibia girerà di {self.arco.value()}° nel verso "
                                 f"{'+' if self._v() > 0 else '−'}, prima piano e poi fino a ~24 rad/s a coppia piena.\n"
                                 "Niente e nessuno nell'arco. Pronto?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("prova_j3", tipo="cv", gamba=self.gamba.gamba, verso=self._v(), arco=self.arco.value())

    def update_data(self, s):
        s = s or {}
        pj, ris, fase = s.get("prova_j3"), s.get("prova_j3_ris"), s.get("prova_j3_fase")
        armato = s.get("phase") == "armato"
        libero = armato and not pj and not s.get("home_running") and not (s.get("ik") or {}).get("modo")
        for b in (self.b_kd, self.b_mov, self.b_cv):
            b.setEnabled(libero)
        self.b_ok.setEnabled(bool(pj) and fase == "attesa_ok")
        self.b_stop.setEnabled(bool(pj))
        kd = (s.get("kd_cfg") or {}).get(str(10 * self.gamba.gamba + 3))
        pot = ((s.get("conf_prova") or {}).get(str(10 * self.gamba.gamba + 3)) or {}).get("servo.max_power_W")
        cfg = f"kd di config {kd:g}" if kd else "kd di config ?"
        cfg += f", potenza {pot:g} W" if pot else ", potenza 500 W"
        if not s:
            t = f"<span style='color:{MUTED}'>Non connesso</span>"
        elif pj and pj.get("tipo") in ("kd", "kd_mov", "cv"):
            nomi = {"kd": "tenuta con i profili", "kd_mov": "movimenti", "cv": "coppia-velocità"}
            t = (f"<span style='color:{YELLOW}'>In corso:</span> {nomi[pj['tipo']]} sul {pj['ids'][0]}"
                 + (f" ({fase})" if fase else "") + f". {cfg}")
            if fase == "attesa_ok":
                t += f"<br><b style='color:{YELLOW}'>L'arco era libero? Premi Continua.</b>"
        elif armato:
            t = f"<span style='color:{GREEN}'>Pronta.</span> J3 {10 * self.gamba.gamba + 3}: {cfg}"
        else:
            t = f"<span style='color:{MUTED}'>Serve ARMATO (dopo l'homing). {cfg}</span>"
        self.stato.setText(t)
        if ris and ris.get("tipo") in ("kd", "cv"):
            if ris != self.salvati:
                self.salvati = ris
                salva_taratura(f"ginocchio_{ris['tipo']}_{ris.get('m')}.json", ris)
            if ris["tipo"] == "cv":
                righe = [(f"{r['v_cmd']:g}", f"{r['v_max']:.1f}", f"{r['coppia_max']:.1f}",
                          f"{r.get('coppia_a_vmax') or 0:.1f}", f"{r['potenza_max']:.0f}", f"{r['corrente_max']:.1f}",
                          f"{r['tensione_min'] or 0:.1f}") for r in ris.get("righe", [])]
                self.ris.setText(f"Coppia-velocità {ris['m']} (potenza {ris.get('potenza') or '?'} W):<br>" + tabella_html(
                    ("rad/s chiesti", "raggiunti", "Nm max", "Nm a v max", "W", "A", "V min"), righe))
            else:
                righe = [(r["profilo"], f"{r['kp']:.0f}", f"{r['kd']:g}", f"{r['vel_rms']:.1f}",
                          f"{r['coppia_rms']:.2f}", "ok" if r["ok"] else "RONZA") for r in ris.get("righe", [])]
                testo = tabella_html(("profilo", "kp", "kd vero", "°/s rms", "Nm rms", ""), righe)
                if ris.get("mov"):
                    mv = [(r["profilo"], f"{r['sovra']:.0f}%", f"{r['assesta']:.2f} s", str(r["osc"]))
                          for r in ris["mov"]]
                    testo += "<br>" + tabella_html(("scalino", "oltre", "assestamento", "oscillazioni"), mv)
                self.ris.setText(f"Ginocchio {ris['m']}:<br>" + testo)
        elif ris:
            self.ris.setText("")


class CadutaCard(QFrame):
    """Serie di cadute guidata (25 nov): Start e Ferma; a ogni passo dice profilo e altezza. Profilo G:
    atterraggio attivo (il corpo scende frenando)."""

    def __init__(self, source):
        super().__init__()
        self.setObjectName("card")
        self.source = source
        self.n_salvati = -1
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        t = QHBoxLayout()
        t.addWidget(label("Serie di cadute", "title"))
        t.addStretch()
        self.b_rip = bottone("Ripeti l'ultima", lambda: self.source.send("caduta_passo", azione="ripeti"))
        self.b_salta = bottone("Salta questa", lambda: self.source.send("caduta_passo", azione="salta"))
        self.b_via = bottone("Start", self.avvia)
        self.b_fine = bottone("Ferma", lambda: self.source.send("caduta_fine"))
        for b in (self.b_rip, self.b_salta, self.b_via, self.b_fine):
            t.addWidget(b)
        lay.addLayout(t)
        self.passo = QLabel("")
        self.passo.setWordWrap(True)
        self.passo.setStyleSheet("font-size: 17px; font-weight: 600; padding: 4px 0;")
        lay.addWidget(self.passo)
        self.stato = label("")
        self.stato.setWordWrap(True)
        lay.addWidget(self.stato)
        self.scaletta = label("")
        self.scaletta.setWordWrap(True)
        lay.addWidget(self.scaletta)
        self.ris = label("")
        self.ris.setWordWrap(True)
        lay.addWidget(self.ris)
        info = label("ARM, Alzati, Start (la config atterraggio, kd 240 e J3 900 W, si scrive da sola): il robot va a 440 mm "
                     "(avanti 65). Per ogni caduta: sollevalo con le gambe nel vuoto (quando le sente scariche passa al "
                     "profilo), porta i piedi all'altezza scritta e lascialo. Dopo l'impatto torna da solo ai guadagni "
                     "normali e si passa alla caduta successiva. Profili: H attivo morbido (kd 30), I come H con kd 15 "
                     "(guadagni di D; al contatto il corpo scende alla velocità d'impatto e frena a ~1,5 g su 30–140 mm, fino a 300 mm, "
                     "con la coppia del peso in più; resta giù finché i guadagni tornano normali, poi risale piano). "
                     "Altezze crescenti: 10, 15, 20 cm. Porta davvero i piedi all'altezza scritta (metro o segno sul muro). "
                     "Se una caduta va al limite (fondo corsa, J3 o J1 oltre 45 Nm o oltre 10 g) le altezze più alte di quel "
                     "profilo si saltano da sole. Serve ogni giunto sotto 50 °C (sopra il moteus toglie corrente): se scalda, avvisa e non passa ai guadagni morbidi. Si salta se J3 o J1 superano 45 Nm. Se la caduta vera è sotto il 75% di quella scritta, avvisa in rosso e la rifà. Ripeti: rifà l'ultima (es. caduta storta). Ferma: fine della serie, "
                     "resta in piedi.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)

    def avvia(self):
        r = QMessageBox.question(self, "Serie di cadute",
                                 "4 cadute guidate con H, corpo a 440 mm: 20, 25, 30 e 35 cm (si saltano da sole se al limite). "
                                 "Solo a freddo (sotto 50 °C).\n\n"
                                 "Spazio libero e mani pronte "
                                 "a sollevarlo. Partire?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("caduta")

    def update_data(self, s):
        s = s or {}
        cd, ris = s.get("caduta"), s.get("caduta_ris") or []
        ik = s.get("ik") or {}
        tr = s.get("trotto") or {}
        in_piedi = (s.get("phase") == "armato" and ik.get("modo") == "corpo" and ik.get("fase") == "attiva"
                    and not tr.get("attivo"))
        self.b_via.setEnabled(in_piedi and not cd)
        self.b_fine.setEnabled(bool(cd) and not cd.get("demo"))
        a_terra = bool(cd) and cd.get("fase") in ("attesa", "posa") and not cd.get("demo")
        self.b_rip.setEnabled(a_terra and cd.get("i", 0) > 0)
        self.b_salta.setEnabled(a_terra)
        fasi = {"posa": ("Va nella posa di marcia…", MUTED), "attesa": ("Sollevalo con le gambe nel vuoto", GREEN),
                "sospeso": ("Sospeso: lascialo!", YELLOW), "cade": ("Cade…", RED),
                "impatto": ("Impatto: registro", RED), "ritorno": ("Torna ai guadagni normali…", MUTED)}
        if not s:
            self.passo.setText("")
            self.stato.setText("")
            self.scaletta.setText("")
        elif cd and cd.get("demo"):
            self.passo.setText(f"Atterraggio dimostrativo {cd['profilo']} in corso (scheda Corpo): {cd['n']} fatti")
            self.stato.setText(f"<span style='color:{MUTED}'>{fasi.get(cd['fase'], (cd['fase'], MUTED))[0]}</span>")
            self.scaletta.setText("")
        elif cd:
            testo, col = fasi.get(cd["fase"], (cd["fase"], MUTED))
            self.passo.setText(f"Caduta {cd['i'] + 1} di {cd['tot']}: profilo <b>{cd['profilo']}</b> "
                               f"<span style='font-weight:400'>({cd['nome']})</span> · piedi a <b>~{cd['altezza_cm']} cm</b>"
                               f" da terra")
            self.stato.setText(f"<span style='color:{col}; font-size:14px; font-weight:600'>{testo}</span>"
                               + (f"<br><span style='color:{RED}; font-size:14px; font-weight:700'>⚠ {cd['avviso']}</span>"
                                  if cd.get("avviso") else ""))
            parti = []
            for k, (p, h) in enumerate(cd.get("seq", [])):
                st_ = (f"<span style='color:{GREEN}'>✓</span>" if k < cd["i"] else
                       f"<b style='color:{BLUE}'>▶</b>" if k == cd["i"] else f"<span style='color:{MUTED}'>·</span>")
                parti.append(f"{st_} {p}{h}")
            if cd.get("saltati"):
                parti.append(f"<span style='color:{YELLOW}'>saltate: " + ", ".join(f"{p}{h}" for p, h in cd["saltati"])
                             + "</span>")
            self.scaletta.setText("Scaletta (profilo + cm): " + "&nbsp;&nbsp;".join(parti))
        else:
            self.passo.setText("")
            self.stato.setText(f"<span style='color:{MUTED}'>"
                               + ("Robot in piedi: Start" if in_piedi else "Serve il robot in piedi (fermo)") + "</span>")
            self.scaletta.setText("")
        if ris:
            ultimo_n = ris[-1].get("n", len(ris))         # 25 nov: il Pi manda solo le ultime 20, si conta l'ultima
            if ultimo_n != self.n_salvati:
                self.n_salvati = ultimo_n
                vecchie = []
                try:
                    with open(os.path.join(CARTELLA_TARATURE, "cadute.json")) as f:
                        vecchie = json.load(f) or []
                except (OSError, ValueError):
                    pass
                tutte = {(r.get("ora"), r.get("n")): r for r in vecchie + ris}
                salva_taratura("cadute.json", list(tutte.values()))
            n0 = (cd or {}).get("n0", 0)
            mostra = ris[-12:]
            righe = []
            for r in mostra:
                if "h_min" not in r:
                    righe.append((r.get("n"), r.get("profilo"), "", "", "", "", "", "", "", "", "", r.get("esito", "")))
                    continue
                col = GREEN if r["esito"] == "ok" else RED if r["esito"] == "fondo corsa" else YELLOW
                righe.append((r["n"], r["profilo"], f"{r.get('voluta_cm') or '–'}", f"{r['altezza_mm'] or '?'}",
                              f"{r.get('v_impatto') or '–'}", f"{r['schiacciamento_mm']:.0f}", f"{r['rimbalzo_mm']:.0f}",
                              f"{r['g_max']:.1f}", f"{r['j3_max']:.0f}", f"{r['j2_max']:.0f}",
                              f"{r['j1_max']:.0f}" if r.get("j1_max") is not None else "–",
                              f"<span style='color:{col}'>{r['esito']}</span>"))
            self.ris.setText(tabella_html(("n", "prof.", "voluta cm", "vera mm", "v mm/s", "schiaccia mm", "rimbalzo",
                                           "g", "J3 Nm", "J2 Nm", "J1 Nm", "esito"), righe))


class PesoCard(QFrame):
    """Taratura del peso per zampa: corpo che scorre, forze ai piedi dalle coppie. Si fa una volta e si salva."""

    def __init__(self, source):
        super().__init__()
        self.setObjectName("card")
        self.source = source
        self.salvato = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        t = QHBoxLayout()
        t.addWidget(label("Peso per zampa (per il salto)", "title"))
        t.addStretch()
        self.b_via = bottone("Avvia taratura", lambda: self.source.send("peso"))
        self.b_stop = bottone("Ferma", lambda: self.source.send("peso_ferma"))
        t.addWidget(self.b_via)
        t.addWidget(self.b_stop)
        lay.addLayout(t)
        self.stato = label("")
        self.stato.setWordWrap(True)
        lay.addWidget(self.stato)
        self.ris = label("")
        self.ris.setWordWrap(True)
        lay.addWidget(self.ris)
        info = label("Robot in piedi e fermo, roll/pitch/yaw a 0. Il corpo scorre da −40 a +80 mm e torna (13 punti, "
                     "~40 s); in ogni punto il Pi media le coppie e ricava la forza di ogni piede (andata e ritorno "
                     "compensano l'attrito). Risultato: massa stimata, baricentro e il tx in cui davanti e dietro "
                     "portano uguale (posa per il salto). Si salva sul Pi e in Desktop/Astra/tarature.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)

    def update_data(self, s):
        s = s or {}
        ps, ris = s.get("peso"), s.get("peso_ris")
        ik = s.get("ik") or {}
        tr = s.get("trotto") or {}
        in_piedi = (s.get("phase") == "armato" and ik.get("modo") == "corpo" and ik.get("fase") == "attiva"
                    and not tr.get("attivo") and not s.get("caduta"))
        self.b_via.setEnabled(in_piedi and not ps)
        self.b_stop.setEnabled(bool(ps))
        if ps:
            self.stato.setText(f"<span style='color:{YELLOW}'>In corso:</span> punto {min(ps['i'] + 1, ps['n'])} di "
                               f"{ps['n']} ({ps['fase']}). Non toccarlo.")
        elif s:
            self.stato.setText(f"<span style='color:{MUTED}'>" + ("Pronta" if in_piedi else
                                                                  "Serve il robot in piedi (fermo)") + "</span>")
        if ris:
            if ris != self.salvato:
                self.salvato = ris
                salva_taratura("peso.json", ris)
            righe = [(f"{r['tx']:+.0f}", f"{r['kg']:.1f}",
                      *(f"{r['zampe_N'][g]:.0f}" for g in ("1", "2", "3", "4")),
                      f"{r['davanti'] * 100:.0f}%", f"{r['sinistra'] * 100:.0f}%", f"{r['cdm_x']:+.0f}",
                      f"{r['andata_ritorno_Nm']:.1f}") for r in ris.get("righe", [])]
            self.ris.setText(f"<b>{ris.get('data', '')}</b> — {ris.get('testo', '')}<br>" + tabella_html(
                ("tx mm", "kg", "AD N", "AS N", "PS N", "PD N", "davanti", "sinistra", "cdm x", "att. Nm"), righe))


# ------------------------------------------------------- 30 nov: scheda Dinamica -----
class Leva(QWidget):
    """Leva del gas verticale (30 nov, opzione 1): si trascina su e giu', a scatti; la parte sopra il massimo
    sbloccato e' tratteggiata e non si seleziona."""

    def __init__(self, vmin, vmax, passo, tacche, colore, cambiata):
        super().__init__()
        self.vmin, self.vmax, self.passo, self.tacche = vmin, vmax, passo, tacche
        self.colore, self.cambiata = colore, cambiata       # colore(v) -> stringa; cambiata(v) chiamata a ogni scatto
        self.valore, self.sbloccato = vmin, vmin
        self.setFixedWidth(96)
        self.setMinimumHeight(210)
        self.setCursor(Qt.SizeVerCursor)

    def imposta(self, valore=None, sbloccato=None):
        if sbloccato is not None:
            self.sbloccato = max(self.vmin, min(self.vmax, sbloccato))
        if valore is not None:
            self.valore = max(self.vmin, min(self.sbloccato, valore))
        elif self.valore > self.sbloccato:
            self.valore = self.sbloccato
        self.update()

    def _geo(self):
        return 14.0, self.height() - 14.0           # y in cima (vmax) e in fondo (vmin)

    def _y(self, v):
        top, bot = self._geo()
        return bot - (v - self.vmin) / (self.vmax - self.vmin) * (bot - top)

    def _da_y(self, y):
        top, bot = self._geo()
        v = self.vmin + (bot - y) / (bot - top) * (self.vmax - self.vmin)
        v = self.vmin + round((v - self.vmin) / self.passo) * self.passo
        return max(self.vmin, min(self.sbloccato, v))

    def _muovi(self, e):
        if not self.isEnabled():
            return
        v = self._da_y(e.position().y())
        if v != self.valore:
            self.valore = v
            self.update()
            self.cambiata(v)

    def mousePressEvent(self, e):
        self._muovi(e)

    def mouseMoveEvent(self, e):
        self._muovi(e)

    def wheelEvent(self, e):
        e.ignore()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        x0, w = 34.0, 18.0
        top, bot = self._geo()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(TRACK))
        p.drawRoundedRect(QRectF(x0, top, w, bot - top), 9, 9)
        # riempita: a fasce del colore di ogni scatto
        v = self.vmin
        while v < self.valore - 1e-9:
            v2 = min(self.valore, v + self.passo)
            col = QColor(self.colore(v2))
            if not self.isEnabled():
                col.setAlpha(90)
            p.setBrush(col)
            p.drawRect(QRectF(x0, self._y(v2), w, self._y(v) - self._y(v2) + 0.5))
            v = v2
        if self.sbloccato < self.vmax:                       # zona bloccata
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(MUTED), 1, Qt.DashLine))
            p.drawRoundedRect(QRectF(x0, top, w, self._y(self.sbloccato) - top), 9, 9)
        f = QFont(self.font())
        f.setPointSize(9)
        p.setFont(f)
        for t in self.tacche:
            y = self._y(t)
            p.setPen(QPen(QColor(MUTED), 1))
            p.drawLine(QPointF(x0 - 12, y), QPointF(x0 - 3, y))
            p.drawText(QRectF(x0 + w + 18, y - 8, 30, 16), Qt.AlignLeft | Qt.AlignVCenter, f"{t:g}")
        y = self._y(self.valore)                             # maniglia
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(TEXT if self.isEnabled() else MUTED))
        p.drawRoundedRect(QRectF(x0 - 12, y - 8, w + 24, 16), 4, 4)
        p.end()


def colore_salto(v):
    return GREEN if v <= 8 else YELLOW if v <= 15 else RED


def colore_corri(_v):
    return BLUE


def riquadri(nomi):
    """Riquadri dei numeri (nome sopra, valore grande sotto)."""
    g = QGridLayout()
    g.setSpacing(6)
    out = {}
    for i, nome in enumerate(nomi):
        f = QFrame()
        f.setObjectName("riquadro")
        f.setStyleSheet(f"QFrame#riquadro {{ background: #191c22; border: 1px solid {CARD_EDGE}; border-radius: 8px; }}")
        fl = QVBoxLayout(f)
        fl.setContentsMargins(10, 5, 10, 5)
        fl.setSpacing(0)
        n = label(nome, "muted")
        n.setStyleSheet("font-size: 11px;")
        fl.addWidget(n)
        v = label("—")
        v.setStyleSheet("font-size: 15px; font-weight: 700;")
        fl.addWidget(v)
        g.addWidget(f, 0, i)
        out[nome] = v
    return g, out


class SceltaPostura(QWidget):
    """Due pulsanti: postura provata (tx 65) o bilanciata (tx 55)."""

    TESTI = {"provata": "Provata · tx 65", "bilanciata": "Bilanciata · tx 55"}

    def __init__(self, iniziale, cambiata):
        super().__init__()
        self.valore, self.cambiata = iniziale, cambiata
        l = QHBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(0)
        self.b = {}
        for k, t in self.TESTI.items():
            b = QPushButton(t)
            b.setObjectName("vel")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet("padding: 4px 10px; font-size: 11px;")
            b.clicked.connect(lambda _=False, k=k: self.scegli(k))
            self.b[k] = b
            l.addWidget(b)
        self.mostra(iniziale)

    def mostra(self, k):
        self.valore = k
        for kk, b in self.b.items():
            b.setChecked(kk == k)

    def scegli(self, k):
        self.mostra(k)
        self.cambiata(k)


class DinamicaTab(QWidget):
    """Scheda Dinamica (30 nov): interruttore della modalita' dinamica, Salto e Corri con la leva del gas,
    Atterraggio H. Posture provata (tx 65) / bilanciata (tx 55) per salto e atterraggio."""

    def __init__(self, source, cammina):
        super().__init__()
        self.source, self.cammina = source, cammina
        self.s = {}
        self.corri_premuto = False
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 20)
        root.setSpacing(12)

        # ---- modalita' dinamica
        c0 = card()
        l0 = QHBoxLayout(c0)
        l0.setContentsMargins(18, 10, 18, 10)
        l0.setSpacing(14)
        l0.addWidget(label("Modalità dinamica", "title"))
        self.b_din = QPushButton("Dinamica 🔒")
        self.b_din.setObjectName("vel")
        self.b_din.setCheckable(True)
        self.b_din.setCursor(Qt.PointingHandCursor)
        self.b_din.clicked.connect(self.premi_dinamica)
        l0.addWidget(self.b_din)
        t0 = label("900 W su tutti, coppia piena, passo fino a 120 mm, controlli del volo larghi. Si accende da "
                   "disarmato, si spegne allo STOP. Temperature, STOP e controlli restano.", "muted")
        t0.setWordWrap(True)
        l0.addWidget(t0, 1)
        self.stato = label("", "muted")
        l0.addWidget(self.stato)
        root.addWidget(c0)

        riga = QHBoxLayout()
        riga.setSpacing(12)
        # ---- salto
        c1 = card()
        l1 = QVBoxLayout(c1)
        l1.setContentsMargins(18, 12, 18, 14)
        l1.setSpacing(8)
        h1 = QHBoxLayout()
        h1.addWidget(label("Salto", "title"))
        self.b_salto = QPushButton("Salto")
        self.b_salto.setObjectName("vel")
        self.b_salto.setCheckable(True)
        self.b_salto.setCursor(Qt.PointingHandCursor)
        self.b_salto.clicked.connect(self.premi_salto)
        h1.addWidget(self.b_salto)
        self.post_salto = SceltaPostura("provata", lambda k: self.cambia_postura(k, "salto"))
        h1.addWidget(self.post_salto)
        h1.addStretch()
        l1.addLayout(h1)
        self.salto_nota = label("", "muted")
        self.salto_nota.setWordWrap(True)
        l1.addWidget(self.salto_nota)
        b1 = QHBoxLayout()
        b1.setSpacing(16)
        self.leva_salto = Leva(0, 25, 1, (0, 5, 10, 15, 20, 25), colore_salto, self.leva_salto_cambiata)
        self.leva_salto.imposta(valore=5, sbloccato=5)
        b1.addWidget(self.leva_salto)
        d1 = QVBoxLayout()
        d1.setSpacing(8)
        self.salto_cm = QLabel("5 cm")
        self.salto_cm.setStyleSheet("font-size: 30px; font-weight: 700;")
        d1.addWidget(self.salto_cm)
        self.salto_info = label("", "muted")
        self.salto_info.setWordWrap(True)
        d1.addWidget(self.salto_info)
        self.b_salta = QPushButton("SALTA")
        self.b_salta.setCursor(Qt.PointingHandCursor)
        self.b_salta.setStyleSheet(f"QPushButton {{ background: {RED}; color: #1a0d0d; border: none; border-radius: 10px; "
                                   f"padding: 14px; font-size: 17px; font-weight: 700; }} "
                                   f"QPushButton:disabled {{ background: #4a2a2c; color: #8a6a6a; }}")
        self.b_salta.clicked.connect(self.premi_salta)
        d1.addWidget(self.b_salta)
        g1, self.n_salto = riquadri(("Ultimo", "J3 / J1", "Storto"))
        d1.addLayout(g1)
        d1.addStretch()
        b1.addLayout(d1, 1)
        l1.addLayout(b1)
        riga.addWidget(c1, 1)

        # ---- corri
        c2 = card()
        l2 = QVBoxLayout(c2)
        l2.setContentsMargins(18, 12, 18, 14)
        l2.setSpacing(8)
        h2 = QHBoxLayout()
        h2.addWidget(label("Corri", "title"))
        h2.addWidget(label("dritto in avanti, direzione con l'IMU", "muted"))
        h2.addStretch()
        l2.addLayout(h2)
        self.corri_nota = label("", "muted")
        self.corri_nota.setWordWrap(True)
        l2.addWidget(self.corri_nota)
        b2 = QHBoxLayout()
        b2.setSpacing(16)
        self.leva_corri = Leva(1, 4, 1, (1, 2, 3, 4), colore_corri, self.leva_corri_cambiata)
        self.leva_corri.imposta(valore=1, sbloccato=1)
        b2.addWidget(self.leva_corri)
        d2 = QVBoxLayout()
        d2.setSpacing(8)
        self.corri_v = QLabel("—")
        self.corri_v.setStyleSheet("font-size: 30px; font-weight: 700;")
        d2.addWidget(self.corri_v)
        self.corri_info = label("", "muted")
        self.corri_info.setWordWrap(True)
        d2.addWidget(self.corri_info)
        self.b_corri = QPushButton("CORRI · tieni premuto")
        self.b_corri.setCursor(Qt.PointingHandCursor)
        self.b_corri.setStyleSheet(f"QPushButton {{ background: {BLUE}; color: #0b1626; border: none; border-radius: 10px; "
                                   f"padding: 14px; font-size: 17px; font-weight: 700; }} "
                                   f"QPushButton:disabled {{ background: #1f3350; color: #5d7391; }}")
        self.b_corri.pressed.connect(self.corri_giu)
        self.b_corri.released.connect(self.corri_su)
        d2.addWidget(self.b_corri)
        g2, self.n_corri = riquadri(("Ultima", "J3 max", "Temp"))
        d2.addLayout(g2)
        d2.addStretch()
        b2.addLayout(d2, 1)
        l2.addLayout(b2)
        riga.addWidget(c2, 1)
        root.addLayout(riga)

        # ---- atterraggio
        c3 = card()
        l3 = QHBoxLayout(c3)
        l3.setContentsMargins(18, 10, 18, 10)
        l3.setSpacing(14)
        l3.addWidget(label("Atterraggio H", "title"))
        self.b_atterra = QPushButton("Atterraggio H")
        self.b_atterra.setObjectName("vel")
        self.b_atterra.setCheckable(True)
        self.b_atterra.setCursor(Qt.PointingHandCursor)
        self.b_atterra.clicked.connect(self.premi_atterra)
        l3.addWidget(self.b_atterra)
        self.post_atterra = SceltaPostura("provata", lambda k: self.cambia_postura(k, "atterraggio"))
        l3.addWidget(self.post_atterra)
        t3 = label("Va a 440 mm: sollevalo e lascialo (al massimo ~20 cm dai piedi), frena con H. Ripremi per tornare "
                   "in piedi normale.", "muted")
        t3.setWordWrap(True)
        l3.addWidget(t3, 1)
        g3, self.n_atterra = riquadri(("Ultimo",))
        l3.addLayout(g3)
        root.addWidget(c3)
        root.addStretch()

        self.timer_corri = QTimer(self)                 # segnale "tieni" finche' il pulsante e' premuto
        self.timer_corri.timeout.connect(self.corri_tieni)

    # ---- comandi
    def premi_dinamica(self):
        on = self.b_din.isChecked()
        self.b_din.setChecked(not on)
        if on:
            r = QMessageBox.question(self, "Modalità dinamica",
                                     "Sblocca coppia piena (70 A), potenza 900 W, controlli del volo larghi, passo fino "
                                     "a 120 mm e IMU veloce. Temperature, STOP e controlli restano.\n"
                                     "Torna normale allo STOP. Accendo?", QMessageBox.Yes | QMessageBox.No,
                                     QMessageBox.No)
            if r != QMessageBox.Yes:
                return
        self.source.send("dinamica", on=on)

    def premi_salto(self):
        cd = self.s.get("caduta") or {}
        on = bool(cd.get("salto"))
        self.b_salto.setChecked(on)
        if on:
            self.source.send("caduta_fine")
            return
        r = QMessageBox.question(self, "Salto",
                                 "Il robot va a 440 mm. Poi a ogni Salta: si abbassa a 320 mm, spinge a tutta coppia, "
                                 "stacca, in volo allunga le gambe e atterra con H.\n\nSpazio libero, tappetino, giunti "
                                 "sotto 50 °C. Procedere?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.source.send("salto", postura=self.post_salto.valore)

    def premi_salta(self):
        self.source.send("salto_via", cm=int(self.leva_salto.valore))

    def leva_salto_cambiata(self, v):
        self.salto_cm.setText(f"{v:.0f} cm")
        self._info_salto()

    def premi_atterra(self):
        cd = self.s.get("caduta") or {}
        demo = bool(cd.get("demo")) and not cd.get("salto")
        self.b_atterra.setChecked(demo)
        if demo:
            self.source.send("caduta_fine")
        else:
            self.source.send("caduta", demo=True, postura=self.post_atterra.valore)

    def cambia_postura(self, k, per):
        cd = self.s.get("caduta") or {}
        attivo = bool(cd.get("salto")) if per == "salto" else (bool(cd.get("demo")) and not cd.get("salto"))
        if attivo:
            self.source.send("caduta_postura", postura=k)    # cambia ora (solo da fermo in attesa)

    def leva_corri_cambiata(self, v):
        self._info_corri()
        tr = self.s.get("trotto") or {}
        if self.corri_premuto and tr.get("attivo"):
            self.source.send("corri", livello=int(v))        # cambio livello in corsa (il Pi controlla)

    def corri_giu(self):
        if not self.b_corri.isEnabled():
            return
        self.corri_premuto = True
        self.source.send("corri", livello=int(self.leva_corri.valore))
        self.timer_corri.start(200)

    def corri_tieni(self):
        # 30 nov: si continua a correre solo se il tasto sinistro e' davvero giu' sul pulsante e la finestra e' attiva
        # (cambio di finestra o rilascio perso: niente piu' "tieni", il Pi si ferma da solo dopo 0,5 s)
        giu = bool(QApplication.mouseButtons() & Qt.LeftButton)
        if not (self.corri_premuto and giu and self.b_corri.isDown() and self.window().isActiveWindow()):
            return self.corri_su()
        self.source.send("corri_tieni")

    def corri_su(self):
        if self.corri_premuto:
            self.corri_premuto = False
            self.timer_corri.stop()
            self.source.send("trotto_ferma")

    # ---- stato
    def _info_salto(self):
        cm = self.leva_salto.valore
        v = math.sqrt(2 * 9.81 * cm / 100.0)
        cd = self.s.get("caduta") or {}
        mx = cd.get("salto_max_cm") or 5
        ok = cd.get("salto_ok_cm") or 0
        self.salto_info.setText(f"stacco {v:.2f} m/s · spinta {v * v / (2 * 0.1) / 9.81:.1f} g".replace(".", ",")
                                + f"<br>massimo ora {mx} cm" + (f" (ultimo riuscito {ok} + 5)" if ok else " (primo salto)"))

    def _info_corri(self):
        lv = int(self.leva_corri.valore)
        liv = ((self.s.get("corri") or {}).get("livelli") or {}).get(str(lv))
        if liv:
            x, tv = liv
            v = x / (tv + 0.03) / 1000.0
            self.corri_v.setText(f"{v:.2f} m/s".replace(".", ","))
            mx = (self.s.get("corri") or {}).get("max", 1)
            self.corri_info.setText(f"livello {lv} · passo {x:.0f} mm · volo {tv:.2f} s".replace(".", ",")
                                    + f"<br>massimo ora livello {mx} · rampa 80 mm/s per passo")

    def update_data(self, s):
        s = s or {}
        self.s = s
        armato = s.get("phase") == "armato"
        din, din_ok = bool(s.get("dinamica")), bool(s.get("dinamica_abilitata"))
        self.b_din.setChecked(din)
        self.b_din.setText("Dinamica ON" if din else ("Dinamica" if din_ok else "Dinamica 🔒"))
        self.b_din.setEnabled(din or (din_ok and s.get("phase") == "lettura"))
        self.b_din.setToolTip("Bloccata nel server (DINAMICA_ABILITATA = False)" if not din_ok else
                              "Si accende da disarmato; torna normale allo STOP")
        ik = s.get("ik") or {}
        tr = s.get("trotto") or {}
        cd = s.get("caduta") or {}
        in_piedi = (armato and ik.get("modo") == "corpo" and ik.get("fase") == "attiva" and not ik.get("show")
                    and not ik.get("assesta") and not ik.get("riassesta") and not ik.get("poi_trotto")
                    and not tr.get("attivo") and not ik.get("guida"))
        libero = in_piedi and not cd                       # niente salto o atterraggio in corso
        if not s:
            st = "non connesso"
        elif not armato:
            st = "non armato"
        elif cd.get("salto"):
            st = "salto"
        elif cd:
            st = "atterraggio"
        elif tr.get("attivo"):
            st = "corre" if tr.get("verso") == "avanti" and (s.get("corri") or {}).get("attivo") else "trotto"
        elif in_piedi:
            st = "in piedi · pronto"
        else:
            st = "occupato o seduto"
        self.stato.setText(f"stato <b>{st}</b>")

        # salto
        salto_on = bool(cd.get("salto"))
        in_volo = cd.get("fase") in ("abbassa", "spinta", "cade", "impatto")
        self.b_salto.setChecked(salto_on)
        self.b_salto.setText("Salto ON" if salto_on else "Salto")
        self.b_salto.setEnabled((salto_on and not in_volo) or (in_piedi and not cd))
        self.leva_salto.imposta(sbloccato=cd.get("salto_max_cm") or 5)
        self.salto_cm.setText(f"{self.leva_salto.valore:.0f} cm")
        st_, tg = ik.get("set") or {}, ik.get("target") or {}
        fermo = bool(st_) and all(abs(st_[k] - tg.get(k, st_[k])) < 0.5 for k in st_)
        self.b_salta.setEnabled(salto_on and cd.get("fase") == "attesa" and not cd.get("ris_attesa") and fermo)
        if salto_on and cd.get("postura"):
            self.post_salto.mostra(cd["postura"])
        fasi = {"posa": "va a 440 mm…", "attesa": "pronto", "abbassa": "si abbassa…", "spinta": "SPINTA",
                "cade": "in volo", "impatto": "atterra", "ritorno": "torna ai guadagni normali…"}
        nota = (f"{fasi.get(cd.get('fase'), cd.get('fase'))} · postura {cd.get('postura') or 'provata'}: 440 mm, avanti "
                f"{cd.get('tx', 65)} mm" if salto_on else
                "Premi Salto: il robot va a 440 mm e aspetta. Postura scelta qui accanto.")
        if salto_on and cd.get("avviso"):
            nota += f"<br><span style='color:{RED}'>{cd['avviso']}</span>"
        self.salto_nota.setText(nota)
        self._info_salto()
        ris = s.get("caduta_ris") or []
        rs = next((r for r in reversed(ris) if r.get("tipo") == "salto"), None)
        if rs:
            self.n_salto["Ultimo"].setText(f"{rs.get('voluta_cm') or '?'} cm {rs.get('esito', '')}")
            self.n_salto["J3 / J1"].setText(f"{rs.get('j3_max', 0):.0f} / {rs.get('j1_max', 0):.0f} Nm")
            self.n_salto["Storto"].setText(f"{rs.get('storta_deg', 0):.1f}°".replace(".", ","))
        ra = next((r for r in reversed(ris) if r.get("tipo") == "atterraggio"), None)
        if ra:
            self.n_atterra["Ultimo"].setText(f"{(ra.get('altezza_mm') or 0) / 10:.0f} cm · {ra.get('j3_max', 0):.0f} Nm")

        # corri
        co = s.get("corri") or {}
        self.leva_corri.imposta(sbloccato=co.get("max") or 1)
        self._info_corri()
        attivo_corri = bool(tr.get("attivo")) and bool(co.get("attivo"))
        pronto = din and (libero or attivo_corri or self.corri_premuto)
        self.b_corri.setEnabled(pronto)
        self.leva_corri.setEnabled(bool(s))
        if not din:
            cn = "Serve la modalità dinamica accesa (qui sopra)."
        elif attivo_corri:
            cn = f"Corre a livello {co['attivo']}" + (" · si ferma" if tr.get("stop") else "")
        elif libero:
            cn = "Pronto: tieni premuto CORRI (lo lasci e si ferma in piedi). Spazio libero davanti."
        else:
            cn = "Serve il robot in piedi e fermo (Guida spenta)."
        self.corri_nota.setText(cn)
        r = tr.get("ris") or {}
        if r.get("corri"):
            self.n_corri["Ultima"].setText(f"liv {r['corri']} · {r.get('v_media', 0) / 1000:.2f} m/s".replace(".", ",")
                                           + ("" if r.get("corri_ok") else " ✗"))
            self.n_corri["J3 max"].setText(f"{r.get('j3_max', 0):.0f} Nm")
            self.n_corri["Temp"].setText(f"{r.get('temp_max', 0):.0f} °C")
        if self.corri_premuto and not s:
            self.corri_su()

        # atterraggio
        demo = bool(cd.get("demo")) and not salto_on
        self.b_atterra.setChecked(demo)
        self.b_atterra.setText(f"Atterraggio {cd.get('profilo', '')} ON" if demo else
                               f"Atterraggio {s.get('caduta_migliore', '')}".strip())
        self.b_atterra.setEnabled((demo and not in_volo) or (in_piedi and not cd))
        if demo and cd.get("postura"):
            self.post_atterra.mostra(cd["postura"])


class ControlloTab(QWidget):
    """Solo il controllo dei singoli giunti (19 novembre: prove e strumenti nella scheda Taratura)."""

    def __init__(self, source):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 14, 0, 0)
        self.giunti = GiuntiCard(source)
        root.addWidget(self.giunti)
        root.addStretch()

    def update_data(self, s):
        self.giunti.update_data(s)


class TaraturaTab(QWidget):
    """Prove e tarature (19 novembre): in vista solo quelle da fare (attrito dei joint 3, passo
    sul posto); nell'archivio quelle gia' fatte (verso e zeri, gioco del joint 3)."""

    def __init__(self, source, cammina):
        super().__init__()
        self.source = source
        self.salvata = False
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 20)
        root.setSpacing(14)
        self.attrito = AttritoCard(source)          # fatta il 20 novembre: nell'archivio
        self.metodi = MetodiCard(source, cammina)    # fatta il 20 novembre (scelto C): nell'archivio
        self.passo = PassoPostoCard(source, cammina)    # 24 nov: nell'archivio (sotto la riga dell'archivio)
        self.prova_j3 = ProvaJ3Card(source)
        # 25 nov: prove per la parte dinamica, sempre in vista in cima
        self.conf_prova = ConfigProvaCard(source)
        self.ginocchio = GinocchioCard(source)
        self.caduta = CadutaCard(source)
        self.peso = PesoCard(source)
        for w_ in (self.conf_prova, self.ginocchio, self.caduta, self.peso):
            root.addWidget(w_)
        # a test fatti (file completi) le schede dei test si nascondono: resta una riga per rifarli
        self.fatti = card()
        fl = QHBoxLayout(self.fatti)
        fl.setContentsMargins(18, 10, 18, 10)
        self.fatti_testo = label("", "muted")
        self.fatti_testo.setWordWrap(True)          # va a capo: non allarga la scheda (19 nov)
        self.fatti_testo.setMinimumWidth(200)
        self.fatti_testo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        fl.addWidget(self.fatti_testo, 1)
        self.mostra_test = QPushButton("Mostra l'archivio")
        self.mostra_test.setCheckable(True)
        self.mostra_test.setCursor(Qt.PointingHandCursor)
        fl.addWidget(self.mostra_test)
        root.addWidget(self.fatti)
        root.addWidget(self.passo)
        root.addWidget(self.metodi)
        root.addWidget(self.attrito)
        self.zeri = ZeroCard(source)
        root.addWidget(self.zeri)
        root.addWidget(self.prova_j3)

        c = card()
        lay = QVBoxLayout(c)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(10)
        lay.addWidget(label("Da fare: prova del verso (temporanea)", "title"))
        info = label("Da armato, a controllo encoder finito. Un giunto alla volta si muove di 5° e resta "
                     "fermo: guarda il giunto dal punto indicato e rispondi se ruota nel verso scritto. "
                     "Alla fine la tabella viene salvata in Desktop/Astra/tabella_versi.json.", "muted")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.avvia = QPushButton("Avvia prova del verso")
        self.avvia.setCursor(Qt.PointingHandCursor)
        self.avvia.clicked.connect(lambda: self.source.send("verso_avvia"))
        riga0 = QHBoxLayout()
        riga0.addWidget(self.avvia)
        riga0.addStretch()
        lay.addLayout(riga0)

        self.domanda = label("", None)
        self.domanda.setWordWrap(True)
        self.domanda.setStyleSheet("font-size:17px; font-weight:600; padding:8px 0;")
        lay.addWidget(self.domanda)
        riga = QHBoxLayout()
        riga.setSpacing(8)
        self.si = QPushButton("Sì")
        self.no = QPushButton("No")
        self.ripeti = QPushButton("Ripeti il movimento")
        for b, r in ((self.si, "si"), (self.no, "no"), (self.ripeti, "ripeti")):
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumWidth(90)
            b.clicked.connect(lambda _=False, r=r: self.source.send("verso_risposta", r=r))
            riga.addWidget(b)
        riga.addStretch()
        lay.addLayout(riga)
        root.addWidget(c)
        self.card_verso = c

        t = card()
        tl = QVBoxLayout(t)
        tl.setContentsMargins(18, 14, 18, 16)
        tl.addWidget(label("Tabella dei versi", "title"))
        self.griglia = QGridLayout()
        self.griglia.setHorizontalSpacing(18)
        for c_, n in enumerate(("ID", "GIUNTO", "POSITIVO =", "COME IL 10 NOV.")):
            self.griglia.addWidget(label(n, "caption"), 0, c_)
        self.righe = {}
        for i, m in enumerate([10 * g + j for g in (1, 2, 3, 4) for j in (1, 2, 3)], start=1):
            celle = (label(str(m)), label(f"gamba {m // 10} · J{m % 10}", "muted"), label("—"), label("—"))
            for c_, w in enumerate(celle):
                self.griglia.addWidget(w, i, c_)
            self.righe[m] = celle
        tl.addLayout(self.griglia)
        root.addWidget(t)
        self.card_tabella = t
        root.addStretch()

    def update_data(self, s):
        for w_ in (self.conf_prova, self.ginocchio, self.caduta, self.peso):
            w_.update_data(s)
        self.attrito.update_data(s)
        self.metodi.update_data(s)
        self.passo.update_data(s)
        trp = (s or {}).get("trotto") or {}
        self.prova_j3.update_data(s)
        self.zeri.update_data(s)
        vs = (s or {}).get("verso") or {}
        cal, _ = leggi_calibrazione()
        fatti = cal is not None
        mostra = not fatti or self.mostra_test.isChecked() or vs.get("running", False)
        self.fatti.setVisible(True)
        self.fatti_testo.setText((f"<span style='color:{GREEN}'>✓</span>" if fatti else f"<span style='color:{YELLOW}'>!</span>") + "&nbsp; Archivio: prova del verso e "
                                 f"allineamento degli zeri" + (f" ({cal['data']})" if fatti else " (da rifare: "
                                 "calibrazione non trovata)") + ", gioco del joint 3 (16 novembre), attrito dei joint 3 e metodo di comando (20 novembre, scelto C), passo sul posto, ginocchio kd e coppia-velocità, config di prova, config di prova, serie di cadute (B, D, E–I) e peso per zampa (25 novembre). Servono di nuovo "
                                 "dopo l'offset nei moteus o lavori sulla meccanica.")
        self.mostra_test.setText("Nascondi l'archivio" if self.mostra_test.isChecked() else "Mostra l'archivio")
        for w in (self.zeri, self.card_verso, self.card_tabella):
            w.setVisible(mostra)
        pj_ = (s or {}).get("prova_j3") or {}
        self.prova_j3.setVisible(mostra or (bool(pj_) and pj_.get("tipo") == "gioco"))
        # 25 nov: prova kd e coppia-velocita' del ginocchio fatte (J23): nell'archivio
        self.ginocchio.setVisible(mostra or pj_.get("tipo") in ("kd", "kd_mov", "cv"))
        # 25 nov sera: serie di cadute e peso fatti, nell'archivio (in vista se una e' in corso)
        # 25 nov notte: prove di caduta finite (robot sfondato alle 15:46): serie, config di prova e peso nell'archivio,
        # in vista solo se una e' in corso. L'atterraggio dimostrativo resta nella scheda Corpo.
        cd_ = (s or {}).get("caduta") or {}
        self.peso.setVisible(mostra or bool((s or {}).get("peso")))
        self.caduta.setVisible(mostra or (bool(cd_) and not cd_.get("demo")))
        self.conf_prova.setVisible(mostra)
        self.passo.setVisible(mostra or bool(trp.get("attivo") and trp.get("sul_posto")))   # 24 nov: nell'archivio
        self.attrito.setVisible(mostra or bool(((s or {}).get("attrito") or {}).get("attivo")))
        self.metodi.setVisible(mostra or bool(((s or {}).get("trotto") or {}).get("prova")))
        armato = bool(s) and s.get("phase") == "armato" and not s.get("micro_running")
        in_corso = vs.get("running", False)
        self.avvia.setEnabled(armato and not in_corso)
        d = vs.get("domanda")
        attende = bool(d) and d["fase"] in ("andata", "attesa")
        for b in (self.si, self.no, self.ripeti):
            b.setEnabled(attende)
        if d:
            stato = {"andata": "si sta muovendo…", "attesa": "", "ritorno": "torna indietro…",
                     "pausa": "", "pausa_ripeti": "ripeto…"}.get(d["fase"], "")
            self.domanda.setText(
                f"Gamba {d['gamba']} ({d['nome_gamba']}) · joint {d['joint']} · ID {d['id']}<br>"
                f"<span style='font-weight:400'>Si muove di {d['gradi']:+.0f}°. Guardando <b>{d['vista']}</b>, "
                f"ruota in senso <b>{d['atteso'].upper()}</b>?</span>"
                f"<br><span style='color:{MUTED}; font-size:12px; font-weight:400'>{d['fatti']}/12 fatti · {stato}</span>")
        elif not s:
            self.domanda.setText("<span style='color:%s'>Non connesso</span>" % MUTED)
        elif not armato and not in_corso:
            self.domanda.setText("<span style='color:%s'>Premi ARM e aspetta la fine del controllo encoder</span>" % MUTED)
        else:
            self.domanda.setText("")
        ris = vs.get("risultati", {})
        for m, (_, _, pos, uguale) in self.righe.items():
            r = ris.get(str(m))
            if r:
                pos.setText(f"{r['positivo']} visto {r['vista']}")
                uguale.setText(f"<span style='color:{GREEN}'>sì</span>" if r["come_10_novembre"]
                               else f"<span style='color:{RED}'>NO</span>")
            else:
                pos.setText("—")
                uguale.setText("—")
        # a prova finita con tutte le risposte: salva la tabella sul Mac (una volta), solo se la
        # prova si e' svolta con questa GUI aperta. Cosi' riaprendo la GUI non si sovrascrive
        # una tabella corretta a mano con i risultati rimasti in memoria sul Pi.
        if in_corso:
            self.vista_prova = True
        if len(ris) == 12 and not in_corso and not self.salvata and getattr(self, "vista_prova", False):
            try:
                cartella = os.path.dirname(CARTELLA_BB)
                os.makedirs(cartella, exist_ok=True)
                with open(os.path.join(cartella, "tabella_versi.json"), "w") as f:
                    json.dump({"data": time.strftime("%Y-%m-%d %H:%M"), "versi": ris}, f, indent=2)
                ricarica_calibrazione()
                self.salvata = True
                self.vista_prova = False
            except OSError:
                pass
        elif len(ris) < 12:
            self.salvata = False


# ------------------------------------------------------- 6 dic: scheda Policy -----
POLICY_VX = (0.2, 0.4, 0.5)      # m/s: velocita' massima avanti scelta (il server taglia comunque a 0,6)
POLICY_VY = 0.2                   # m/s di lato a pallina tutta di lato
POLICY_WZ = 0.6                   # rad/s a slider tutto di lato
GAMBE_POLICY = {"FR": "front right", "FL": "front left", "RR": "rear right", "RL": "rear left"}
TIPI_POLICY = {"hip": "J1 hip", "thigh": "J2 thigh", "calf": "J3 knee"}


def num_en(v, fmt=".1f", unita=""):
    """8 Dec: the Policy tab is in English: decimal point, not comma."""
    return "—" if v is None else f"{v:{fmt}}{unita}"


POLICY_IDS = [11, 12, 13, 21, 22, 23, 41, 42, 43, 31, 32, 33]     # ordine della policy: FR, FL, RR, RL
CARTELLA_VERIFICA = os.path.join(CARTELLA_ASTRA, "policy_verifica")


def _scrivi_csv(percorso, righe):
    """In un thread: Desktop/Astra e' su iCloud e una scrittura lenta non deve fermare la finestra."""
    def lavoro():
        try:
            os.makedirs(os.path.dirname(percorso), exist_ok=True)
            with open(percorso, "w") as f:
                f.write("\n".join(righe) + "\n")
        except Exception as e:
            print(f"Log della verifica non salvato: {e}")
    threading.Thread(target=lavoro, daemon=True).start()


class PolicyTab(QWidget):
    """Modalita' Policy (6 dic). Tappa 1: verifica in sola lettura (anche da disarmato). Tappa 2: prova automatica col
    robot tenuto a mano. Tappa 3+: a terra in piedi, cursore e comando. (Niente imbracatura.) Vecchio testo:
    giunto per giunto con conferma del verso. Poi: in ombra (cursore 0), 25, 50, 100% con il comando di velocita'."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.attiva = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 8)
        lay.setSpacing(12)

        # --- stato
        c = QFrame(); c.setObjectName("card"); cl = QVBoxLayout(c); cl.setContentsMargins(18, 14, 18, 16)
        t = QHBoxLayout(); t.addWidget(label("Policy v1 (velocity, 50 Hz)", "title")); t.addStretch()
        self.pill = Pill(); t.addWidget(self.pill); cl.addLayout(t)
        self.stato = label(""); self.stato.setWordWrap(True); cl.addWidget(self.stato)
        lay.addWidget(c)

        # --- tappa 1: verifica in sola lettura
        c = QFrame(); c.setObjectName("card"); cl = QVBoxLayout(c); cl.setContentsMargins(18, 14, 18, 16)
        t = QHBoxLayout(); t.addWidget(label("1 · Read-only check", "title")); t.addStretch()
        self.b_ver = bottone("Show", self.premi_verifica, checkable=True); t.addWidget(self.b_ver); cl.addLayout(t)
        info = label("The angles as the policy sees them, from the real readings (works disarmed too). Sitting: "
                     "thigh ~+85°, knee ~−180°, gravity ~(0, 0, −1). Nose down: gravity x turns positive; "
                     "left side down: gravity y turns positive.", "muted")
        info.setWordWrap(True); cl.addWidget(info)
        self.tab_ver = label(""); self.tab_ver.setWordWrap(True); cl.addWidget(self.tab_ver)
        lay.addWidget(c)
        c.setVisible(False)      # 8 Dec: check already done on the robot (6 Dec); hidden, code kept

        # --- 6 dic sera: prova automatica col robot tenuto a mano
        c = QFrame(); c.setObjectName("card"); cl = QVBoxLayout(c); cl.setContentsMargins(18, 14, 18, 16)
        t = QHBoxLayout(); t.addWidget(label("2 · Automatic test (robot held by hand)", "title")); t.addStretch()
        self.b_auto = bottone("Start test (in 10 s)", self.premi_auto)
        t.addWidget(self.b_auto); cl.addLayout(t)
        self.auto_testo = label(""); self.auto_testo.setWordWrap(True); self.auto_testo.setStyleSheet("font-size:15px;")
        cl.addWidget(self.auto_testo)
        self.auto_esiti = label(""); self.auto_esiti.setWordWrap(True); cl.addWidget(self.auto_esiti)
        info = label("Robot armed, homing done, sitting on the floor. After the click you have 10 s to lift it: feet at least "
                     "50 cm off the floor, hands on the body and away from the legs. Then on its own, at 10 N m: the legs go to "
                     "the policy pose (2.5 s), each joint +5° and back with a check on the readings, all ±5° for "
                     "4 s, back to the homing pose. About 35 s in total. If a check fails it exits slowly on its own; "
                     "if the body tilts more than 30° it sits down. At the end put it down and press STOP.", "muted")
        info.setWordWrap(True); cl.addWidget(info)
        lay.addWidget(c)
        c.setVisible(False)      # 8 Dec: automatic test already passed (12/12, 6 Dec); hidden, code kept

        # --- avvio
        c = QFrame(); c.setObjectName("card"); cl = QVBoxLayout(c); cl.setContentsMargins(18, 14, 18, 16)
        cl.addWidget(label("Policy v1 · sequences: start in hand, then on the floor on a mat", "title"))
        # 6 dic sera: sequenze a tempo (clic, 10 s per andare vicino al robot, poi va da sola; STOP dal telefono)
        r = QHBoxLayout()
        r.addWidget(label("Timed sequence:", "muted"))
        self.b_seq_fermo = bottone("Step 3: stand still (~100 s)", lambda: self.premi_sequenza("fermo"))
        self.b_seq_muovi = bottone("Step 4: turn and forward (~66 s)", lambda: self.premi_sequenza("muovi"))
        self.b_esci = bottone("Exit", lambda: self.source.send("policy", azione="esci"))
        r.addWidget(self.b_seq_fermo); r.addWidget(self.b_seq_muovi); r.addStretch(); r.addWidget(self.b_esci)
        cl.addLayout(r)
        self.seq_testo = label(""); self.seq_testo.setWordWrap(True); self.seq_testo.setStyleSheet("font-size:15px;")
        cl.addWidget(self.seq_testo)
        info = label("Robot armed, homing done, SITTING. Click, then you have 10 s to lift it and hold it level: the legs "
                     "go to the policy pose in the air (feet narrower than our pose: they could not narrow with the "
                     "feet on the floor). When they stop you have 10 s to put it down on the mat. Then on its own. "
                     "Step 3: shadow 20 s, 25% 15 s, 50% 15 s, 100% 30 s, zero command. Torque cap 30 N m. Step 4: shadow, 25, 50, 100% "
                     "(5+5+5+8 s), turn left 0.3 rad/s 4 s, still 4 s, right 4 s, still 4 s, forward 0.4 m/s "
                     "3 s, still 5 s. At the end (and with Exit on the floor) you have 10 s to lift it again: in the air the "
                     "legs go back to sitting, then 10 s to put it down and it crouches and disarms. If you did not lift it "
                     "(knees still loaded) it sits on the floor with the hips fixed. STOP from the phone: sit with the hips "
                     "fixed. The command has a ramp (no hard stops).",
                     "muted")
        info.setWordWrap(True); cl.addWidget(info)
        # 6 dic: niente piu' avvio da in piedi (i piedi non possono stringersi da appoggiati): parte nascosta
        self.manuale = QWidget(); cl_vero = cl; cl = QVBoxLayout(self.manuale); cl.setContentsMargins(0, 0, 0, 0)
        r = QHBoxLayout()
        r.addWidget(label("Torque cap", "muted"))
        self.b_coppia = {}
        for v in (10, 20, 30):
            b = bottone(f"{v} Nm", lambda _=False, v=v: self._scegli_coppia(v), checkable=True)
            self.b_coppia[v] = b; r.addWidget(b)
        self.coppia = 20; self.b_coppia[20].setChecked(True)
        r.addStretch()
        self.b_avvia = bottone("Start (shadow)", self.premi_avvia)
        self.b_esci = bottone("Exit", lambda: self.source.send("policy", azione="esci"))
        r.addWidget(self.b_avvia)
        cl.addLayout(r)
        self.perche = label(""); self.perche.setWordWrap(True); cl.addWidget(self.perche)
        info = label("First: Stand up and Standing pose (Body tab). Start moves the joints to the policy pose in 2.5 s "
                     "(also at 0%), then switches to its gains. Exit goes back to the previous standing pose. STOP at the top: "
                     "sit from the current pose. If the body tilts more than 20° it sits on its own. While the policy runs "
                     "the Pi accepts only policy commands, STOP, CUT, DISARM and black box.", "muted")
        info.setWordWrap(True); cl.addWidget(info)
        cl_vero.addWidget(self.manuale); self.manuale.setVisible(False)
        lay.addWidget(c)

        # --- 7 dic: SuperMimic a terra, dalla nostra posa in piedi (niente sollevamento)
        c = QFrame(); c.setObjectName("card"); cl = QVBoxLayout(c); cl.setContentsMargins(18, 14, 18, 16)
        cl.addWidget(label("SuperMimic · on the floor, starts from our standing pose", "title"))
        r = QHBoxLayout()
        r.addWidget(label("Timed sequence:", "muted"))
        self.b_mimic_fermo = bottone("Hold still (~90 s)", lambda: self.premi_mimic("fermo"))
        self.b_mimic_clip = bottone("Still clip (~70 s)", lambda: self.premi_mimic("clip"))
        b_esci_m = bottone("Exit", lambda: self.source.send("policy", azione="esci"))
        r.addWidget(self.b_mimic_fermo); r.addWidget(self.b_mimic_clip); r.addStretch(); r.addWidget(b_esci_m)
        cl.addLayout(r)
        self.mimic_testo = label(""); self.mimic_testo.setWordWrap(True); self.mimic_testo.setStyleSheet("font-size:15px;")
        cl.addWidget(self.mimic_testo)
        self.mimic_info = label(""); self.mimic_info.setWordWrap(True); cl.addWidget(self.mimic_info)
        info = label("First: Stand up and Standing pose (Body tab), hard floor, 1 m clear around. Click, then 10 s "
                     "to go near the robot: NO lifting, it stays standing. It takes its current pose, switches "
                     "to the policy gains in 2 s (it lowers by a few cm), shadow, then 25%, 50%, 100%. Hold "
                     "still: shadow 20 s, 25% 15 s, 50% 15 s, 100% 30 s. Still clip: shadow 15 s, 25% 10 s, 50% 10 s, "
                     "100% 10 s, then the stand_006 clip (2.8 s, very little motion) and hold still 12 s. Torque "
                     "cap 30 N m; it sits on its own if the body tilts more than 20°, if a joint stays above "
                     "27 N m for 0.5 s or if the network is late 3 times in a row. At the end: if the feet do not "
                     "need to move it goes back to standing in our pose, otherwise it sits with the hips fixed. STOP from "
                     "the phone: sit with the hips fixed.", "muted")
        info.setWordWrap(True); cl.addWidget(info)
        lay.addWidget(c)

        # --- 8 Dec: PACE actuator identification (group package), robot strapped on a box
        c = QFrame(); c.setObjectName("card"); cl = QVBoxLayout(c); cl.setContentsMargins(18, 14, 18, 16)
        cl.addWidget(label("PACE · actuator identification (robot on the table, one leg free)", "title"))
        r = QHBoxLayout()
        self.b_pace_avvia = bottone("Start session", lambda: self.premi_pace(False))
        self.b_pace_dry = bottone("Dry run (no torque)", lambda: self.premi_pace(True))
        self.b_pace_pronto = bottone("Ready", lambda: self.source.send("policy", azione="pace", passo="pronto"))
        self.b_pace_salta = bottone("Skip run", lambda: self.source.send("policy", azione="pace", passo="salta"))
        self.b_pace_fine = bottone("End session", lambda: self.source.send("policy", azione="esci"))
        for b in (self.b_pace_avvia, self.b_pace_dry):
            r.addWidget(b)
        r.addStretch()
        for b in (self.b_pace_pronto, self.b_pace_salta, self.b_pace_fine):
            r.addWidget(b)
        cl.addLayout(r)
        self.pace_testo = label(""); self.pace_testo.setWordWrap(True); self.pace_testo.setStyleSheet("font-size:16px;")
        cl.addWidget(self.pace_testo)
        self.pace_esito = label(""); self.pace_esito.setWordWrap(True); cl.addWidget(self.pace_esito)
        self.pace_info = label(""); self.pace_info.setWordWrap(True); cl.addWidget(self.pace_info)
        info = label("Arm on the floor as usual (homing), then Start session: all joints stay STIFF in the homing pose "
                     "(as after ARM). Put the robot on the table; the body must not move (strap or weight if needed). For each run the "
                     "card says which leg must hang free over the edge (SET LEG ...): move the robot, check the leg by "
                     "hand through its range, then press Ready and step back. 10 s countdown, then: ramp 2.5 s to the "
                     "centre pose (hip 0°, thigh 44°, knee −72°), hold 1 s, 30 s sweep 0.1–8 Hz at the policy gains "
                     "(the other 3 legs stay stiff in the homing pose), hold 1 s, the leg ramps back to the homing pose. Order: per leg half set, then "
                     "full set twice (12 runs). A run with flags is repeated. Aborts (STOP, fault, trunk tilt change > 2°, "
                     "a joint at the 30 N m cap > 0.5 s): damping 1.5 s, then motors off. NEVER the sit-down (it would "
                     "push the legs into the table). After an abort, re-arm and Start session resumes at the same run. "
                     "Dry run: same sequence with zero gains (the leg hangs), to check the logging; it does not advance.",
                     "muted")
        info.setWordWrap(True); cl.addWidget(info)
        lay.addWidget(c)

        # --- cursore e comando (6 dic: nascosto finche' non si avvia di nuovo a mano)
        c = QFrame(); c.setObjectName("card"); cl = QVBoxLayout(c); cl.setContentsMargins(18, 14, 18, 16)
        self.card_comando = c
        cl.addWidget(label("4 · Policy weight and command (on the floor)", "title"))
        r = QHBoxLayout()
        self.b_alfa = {}
        for v in (0.0, 0.25, 0.5, 1.0):
            b = bottone("shadow" if v == 0 else f"{v * 100:.0f}%",
                        lambda _=False, v=v: self.source.send("policy", azione="alfa", valore=v), checkable=True)
            self.b_alfa[v] = b; r.addWidget(b)
        r.addStretch(); cl.addLayout(r)
        info = label("In shadow the policy computes but the joints stay in its pose: watch max action (it should stay "
                     "below ~1.5 when still). Each slider step ramps in 0.5 s.", "muted")
        info.setWordWrap(True); cl.addWidget(info)
        cl.addSpacing(6)
        cl.addWidget(label("Velocity command (released = stop)", "title"))
        r = QHBoxLayout()
        self.pallina = Pallina(); r.addWidget(self.pallina)
        col = QVBoxLayout()
        rr = QHBoxLayout(); rr.addWidget(label("Forward max", "muted"))
        self.b_vx = {}
        for v in POLICY_VX:
            b = bottone(f"{v:.2f} m/s", lambda _=False, v=v: self._scegli_vx(v), checkable=True)
            self.b_vx[v] = b; rr.addWidget(b)
        self.vx_max = POLICY_VX[0]; self.b_vx[self.vx_max].setChecked(True)
        rr.addStretch(); col.addLayout(rr)
        col.addWidget(label("Rotation", "muted"))
        self.ruota = SliderRuota(); col.addWidget(self.ruota)
        self.cmd_testo = label(""); col.addWidget(self.cmd_testo)
        col.addStretch(); r.addLayout(col, 1); cl.addLayout(r)
        info = label("In the model with the real friction, policy v1 moves forward from ~0.4 m/s commanded; below that it steps "
                     "in place. The command lasts 0.5 s: if the GUI stops sending it the robot stops.", "muted")
        info.setWordWrap(True); cl.addWidget(info)
        lay.addWidget(c)
        c.setVisible(False)
        lay.addStretch()

        self.log_file, self.log_righe, self.log_t_salva = None, [], 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._manda_comando)
        self.timer.start(100)

    # --- scelte
    def _scegli_coppia(self, v):
        self.coppia = v
        for k, b in self.b_coppia.items():
            b.setChecked(k == v)

    def _scegli_vx(self, v):
        self.vx_max = v
        for k, b in self.b_vx.items():
            b.setChecked(k == v)

    def premi_verifica(self):
        on = self.b_ver.isChecked()
        self.source.send("policy", azione="verifica", on=on)
        if on:      # 6 dic: Mostra registra anche tutto in Desktop/Astra/policy_verifica (10 righe/s)
            self.log_righe, self.log_t_salva = [], time.monotonic()
            self.log_file = os.path.join(CARTELLA_VERIFICA, time.strftime("verifica_%Y-%m-%d_%H-%M-%S.csv"))
            self.b_ver.setText("Show · logging")
        else:
            self._salva_log()
            self.log_file = None
            self.b_ver.setText("Show")

    def _salva_log(self):
        if getattr(self, "log_file", None) and self.log_righe:
            _scrivi_csv(self.log_file, list(self.log_righe))

    def _registra(self, s, v):
        if not getattr(self, "log_file", None) or not v or v.get("q_deg") is None:
            return
        if not self.log_righe:
            n = v["nomi"]
            self.log_righe.append(",".join(
                ["t", "fase", "attiva"] + [f"q_{x}" for x in n] + [f"dq_{x}" for x in n] + ["gx_b", "gy_b", "gz_b"]
                + ["wx", "wy", "wz", "incl"] + [f"giri_{m}" for m in POLICY_IDS]
                + ["imu_roll", "imu_pitch", "imu_yaw", "imu_gx", "imu_gy", "imu_gz"]))
        mot, imu = s.get("motors") or {}, s.get("imu") or {}
        f = lambda x: "" if x is None else f"{x:.5g}"
        self.log_righe.append(",".join(
            [f"{s.get('t', 0):.2f}", str(s.get("phase", "")), str(int(self.attiva))]
            + [f(x) for x in v["q_deg"]] + [f(x) for x in v["dq_deg_s"]] + [f(x) for x in (v.get("gravita") or [None] * 3)]
            + [f(x) for x in (v.get("giro_rad_s") or [None] * 3)] + [f(v.get("inclinazione_deg"))]
            + [f((mot.get(str(m)) or {}).get("pos")) for m in POLICY_IDS]
            + [f(imu.get(k)) for k in ("roll", "pitch", "yaw", "gx", "gy", "gz")]))
        if time.monotonic() - self.log_t_salva > 3.0:          # copia ogni 3 s (se la GUI si chiude resta quasi tutto)
            self.log_t_salva = time.monotonic()
            self._salva_log()

    def premi_avvia(self):
        testo = (f"Robot ON THE FLOOR, standing on a mat, torque cap {self.coppia} N m.\n\nThe joints go to the policy pose in 2.5 s "
                 "(also in shadow). Keep a hand on STOP.\n\nStart?")
        if QMessageBox.question(self, "Start the policy?", testo, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) == QMessageBox.Yes:
            self.source.send("policy", azione="avvia", coppia=self.coppia)

    def premi_sequenza(self, nome):
        testi = {"fermo": "Step 3, stand still: shadow 20 s, then 25%, 50%, 100% for 30 s (zero command), 30 N m. ~100 s. Leave at least 1 m clear around.",
                 "muovi": "Step 4: 100%, turn left and right (0.3 rad/s), forward 0.4 m/s for 3 s, stop, "
                          "then Exit. ~56 s."}
        testo = (f"{testi[nome]}\n\nRobot SITTING, armed, homing done. In 10 s the legs move: lift it first "
                 "and hold it level, hands on the body. When the legs stop you have 10 s to put it down on the mat.\n"
                 "Phone with STOP at hand.\n\nStart?")
        if QMessageBox.question(self, "Sequence on the floor", testo, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) == QMessageBox.Yes:
            self.source.send("policy", azione="sequenza", nome=nome)

    def premi_mimic(self, nome):
        testi = {"fermo": "SuperMimic 'hold still': shadow 20 s, then 25%, 50%, 100% for 30 s. ~90 s after the countdown.",
                 "clip": "SuperMimic still clip: shadow, 25%, 50%, 100%, then the stand_006 clip (2.8 s) and hold still. ~70 s after the countdown."}
        testo = (f"{testi[nome]}\n\nRobot STANDING in our pose (Standing pose), on a hard floor, 1 m clear "
                 "around. No lifting: after 10 s it starts on its own, on the floor.\nPhone with STOP at "
                 "hand.\n\nStart?")
        if QMessageBox.question(self, "SuperMimic on the floor", testo, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) == QMessageBox.Yes:
            self.source.send("policy", azione="mimic", nome=nome)

    def premi_pace(self, dry):
        testo = (("DRY RUN: the same sequence with ZERO gains (the legs hang, no torque), to check the logging.\n\n"
                  if dry else "")
                 + "Robot armed, homing done. After Start all joints stay stiff in the homing pose "
                   "(as after ARM).\n\nThen: put the robot on the table (the body must not move) and follow the card: SET LEG "
                   "..., Ready, step back. Phone with STOP at hand.\n\nStart the PACE session?")
        if QMessageBox.question(self, "PACE session", testo, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) == QMessageBox.Yes:
            self.source.send("policy", azione="pace", passo="avvia", dry=bool(dry))

    def premi_auto(self):
        testo = ("After the click you have 10 seconds to lift the robot and hold it level: feet at least 50 cm off the floor, "
                 "hands on the body, away from the legs.\n\nThen it runs on its own for about 35 s at 10 N m: the legs "
                 "extend to the policy pose, each joint +5° and back, all ±5°, back.\n\n"
                 "If something is wrong: STOP (or Exit).\n\nStart?")
        if QMessageBox.question(self, "Automatic test in hand", testo, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) == QMessageBox.Yes:
            self.source.send("policy", azione="auto")

    def _comando(self):
        vx = vy = wz = 0.0
        if self.pallina.p is not None and math.hypot(*self.pallina.p) >= PALLINA_MORTA:
            vx = max(-1.0, min(1.0, -self.pallina.p[1])) * self.vx_max
            vy = max(-1.0, min(1.0, -self.pallina.p[0])) * POLICY_VY
        if self.ruota.v is not None and abs(self.ruota.v) >= RUOTA_MORTA:
            wz = -self.ruota.v * POLICY_WZ
        return round(vx, 3), round(vy, 3), round(wz, 3)

    def _manda_comando(self):
        if not self.attiva or getattr(self, "in_sequenza", False):
            return
        vx, vy, wz = self._comando()
        self.source.send("policy", azione="comando", vx=vx, vy=vy, wz=wz)

    # --- aggiornamento
    def update_data(self, s):
        s = s or {}
        p = s.get("policy") or {}
        armato = s.get("phase") == "armato"
        self.attiva = bool(p.get("attiva"))
        fase = p.get("fase")
        w = p.get("wiggle")
        if not s:
            self.pill.set("—", MUTED)
        elif p.get("errore"):
            self.pill.set("NOT AVAILABLE", RED)
        elif self.attiva:
            nome = {"rampa": "to its pose", "guadagni": "its gains", "esci_alfa": "exiting", "esci_guad": "exiting",
                    "ritorno": "returning", "conto": "countdown"}.get(fase, "shadow" if p.get("alfa", 0) == 0 else f"{p.get('alfa', 0) * 100:.0f}%")
            if p.get("pace_attiva"):
                nome = {"pace_posiziona": "PACE · stiff, waiting", "pace_rientro": "PACE · back home", "pace_conto": "PACE · countdown", "pace_rampa": "PACE · ramp",
                        "pace_tieni": "PACE · hold", "pace_play": "PACE · sweep", "pace_fine": "PACE · hold",
                        "pace_smorza": "PACE · motors off"}.get(fase, "PACE")
            self.pill.set(f"ACTIVE · {nome}", YELLOW if p.get("alfa", 0) == 0 else RED)
        else:
            self.pill.set("OFF", GREEN)
        righe = []
        if p.get("errore"):
            righe.append(f"<span style='color:{RED}'>{p['errore']}</span>")
        elif "diff_rete" in p:
            righe.append(f"Network checked against onnxruntime at server start (diff {p['diff_rete']:.1e}).")
        if self.attiva and not p.get("pace_attiva") and fase != "conto":
            righe.append(f"{'Held by hand' if p.get('appeso') else 'On the floor'} · torque {p.get('coppia', 0):.0f} N m · "
                         f"steps {p.get('passi', 0)} · compute {num_en(p.get('calcolo_ms'), '.2f', ' ms')} · "
                         f"max action {num_en(p.get('azione_max'), '.2f')} · limit clips {p.get('tagli_limite', 0)}, "
                         f"jumps {p.get('tagli_passo', 0)}")
        self.stato.setText("<br>".join(righe))

        # verifica
        v = p.get("verifica")
        if self.b_ver.isChecked():
            self._registra(s, v)
            if self.log_file:
                n = max(0, len(self.log_righe) - 1)
                self.b_ver.setToolTip(f"Log: {os.path.basename(self.log_file)} ({n} rows)")
        if self.b_ver.isChecked() and v:
            if v.get("q_deg") is None:
                self.tab_ver.setText(f"<span style='color:{MUTED}'>readings incomplete</span>")
            else:
                rr = [(f"{n.split('_')[0]} {TIPI_POLICY.get(n.split('_')[1], '')}", num_en(q, ".1f", "°"),
                       num_en(d, ".1f", "°"), num_en(dq, ".0f", "°/s"))
                      for n, q, d, dq in zip(v["nomi"], v["q_deg"], v["default_deg"], v["dq_deg_s"])]
                g = v.get("gravita") or [None] * 3
                gr = v.get("giro_rad_s") or [None] * 3
                self.tab_ver.setText(tabella_html(("joint", "policy q", "policy pose", "speed"), rr) +
                                     f"<br>gravity ({', '.join(num_en(x, '.2f') for x in g)}) · tilt "
                                     f"{num_en(v.get('inclinazione_deg'), '.1f', '°')} · gyro "
                                     f"({', '.join(num_en(x, '.2f') for x in gr)}) rad/s")
        elif not self.b_ver.isChecked():
            self.tab_ver.setText("")

        # avvio
        blocco = p.get("blocco_terra", "")
        self.b_avvia.setEnabled(bool(s) and armato and not self.attiva and not blocco and not p.get("errore"))
        self.b_esci.setEnabled(self.attiva and fase not in ("esci_alfa", "esci_guad", "ritorno"))
        self.perche.setText("" if (self.attiva or not s) else
                            (f"<span style='color:{MUTED}'>Cannot start: {blocco}</span>" if blocco else
                             f"<span style='color:{GREEN}'>Ready to start</span>"))
        for b in self.b_coppia.values():
            b.setEnabled(not self.attiva)

        # sequenze a terra
        sq = p.get("seq")
        self.in_sequenza = bool(sq)
        pronto_terra = bool(s) and armato and not self.attiva and not p.get("blocco_appeso") and not p.get("errore")
        self.b_seq_fermo.setEnabled(pronto_terra); self.b_seq_muovi.setEnabled(pronto_terra)
        if sq and fase == "conto":
            self.seq_testo.setText(f"<span style='color:{YELLOW}'>Lift it: the legs move in "
                                   f"<b>{p.get('conto_s', 0):.0f} s</b></span>")
        elif sq and self.attiva:
            if sq.get("solleva_s") is not None:
                self.seq_testo.setText(f"<span style='color:{YELLOW}'>LIFT IT: {sq['solleva_s']:.0f} s "
                                       "(then in the air the legs go back to sitting)</span>")
            elif sq.get("riappoggia_s") is not None:
                self.seq_testo.setText(f"<span style='color:{YELLOW}'>PUT IT DOWN (sitting): {sq['riappoggia_s']:.0f} s, "
                                       "then it crouches and disarms</span>")
            elif sq.get("fine") or fase in ("esci_alfa", "esci_guad", "ritorno"):
                self.seq_testo.setText("Sequence finished: in the air the legs go back to sitting")
            elif sq.get("k", -1) < 0:
                self.seq_testo.setText("Sequence: legs to the policy pose (keep it lifted)…")
            elif sq.get("k") == 0:
                self.seq_testo.setText(f"<span style='color:{YELLOW}'>PUT IT DOWN on the mat: "
                                       f"{num_en(sq.get('rimasti_s'), '.0f', ' s')}</span>")
            else:
                self.seq_testo.setText(f"Sequence: step <b>{sq['k'] + 1}/{sq['n']}</b> · "
                                       f"{num_en(sq.get('rimasti_s'), '.0f', ' s')} left · weight {p.get('alfa', 0) * 100:.0f}% · "
                                       f"command ({', '.join(num_en(x, '.2f') for x in (p.get('comando') or [0, 0, 0]))})")
        elif not self.attiva and self.seq_testo.text().startswith(("Sequence:", "Sequence finished", "<span")):
            self.seq_testo.setText("")

        # 7 dic: SuperMimic
        mi = p.get("mimic") or {}
        msq = mi.get("seq")
        pronto_m = (bool(s) and armato and not self.attiva and mi.get("stato") == "pronta" and not mi.get("blocco")
                    and not p.get("errore"))
        self.b_mimic_fermo.setEnabled(pronto_m); self.b_mimic_clip.setEnabled(pronto_m)
        if msq and fase == "conto":
            self.mimic_testo.setText(f"<span style='color:{YELLOW}'>SuperMimic starts in <b>{p.get('conto_s', 0):.0f} s"
                                     "</b> (it stays standing on the floor)</span>")
            self.mimic_info.setText("")
        elif msq and self.attiva:
            if fase in ("rampa", "guadagni"):
                self.mimic_testo.setText("SuperMimic: switching to the policy gains…")
            elif fase in ("esci_alfa", "esci_guad", "ritorno"):
                self.mimic_testo.setText("SuperMimic: exiting…")
            else:
                self.mimic_testo.setText(
                    f"SuperMimic: step <b>{msq['k'] + 1}/{msq['n']}</b> · {num_en(msq.get('rimasti_s'), '.0f', ' s')} left"
                    f" · {'clip stand_006' if msq.get('prog') == 'clip' else 'hold still'} · weight "
                    f"{p.get('alfa', 0) * 100:.0f}%")
            self.mimic_info.setText(f"<span style='color:{MUTED}'>max compute {num_en(msq.get('calcolo_max_ms'), '.1f', ' ms')}"
                                    f" · late steps {msq.get('ritardi', 0)} · max torque {num_en(msq.get('coppia_max'), '.1f', ' N m')}"
                                    f" · frame {msq.get('fotogramma', 0)}</span>")
        elif not self.attiva:
            if self.mimic_testo.text().startswith(("SuperMimic", "<span")):
                self.mimic_testo.setText("")
            if not s:
                self.mimic_info.setText("")
            elif mi.get("stato") != "pronta":
                self.mimic_info.setText(f"<span style='color:{MUTED}'>SuperMimic: "
                                        f"{mi.get('errore') or mi.get('stato', '—')}</span>")
            elif mi.get("blocco"):
                self.mimic_info.setText(f"<span style='color:{MUTED}'>Cannot start: {mi['blocco']}</span>")
            else:
                self.mimic_info.setText(f"<span style='color:{GREEN}'>Ready to start</span>")

        # 8 Dec: PACE
        pc = p.get("pace") or {}
        ps = pc.get("sessione")
        pronto_p = (bool(s) and armato and not self.attiva and pc.get("stato") == "pronta" and not pc.get("blocco")
                    and not p.get("errore"))
        self.b_pace_avvia.setEnabled(pronto_p); self.b_pace_dry.setEnabled(pronto_p)
        rip = pc.get("riprendi", 0)
        self.b_pace_avvia.setText(f"Resume (run {rip + 1}/{pc.get('n', 12)})" if 0 < rip < pc.get("n", 12)
                                  else "Start session")
        attesa = bool(ps) and ps.get("fase") == "pace_posiziona"
        self.b_pace_pronto.setEnabled(attesa)
        self.b_pace_salta.setEnabled(bool(ps) and ps.get("fase") in ("pace_posiziona", "pace_conto"))
        self.b_pace_fine.setEnabled(bool(ps) and ps.get("fase") != "pace_smorza")
        if ps:
            f_ = ps.get("fase")
            if f_ == "pace_posiziona":
                self.pace_testo.setText(f"<span style='color:{YELLOW}'><b>{ps.get('istruzione', '')}</b></span>")
            elif f_ == "pace_conto":
                self.pace_testo.setText(f"<span style='color:{YELLOW}'>Leg {ps.get('leg')} ({ps.get('set')} set) starts "
                                        f"in <b>{num_en(ps.get('conto_s'), '.0f', ' s')}</b>: step back</span>")
            elif f_ in ("pace_rampa", "pace_tieni"):
                self.pace_testo.setText(f"Leg {ps.get('leg')} ({ps.get('set')}): ramp to the centre pose…")
            elif f_ == "pace_play":
                self.pace_testo.setText(f"<span style='color:{RED}'>Leg {ps.get('leg')} ({ps.get('set')}) SWEEPING: "
                                        f"{num_en(ps.get('file_t'), '.0f', ' s')} / 30 s</span>")
            elif f_ == "pace_fine":
                self.pace_testo.setText(f"Leg {ps.get('leg')}: hold, then back to the homing pose")
            elif f_ == "pace_rientro":
                self.pace_testo.setText("Leg back to the homing pose…")
            elif f_ == "pace_smorza":
                self.pace_testo.setText(f"<span style='color:{YELLOW}'>Damping, then motors off</span>")
            if ps.get("dry"):
                self.pace_testo.setText(self.pace_testo.text() + " <span style='color:%s'>(DRY RUN)</span>" % MUTED)
        elif self.pace_testo.text():
            self.pace_testo.setText("")
        es = pc.get("esiti") or []
        if es:
            def riga_es(e):
                if e.get("result") != "completed":
                    return f"run {e.get('run')} {e.get('file', '')}: {e.get('result')}"
                col = GREEN if e.get("ok") else RED
                g = ", ".join(f"{j['joint'].replace('_joint', '')} {j['track_rms_deg']}°/{j['peak_torque_nm']} N m"
                              for j in e.get("joints", []))
                fl = (" · FLAGS: " + " | ".join(e["flags"])) if e.get("flags") else " · no flags"
                return (f"<span style='color:{col}'>run {e.get('run')} {e.get('file')}{' (dry)' if e.get('dry') else ''}"
                        f"</span>: trunk {e.get('tilt_deg')}°, {e.get('rows_per_s')} rows/s, rms/peak {g}{fl}")
            self.pace_esito.setText("<br>".join(riga_es(e) for e in es[-4:]))
        if not s:
            self.pace_info.setText("")
        elif pc.get("stato") != "pronta":
            self.pace_info.setText(f"<span style='color:{MUTED}'>PACE: {pc.get('errore') or pc.get('stato', '—')}</span>")
        elif not ps and pc.get("blocco"):
            self.pace_info.setText(f"<span style='color:{MUTED}'>Cannot start: {pc['blocco']}</span>")
        elif not ps:
            self.pace_info.setText(f"<span style='color:{GREEN}'>Ready to start</span>")
        else:
            self.pace_info.setText("")

        # prova automatica
        au = p.get("auto")
        self.b_auto.setEnabled(bool(s) and armato and not self.attiva and not p.get("blocco_appeso")
                               and not p.get("errore"))
        if fase == "conto" and not msq:
            self.auto_testo.setText(f"<span style='color:{YELLOW}'>Lift the robot: it starts in "
                                    f"<b>{p.get('conto_s', 0):.0f} s</b></span>")
        elif au:
            nomi_f = {"verso": "starting", "tutti_dopo": "one joint at a time", "fine_dopo": "all ±5°",
                      "finita": "<span style='color:%s'>PASSED</span> · returning" % GREEN,
                      "fallita": "<span style='color:%s'>STOPPED</span> · returning" % RED}
            self.auto_testo.setText(("Running: " if self.attiva else "Last test: ") + (nomi_f.get(au.get("fase"), au.get("fase", "")) if fase == "attiva"
                                                    or au.get("fase") in ("finita", "fallita") else (fase or "")))
        elif self.attiva and not au:
            self.auto_testo.setText("")
        es = (au or {}).get("esiti") or []
        if es:
            self.auto_esiti.setText(" · ".join(
                f"<span style='color:{GREEN if e[3] else RED}'>{e[0].replace('_joint', '')} {e[1]:+.1f}°"
                + ("" if len(e) < 5 or e[4] is None else f" ({e[4]:.1f} Nm)") + "</span>" for e in es)
                + (f"<br><span style='color:{MUTED}'>in brackets: friction from up and down holds</span>"
                   if any(len(e) > 4 and e[4] is not None for e in es) else ""))
        elif fase == "conto" and not msq:
            self.auto_esiti.setText("")

        if w and w.get("tipo") == "verso" and self.attiva:
            self.auto_testo.setText(f"Running: <b>{(w.get('giunto') or '').replace('_joint', '')}</b> "
                                    f"({w.get('fatti', 0)}/12) — {w.get('descrizione', '')}")
        elif w and self.attiva:
            self.auto_testo.setText("Running: all joints ±5°")

        # cursore e comando
        a_ok = self.attiva and fase == "attiva" and not w and not au and not sq and not p.get("appeso")
        for k, b in self.b_alfa.items():
            b.setEnabled(bool(a_ok))
            b.setChecked(abs(p.get("alfa_voluto", 0) - k) < 1e-6 and self.attiva)
        terra = self.attiva and not p.get("appeso") and not sq
        self.pallina.setEnabled(terra); self.ruota.setEnabled(terra)
        vx, vy, wz = self._comando()
        cm = p.get("comando") or [0, 0, 0]
        self.cmd_testo.setText(f"sending vx {num_en(vx, '.2f')} vy {num_en(vy, '.2f')} m/s, wz {num_en(wz, '.2f')} rad/s"
                               f" · the Pi uses ({', '.join(num_en(x, '.2f') for x in cm)})")


class MainWindow(QMainWindow):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.setWindowTitle("Astra")
        schermo = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1360, schermo.width() - 20), min(860, schermo.height() - 20))
        self.setMinimumSize(640, 420)
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(20, 14, 20, 18)
        lay.setSpacing(6)

        # --- intestazione sempre visibile
        head = QHBoxLayout()
        head.setSpacing(10)
        title = label("ASTRA")
        title.setStyleSheet("font-size:17px; font-weight:700; letter-spacing:3px;")
        head.addWidget(title)
        self.conn = Pill()
        head.addWidget(self.conn)
        self.evento = label("", "muted")
        head.addWidget(self.evento)
        head.addStretch()
        # ARM e STOP sono lo stesso pulsante: da armato diventa STOP (accucciamento e sola lettura)
        self.arm = QPushButton("ARM")
        self.arm.setObjectName("arm")
        self.arm.setCursor(Qt.PointingHandCursor)
        self.arm.setMinimumWidth(96)
        self.arm.clicked.connect(self.premi_arm)
        head.addWidget(self.arm)
        self.kill = QPushButton("TAGLIA")
        self.kill.setObjectName("kill")
        self.kill.setCursor(Qt.PointingHandCursor)
        self.kill.setToolTip("Toglie subito la coppia a tutti i motori: il robot cade")
        self.kill.clicked.connect(lambda: self.source.send("kill"))
        head.addWidget(self.kill)
        self.armato = False
        self.avviso = ""
        self.registra = False
        # Black box: clic = registra/ferma; freccia = Marker (anche con il tasto M)
        self.rec = QToolButton()
        self.rec.setObjectName("rec")
        self.rec.setText("●  Black box")
        self.rec.setCheckable(True)
        self.rec.setPopupMode(QToolButton.MenuButtonPopup)
        self.rec.setToolTip("Registra tutto, compresi i 60 s prima. Freccia: Marker (tasto M).")
        self.rec.clicked.connect(self.premi_rec)
        menu_bb = QMenu(self)
        self.azione_marker = menu_bb.addAction("Marker…   (M)", self.premi_marker)
        self.rec.setMenu(menu_bb)
        self.rec.setCursor(Qt.PointingHandCursor)
        head.addWidget(self.rec)
        QShortcut(QKeySequence("M"), self, activated=self.premi_marker)
        # menu con le azioni rare
        self.altro = QToolButton()
        self.altro.setText("⋯")
        self.altro.setPopupMode(QToolButton.InstantPopup)
        self.altro.setCursor(Qt.PointingHandCursor)
        menu_altro = QMenu(self)
        self.azione_spegni = menu_altro.addAction("⏻  Spegni il Pi", self.premi_spegni)
        self.altro.setMenu(menu_altro)
        head.addWidget(self.altro)
        lay.addLayout(head)

        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        self.status = StatusTab()

        scorri = QScrollArea()          # se la finestra e' piccola si scorre, non si taglia
        scorri.setWidgetResizable(True)
        scorri.setFrameShape(QFrame.NoFrame)
        scorri.setWidget(self.status)
        tabs.addTab(scorri, "Stato")
        self.corpo = CorpoTab(self.source)
        scorri3 = QScrollArea()
        scorri3.setWidgetResizable(True)
        scorri3.setFrameShape(QFrame.NoFrame)
        scorri3.setWidget(self.corpo)
        tabs.addTab(scorri3, "Corpo")
        self.cammina = CamminaTab(self.source)
        self.taratura = TaraturaTab(self.source, self.cammina)
        self.controllo = ControlloTab(self.source)
        self.dinamica = DinamicaTab(self.source, self.cammina)      # 30 nov
        self.policy = PolicyTab(self.source)                         # 6 dic
        for w, nome in ((self.cammina, "Cammina"), (self.dinamica, "Dinamica"), (self.policy, "Policy"),
                        (self.taratura, "Taratura"), (self.controllo, "Controllo")):
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setFrameShape(QFrame.NoFrame)
            sc.setWidget(w)
            tabs.addTab(sc, nome)
        lay.addWidget(tabs, 1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)   # 10 Hz
        self.refresh()

    def _mostra_allarme(self, al):
        """25 nov: reazione automatica del Pi (anomalia di un giunto, temperatura, encoder, taglio): finestra rossa
        che resta finche' non la chiudi. Non blocca la GUI (STOP e TAGLIA restano usabili)."""
        if not getattr(self, "_allarme_primo", False):
            if self.source.snapshot()[0] is None:
                return
            self._allarme_primo = True                 # primo stato dal Pi: un allarme di prima non si mostra
            self._allarme_visto = (al or {}).get("id")
            return
        if not al or al.get("id") == getattr(self, "_allarme_visto", None):
            return
        self._allarme_visto = al.get("id")
        titoli = {"accucciamento": "Il robot si e' seduto da solo", "taglio": "TAGLIO: coppia tolta a tutti",
                  "controllo encoder": "Controllo encoder fallito"}
        righe = [f"<b>{al.get('motivo', '')}</b>", f"<span style='color:{MUTED}'>alle {al.get('ora', '')}</span>"]
        giunti = al.get("giunti") or {}
        if giunti:
            righe.append("<br>Giunti fermati:")
            for m, motivo in giunti.items():
                righe.append(f"&nbsp;&nbsp;• <b>{m}</b> (gamba {int(m) // 10}, J{int(m) % 10}): {motivo}")
        if any(str(v).startswith("encoder") for v in giunti.values()) or al.get("tipo") == "controllo encoder":
            righe.append("<br>Encoder: controlla cavo e connettore del giunto. Per riarmare spegni e riaccendi i moteus.")
        righe.append("<br>Dati salvati nella black box.")
        box = QMessageBox(QMessageBox.Critical, titoli.get(al.get("tipo"), "Allarme"), "<br>".join(righe),
                          QMessageBox.Ok, self)
        box.setTextFormat(Qt.RichText)
        box.setWindowModality(Qt.NonModal)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.show()
        self._allarme_box = box

    def premi_spegni(self):
        risposta = QMessageBox.question(
            self, "Spegnere il Pi?",
            "Il Raspberry Pi si spegne in modo pulito (la black box in corso viene salvata).\n"
            "Aspetta circa 15 secondi prima di togliere la batteria.\n\nSpegnere?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if risposta == QMessageBox.Yes:
            self.source.send("shutdown")

    def premi_rec(self):
        # lo stato vero arriva dal Pi: il pulsante si riallinea al prossimo aggiornamento
        self.source.send("bb_stop" if self.registra else "bb_start")

    def premi_marker(self):
        if not self.source.snapshot()[1]:
            return
        testo, ok = QInputDialog.getText(self, "Marker", "Nota (es. \"salto 3\", \"rumore strano\"):")
        if ok:
            self.source.send("marker", text=testo)

    def premi_arm(self):
        if self.armato:
            self.source.send("stop")      # STOP: accucciamento e ritorno in sola lettura
            return
        testo = ("Da armato il Pi puo' comandare i motori.\n"
                 "Subito dopo l'ARM parte il controllo encoder: ogni giunto si muove di circa 1° e torna.\n"
                 "Poi, se la calibrazione è caricata, tutti i giunti vanno a 0° (homing) e restano tenuti.")
        if self.avviso:
            testo = f"ATTENZIONE: {self.avviso}.\n\n" + testo + "\n\nArmare comunque?"
        else:
            testo += "\n\nArmare?"
        risposta = QMessageBox.question(self, "Armare il robot?", testo,
                                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if risposta == QMessageBox.Yes:
            self.source.send("arm", force=bool(self.avviso))

    def refresh(self):
        s, collegato = self.source.snapshot()
        collegato = collegato and s is not None
        fase = s.get("phase", "lettura") if collegato else None
        self.armato = fase in ("armato", "accuccia")
        self.avviso = s.get("arm_warn", "") if collegato else ""
        fermo = (s.get("ciclo_fermo_s") or 0.0) if collegato else 0.0
        if not collegato:
            self.conn.set("NON CONNESSO", RED)
        elif fermo > 0.5:
            # il ciclo del Pi non gira: i motori non ricevono comandi (si frenano da soli),
            # STOP e TAGLIA non arrivano. Avviso esplicito una volta sola.
            self.conn.set(f"CICLO FERMO {fermo:.0f} s · TOGLI ALIMENTAZIONE", RED)
            if not getattr(self, "_avvisato_fermo", False):
                self._avvisato_fermo = True
                QMessageBox.critical(self, "Ciclo di controllo fermo",
                                     "Il ciclo di controllo sul Pi non gira: i motori non ricevono comandi "
                                     "(sono in timeout e si frenano da soli) e STOP / TAGLIA non arrivano.\n\n"
                                     "Togli alimentazione con il pulsante dell'AS200, poi riavvia il server.")
        elif fase == "accuccia":
            self.conn.set("ACCUCCIAMENTO", RED)
        elif fase == "armato" and s.get("micro_running"):
            self.conn.set("ARMATO · CONTROLLO ENCODER", YELLOW)
        elif fase == "armato" and s.get("home_running"):
            self.conn.set("ARMATO · HOMING", YELLOW)
        elif fase == "armato" and (s.get("policy") or {}).get("attiva"):
            self.conn.set("ARMATO · POLICY", RED)
        elif fase == "armato":
            self.conn.set("ARMATO", YELLOW)
        elif s.get("simulated"):
            self.conn.set("SOLO LETTURA · SIMULATO", GREEN)
        else:
            self.conn.set("SOLO LETTURA", GREEN)
        if collegato and fermo <= 0.5:
            self._avvisato_fermo = False
        self._mostra_allarme(s.get("allarme") if collegato else None)

        blocco = s.get("arm_block", "") if collegato else ""
        self.arm.setText("STOP" if self.armato else ("ARM ⚠" if self.avviso else "ARM"))
        self.arm.setEnabled(collegato and (self.armato or not blocco))
        self.arm.setToolTip("Accuccia il robot e torna in sola lettura" if self.armato else
                            (("Non si puo' armare: " + blocco) if blocco else self.avviso))
        if self.arm.property("armato") != self.armato:
            self.arm.setProperty("armato", self.armato)
            self.arm.style().unpolish(self.arm)
            self.arm.style().polish(self.arm)
        self.registra = bool(collegato and s.get("bb", {}).get("recording"))
        self.rec.setEnabled(collegato)
        self.azione_marker.setEnabled(collegato)
        self.rec.setChecked(self.registra)
        self.rec.setText("●  Registra…" if self.registra else "●  Black box")
        self.status.sys.set("Ultimo sul Mac", self.source.scaricati or "—")
        self.kill.setEnabled(self.armato)
        self.azione_spegni.setEnabled(bool(collegato and not self.armato))
        self.altro.setToolTip("Spegni il Pi: solo da disarmato" if self.armato else "")
        evento = s.get("event", "") if collegato else ""
        # si mostra solo quello che non e' gia' detto dall'etichetta di stato
        mostra = evento.startswith(("Accucciamento", "A riposo", "TAGLIO", "Arm rifiutato", "ARMATO (override",
                                    "Controllo encoder", "Homing", "Marker", "Black box", "Spegnimento", "Policy", "Wiggle")) \
            or "rifiutat" in evento or "fermato" in evento.lower()     # 20 nov: i rifiuti non si vedevano
        self.evento.setText(evento if mostra else "")
        self.evento.setToolTip(evento)
        rosso = evento.startswith("TAGLIO") or "FALLITO" in evento or "rifiutat" in evento
        self.evento.setStyleSheet(f"color:{RED};" if rosso else "")
        self.controllo.update_data(s if collegato else None)
        self.corpo.update_data(s if collegato else None)
        self.cammina.update_data(s if collegato else None)
        self.taratura.update_data(s if collegato else None)
        self.dinamica.update_data(s if collegato else None)
        self.policy.update_data(s if collegato else None)
        if s is not None:
            self.status.update_data(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="astra.local", help="indirizzo del Pi")
    ap.add_argument("--screenshot", help=argparse.SUPPRESS)
    ap.add_argument("--arm-test", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    threading.Thread(target=_thread_calibrazione, daemon=True).start()
    app = QApplication(sys.argv[:1])
    app.setStyleSheet(QSS)
    win = MainWindow(NetSource(args.host))
    win.show()
    if args.arm_test:
        QTimer.singleShot(1500, lambda: win.source.send("arm"))
    if args.screenshot:   # solo per generare l'anteprima
        QTimer.singleShot(3000, lambda: (win.grab().save(args.screenshot), app.quit()))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
