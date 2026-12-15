"""
Astra - server sul Raspberry Pi.

Parte in SOLA LETTURA: legge di continuo i 12 moteus tramite il pi3hat,
esegue i controlli di sicurezza, e manda lo stato alla GUI sul Mac (TCP,
una riga JSON per messaggio, 10 al secondo). In sola lettura non manda mai
niente ai motori.

La GUI puo' ARMARE. Oggi non esiste nessun controllo dei motori: da armato
i motori restano fermi. Qui c'e' solo la logica di sicurezza, pronta per
quando il controllo verra' aggiunto.

Reazioni di sicurezza da armato (claude/12):
  A. anomalia su UN moteus  -> quel moteus viene fermato, gli altri accucciano
  B. problema generale      -> accucciano tutti
  C. caso critico           -> stop secco a tutti (TAGLIO)
Accucciamento = i giunti attivi tornano alla posa di riposo, lenti e con
coppia limitata; arrivati, stop a tutti e ritorno in sola lettura.
Se il Pi stesso si blocca, ogni moteus va da solo in velocita' zero dopo
0,1 s senza comandi (configurazione dei moteus).

Black box (claude/05, claude/14): buffer circolare degli ultimi 60 s sempre
attivo; registrazione continua a comando; salvataggio automatico su fault,
reazione di sicurezza (A, B, C) o temperatura >= 75 °C (60 s prima + 10 s
dopo). I file .zip vanno in /data/blackbox sul Pi e la GUI li scarica da
sola sul Mac (HTTP in sola lettura, porta 5006).

Controllo encoder (micro-movimento): parte da solo a ogni ARM. Un giunto per
gamba alla volta si sposta di 1 grado (max 10 Nm) e
torna. Se un giunto non si muove almeno di 0,3 gradi o non torna: disarmo.

Uso sul Pi:      sudo ~/astra-venv/bin/python astra_server.py
Senza robot:     python3 astra_server.py --sim
"""

import argparse
import asyncio
import collections
import csv
import gc
import hashlib
import http.server
import io
import json
import math
import os
import queue
import random
import re
import shutil
import sys
import threading
import time
import zipfile

import astra_ik
try:                                     # 6 dic: Modalita' Policy (policy del gruppo, numpy)
    import astra_policy
except Exception as _e:                  # il server deve partire anche senza
    astra_policy = None
    print(f"Modalita' Policy non disponibile: {_e}", flush=True)

PORTA = 5005
PORTA_FILE = 5006           # HTTP in sola lettura per scaricare i file della black box
PERIODO_LOOP_S = 1 / 150.0   # 150 Hz (13 nov: a 400 Hz, cicli attaccati senza pausa, risposte perse in seduta).
                             # L'IK gira comunque a 100 Hz
COMPLETA_OGNI = 1            # moteus interrogati con la lettura completa a ogni ciclo (a rotazione)
IMU_HZ = 20.0                # IMU del pi3hat: chiamata separata, a tempo
CICLO_TIMEOUT_S = 0.03       # attesa massima delle risposte di un giro sul CAN (normale ~5 ms). Scaduta, si
                             # tengono le risposte arrivate: manca solo chi non ha risposto, non tutto il ciclo.
CICLO_TETTO_S = 0.08         # tetto del ciclo intero (attesa + annullamento)
# 16 nov: attesa da 20 a 30 ms, i giri in ritardo del Pi erano da 24-28 ms (risposte gia' arrivate)
# Storia: 0,05 s. 13 novembre: la libreria del pi3hat aspetta
                             # le risposte senza limite; una risposta persa ha bloccato il ciclo per sempre
                             # (moteus in timeout = frenati, robot sceso piano, STOP e TAGLIA senza effetto)
CICLO_FERMO_S = 0.3          # oltre: ciclo di controllo considerato fermo (ARM rifiutato, allarme nella GUI)
PI_TEMP_AVVISO, PI_TEMP_FAIL = 75.0, 82.0   # temperatura della CPU del Pi (rallenta da 80 gradi)
BB_HZ = 100.0                # righe al secondo nella black box (memoria: ~60 MB per 180 s)
PERIODO_INVIO_S = 0.1       # invio alla GUI a 10 Hz
FINESTRA_PERSE_S = 10.0     # finestra per il conteggio delle risposte perse
RILEGGI_CONFIG_S = 10.0     # riprova a leggere la configurazione se non e' riuscita
CONFIG_TIMEOUT_S = 4.0      # tempo massimo per leggere la configurazione di un moteus

# ---------------------------------------------------------- black box -----
BB_DIR = "/data/blackbox" if os.path.isdir("/data") else os.path.expanduser("~/astra_blackbox")
BB_PRIMA_S = 180.0          # secondi salvati prima di un evento (buffer circolare): copre alzata,
                            # minuti in piedi e seduta anche se lo STOP arriva dopo
BB_DOPO_S = 10.0            # secondi registrati dopo un evento automatico
BB_T_AUTO = 75.0            # temperatura che fa salvare in automatico
BB_AGGIORNA_S = 5.0         # ogni 5 s le righe nuove vanno nello zip della registrazione (la GUI lo riscarica)
BB_PRIMA_RUN_S = 10.0       # all'ARM la registrazione parte con solo gli ultimi 10 s (16 nov: scrivere i 180 s
                            # interi rubava il processore al ciclo: giri senza risposte e NO GO subito dopo l'ARM)
BB_LOTTO = 20               # righe scritte per volta, poi una pausa: il thread di scrittura non blocca il ciclo
                            # (2 dic: era 150 = ~40 ms di Python di fila)
BB_RUN_ARM = True           # registrazione automatica da ARM fino a BB_DOPO_S dopo il ritorno in sola lettura
BB_LOCK = threading.Lock()  # zip in scrittura / zip servito alla GUI
BB_STABILE = {}             # nome zip -> byte iniziali che non cambiano piu' (la GUI scarica solo il resto)
# 1 dic: ~90% dei giri lenti (20-41 ms, giro CAN lento) cade 40-170 ms dopo un salvataggio della black box. Durante
# spinta/caduta/impatto niente salvataggi e niente invio di file alla GUI: si rimandano a dopo (al massimo cosi').
BB_RINVIO_MAX_S = 2.0
# 2 dic (caduta in avanti nel trotto, 11:24:43): blocchi del ciclo di 45-77 ms quando la preparazione dei dati della
# black box (~140 ms di Python) e la preparazione dello stato per la GUI (salita a 60-66 ms) capitano insieme.
BB_CSV = [0.0]              # quando e' partita la preparazione dei dati della black box (0 = non in corso)
INVIO_BB_MAX_S = 0.35       # intanto lo stato alla GUI si salta, ma mai per piu' di cosi' dall'ultimo invio
BB_FRENATA = [False]        # aggiornato dal ciclo: True durante spinta/caduta/impatto

# ------------------------------------------------------- micro-movimento -----
MICRO_DELTA = 1.0 / 360.0   # giri: 1 grado all'uscita (2 gradi era troppo brusco, Matteo 12 novembre)
# Stessa ampiezza per tutti i giunti (Matteo, 12 novembre: niente differenze tra gambe,
# il carico del tavolo non e' la condizione normale). Eccezioni per singolo ID, se mai servissero:
MICRO_DELTA_GIUNTO = {}
MICRO_COPPIA_NM = 10.0
MICRO_VEL = 0.05            # giri/s (18 gradi/s)
MICRO_ACCEL = 0.5           # giri/s^2
MICRO_KP_SCALE = 1.0        # rigidita' piena (kp 2000, kd 45): con 0,25 a 2 gradi spingeva solo ~2,8 Nm
MICRO_KD_SCALE = 1.0
MICRO_FASE_MIN_S = 0.15     # andata e ritorno durano almeno questo...
MICRO_FASE_MAX_S = 0.8      # ...e al massimo questo
MICRO_FERMO_S = 0.12        # se il giunto non avanza per questo tempo, la fase finisce (attrito)
MICRO_AVANZA = 0.03 / 360.0 # giri: sotto questo spostamento il giunto "non avanza"
MICRO_PAUSA_S = 0.1
MICRO_MIN = 0.3 / 360.0     # giri: ogni giunto deve muoversi almeno di 0,3 gradi (encoder congelato = 0)
MICRO_TORNATO = 0.6 / 360.0 # e tornare entro 0,6 gradi dal punto di partenza
MICRO_DOPO_ARM = True       # parte da solo a ogni ARM (opzione a, deciso da Matteo il 12 novembre)
# Un giunto per gamba alla volta: prima i 4 joint 1, poi i 4 joint 2, poi i 4 joint 3.
MICRO_GRUPPI = [[10 * g + j for g in (1, 2, 3, 4)] for j in (1, 2, 3)]
# verso del passo: dentro la corsa permessa (joint 2 delle gambe sinistre lavora in negativo)
MICRO_VERSO = {22: -1, 32: -1}

# --------------------------------------------- prova del verso (temporanea) -----
# Serve una volta sola a costruire la tabella dei segni (claude/14, questione 4), poi si toglie.
# Un giunto alla volta si muove di VERSO_DELTA e resta li' finche' Matteo risponde Si/No.
VERSO_DELTA = 5.0 / 360.0   # giri: 5 gradi, abbastanza da vedere il verso
VERSO_VEL = 0.03            # giri/s (11 gradi/s)
VERSO_COPPIA_NM = 10.0
VERSO_ATTESA_MAX_S = 90.0   # senza risposta: il giunto torna e la prova si ferma
# Verso positivo segnato il 10 novembre (claude/10): ID -> (da dove si guarda, verso del positivo)
VERSO_ATTESO = {}
for _g in (1, 2, 3, 4):
    _dx = _g in (1, 4)
    VERSO_ATTESO[10 * _g + 1] = ("da davanti" if _g in (1, 2) else "da dietro", "antiorario")
    for _j in (2, 3):
        VERSO_ATTESO[10 * _g + _j] = ("dal lato destro" if _dx else "dal lato sinistro", "antiorario")
NOMI_GAMBE = {1: "anteriore destra", 2: "anteriore sinistra", 3: "posteriore sinistra", 4: "posteriore destra"}

# ------------------------------------------- controllo dei giunti (slider) -----
# Usabile SOLO dopo la prova del verso e l'allineamento degli zeri. La GUI manda la
# calibrazione (zeri e versi letti dai due file dei test); finche' non arriva completa e
# valida, il server rifiuta ogni comando ai giunti.
# Gradi del giunto = verso * (posizione - zero). Il positivo e' quello della tabella dei
# versi del 10 novembre: antiorario visto dal punto indicato in VERSO_ATTESO.
GIUNTO_VEL = {"fine": 3.0 / 360, "lento": 10.0 / 360, "normale": 25.0 / 360, "veloce": 60.0 / 360,
              "ik": 150.0 / 360}   # giri/s all'uscita ("ik": insegue la posa del corpo, gia' limitata)
GIUNTO_VEL_DEFAULT = "lento"
GIUNTO_ACCEL = 0.25          # giri/s^2 (90 gradi/s^2): parte e si ferma senza strappi
GIUNTO_COPPIA_NM = 10.0      # come il micro-movimento: basta per la gamba, non per fare danni
GIUNTO_MARGINE = 2.0         # gradi: il bersaglio resta cosi' lontano dai limiti dei moteus
GIUNTO_CORSA_J3 = (-5.0, 160.0)  # gradi del ginocchio dallo zero (tibia ripiegata): chiudere oltre 0 urta
                                 # la coscia; il verso viene da IK_SEGNO (da confermare con la prova della gamba)
GIUNTO_SALTO_MAX = 90.0      # gradi: bersagli piu' lontani di cosi' dalla posizione vengono rifiutati
GIUNTO_BLOCCO_ERR = 3.0      # gradi: se resta cosi' lontano dal bersaglio, fermo, con coppia al limite...
GIUNTO_BLOCCO_S = 1.0        # ...per questo tempo, il bersaglio diventa la posizione attuale
# Homing: dopo ARM e controllo encoder ok, tutti i giunti vanno a 0 gradi e restano tenuti
# (Matteo, 12 novembre). Solo con la calibrazione caricata.
HOME_DOPO_ARM = True
HOME_VEL = "lento"           # 10 gradi/s
HOME_TOLL = 1.5              # gradi: entro questa distanza da 0 il giunto e' "a casa"
HOME_TIMEOUT_S = 10.0
# ---------------------------------------------------- cinematica del corpo (IK) -----
# Scheda "Corpo" della GUI: altezza, spostamento e roll/pitch/yaw a piedi fermi.
# Angoli canonici (astra_ik) -> gradi del giunto (verso e zero dei due test):
#   gradi = SEGNO * (canonico - ZERO_CANONICO)
# Segni dedotti dalla geometria (+ = antiorario visto dal punto della tabella dei versi):
#   joint 1: + canonico = piede verso l'interno -> antiorario da davanti per la gamba 1, ecc.
#   joint 2: + canonico = ginocchio verso il basso (coscia orizzontale verso dietro = 0)
#   joint 3: + canonico = ginocchio che si apre
# DA CONFERMARE con Matteo prima di usarla (IK_MAPPA_CONFERMATA), insieme all'angolo del
# ginocchio con il joint 3 allo zero meccanico (IK_GINOCCHIO_A_ZERO).
IK_MAPPA_CONFERMATA = True    # confermata da Matteo il 13 novembre: prova di una gamba ok su tutte e 4
IK_GINOCCHIO_A_ZERO = 0.0     # gradi: ginocchio a zero meccanico = tibia ripiegata (come ik control.py)
IK_SEGNO = {11: 1, 21: -1, 31: 1, 41: -1,          # joint 1
            12: 1, 22: -1, 32: -1, 42: 1,          # joint 2 (destra +, sinistra -)
            13: -1, 23: 1, 33: 1, 43: -1}          # joint 3 (destra -, sinistra +)
IK_HZ = 100.0                # ricalcolo della cinematica (circa 0,6 ms sul Pi)
IK_VEL = {"h": 30.0, "tx": 30.0, "ty": 30.0, "roll": 10.0, "pitch": 10.0, "yaw": 10.0}  # per secondo
IK_CAMPO = {"h": (250.0, 450.0), "tx": (-120.0, 160.0), "ty": (-100.0, 100.0),
            "roll": (-45.0, 45.0), "pitch": (-45.0, 45.0), "yaw": (-45.0, 45.0)}
IK_GAMBA_VEL = 30.0          # mm/s del piede nella prova di una gamba
IK_GAMBA_CAMPO = {"x": (50.0, 350.0), "y": (100.0, 300.0), "z": (150.0, 450.0)}  # coordinate di ik control.py
IK_COPPIA_NM = 25.0          # coppia massima in modalita' corpo, alzata e seduta. 13 novembre: con 15 Nm
                             # l'alzata da terra si e' fermata subito dopo il contatto dei piedi (tutti e 4 i
                             # joint 3 a 15 Nm): con il ginocchio quasi chiuso la tibia e' orizzontale e il
                             # braccio e' il massimo (~250 mm). Minimo misurato del motore: 30 Nm
IK_TRANSIZIONE_S = 20.0      # tempo massimo per arrivare alla prima posa (a 10 gradi/s)
IK_TOLL = 1.5                # gradi: posa raggiunta
# Alzarsi da seduto: tutte le gambe insieme da (j1 0, j2 0, ginocchio 0) a (0, 45, 90) con
# ginocchio = 2 x j2: con coscia e tibia uguali il piede resta esattamente sotto l'anca e il
# corpo sale in verticale (altezza anca = 500 mm x sin j2). Non serve sapere a che altezza
# i piedi toccano terra.
ALZATI_FINE = (0.0, 45.0, 90.0)   # posa neutra, 353,6 mm
ALZATI_S = 1.5               # secondi per alzarsi (13 novembre: piu' e' lenta, piu' tempo i joint 3 passano
                             # a ginocchio chiuso, dove il braccio e' massimo e la coppia piu' alta)
SIEDITI_S = 2.0              # riferimento della velocita' di seduta (come prima: tratto veloce invariato)
# Atterraggio (13 nov, IMU: il corpo tocca terra tra s 0,16 e 0,31, a piena velocita' = botta).
# Sotto SIEDI_S_ATTERRA la discesa va a SIEDI_V_ATTERRA della velocita' piena, con frenata
# da SIEDI_S_FRENA. Durata totale ~2,7 s invece di 2.
SIEDI_S_FRENA, SIEDI_S_ATTERRA, SIEDI_V_ATTERRA = 0.44, 0.36, 0.4

# (La "Calibra posa" del 16 novembre e' stata tolta dopo l'uso: migliore 440/60, vedi claude/19.)

# Arrivo da sopra (16 novembre): l'attrito dei joint 3 (~2-2,5 Nm) da fermo regge in un verso o
# nell'altro. Arrivando dal basso servono 6-9 Nm, arrivando dall'alto ~4,4. L'alzata sale quindi
# ALZATA_SOPRA_MM oltre IN_PIEDI_H e poi scende piano fino alla posa in piedi.
ALZATA_SOPRA_MM = 15.0
ALZATA_DISCESA_MM_S = 15.0   # velocita' della discesa finale (1 s per 15 mm)
RIASSESTA_MAX_S = 5.0
# Trotto (19 novembre, schema di Matteo): una coppia diagonale vola in avanti con una cicloide, atterra,
# il corpo avanza di x con 4 piedi a terra, poi vola l'altra coppia (2x a regime) e cosi' via.
# x = 0: passo sul posto. Le coppie: A = gambe 1 e 3, B = gambe 2 e 4.
TROTTO_DEFAULT = {"x": 30.0, "tv": 0.30, "tp": 0.30, "h": 40.0, "s": 10.0, "sp": 5.0, "peso": True, "impara": True,
                  "av": 0.0, "dir": 0.0}
# "av" = avanzamento nel volo (21 nov, idea di Matteo): frazione dell'avanzamento x del corpo fatta DURANTE il volo,
# spinta dalle gambe a terra (0 = trotto a scatti di prima: volo fermo, poi corpo avanti a 4 piedi; 1 = trotto
# continuo, niente fase a 4 piedi). Il piede in volo atterra a x(1 - av/2) davanti al corpo, cosi' l'appoggio resta
# simmetrico (da +x(1-av/2) a -x(1-av/2)). Corpo nel volo con la stessa cicloide del piede (fermo agli estremi).
# Posa di marcia (20 nov, prove 19:46-20:06): a 420 mm con il corpo avanti 90 mm i J3 anteriori e posteriori si
# caricano uguali (baricentro sulla diagonale); a 400/60 il dietro arrivava a 25 Nm. Trotto, passo sul posto e prova
# dei metodi ci vanno da soli prima di partire e alla fine tornano alla posa di prima. Spinta 10 (+5 dietro).
POSA_MARCIA = {"h": 420.0, "tx": 65.0}
# 24 nov sera (dati 18:47): in trotto i J2 anteriori a 7,2 Nm medi, i posteriori a 2,0 (54 °C contro 41): il peso
# cade sulle zampe davanti. Corpo 15 mm piu' indietro (80 -> 65) in tutti i versi; tenere d'occhio i J3 posteriori
# (a 420/60 arrivavano a 25 Nm). Una posa sola per tutti i versi: nella Guida il corpo non si riassesta mai.
# Coppia imparata (20 nov): nel volo il J2 della gamba anteriore a terra arrivava a 18-21 Nm con ~3 gradi di errore
# (la coppia di peso divide il carico in parti uguali e gli da' solo ~2,5 Nm). A ogni volo il Pi misura l'errore medio
# dei giunti delle gambe a terra (parte centrale del volo) e al volo successivo della stessa coppia aggiunge
# IMPARA_GUADAGNO x kp x errore. Riparte da zero a ogni trotto; limite IMPARA_MAX per giunto.
IMPARA_GUADAGNO = 0.5
IMPARA_MAX = 12.0            # Nm
IMPARA_ZONA = 0.3 / 360.0    # giri: errori medi sotto 0,3 gradi non si correggono (l'attrito dei J3 tiene ~0,45
                             # gradi: senza zona morta la coppia crescerebbe solo per l'attrito)
KP_NM_GIRO = 2000.0          # servo.pid_position.kp della configurazione (Nm per giro all'uscita)
TROTTO_LIMITI = {"x": (0.0, 80.0), "tv": (0.15, 0.80), "tp": (0.0, 2.0), "h": (10.0, 60.0), "s": (0.0, 15.0),
                 "sp": (0.0, 10.0), "av": (0.0, 1.0),
                 "dir": (-0.10, 0.10)}
# "dir" = correzione della direzione (21 nov: il robot curva a destra, IMU ~1-2,5 gradi/s). Le gambe di destra (1, 4)
# fanno il passo (1 + dir) volte, quelle di sinistra (2, 3) (1 - dir): + curva a sinistra. Si applica scalando la
# posizione avanti-indietro dei piedi rispetto al corpo; cambia piano (TROTTO_DIR_VEL) per non dare scatti.
TROTTO_LATO = {1: 1.0, 4: 1.0, 2: -1.0, 3: -1.0}
# Verso del trotto (22 nov): tutta la logica del passo resta in una coordinata sola (u, b, rel); solo alla fine lo
# spostamento rel del piede rispetto al corpo va sull'asse scelto (x avanti, y sinistra). Indietro = avanti
# specchiato: stesse pose, stesse velocita' dei giunti. Il verso si sceglie alla partenza e non cambia durante il
# trotto (cambiarlo ruoterebbe di colpo gli spostamenti dei piedi). La correzione di direzione vale solo in avanti.
TROTTO_VERSI = {"avanti": (1.0, 0.0), "indietro": (-1.0, 0.0), "sinistra": (0.0, 1.0), "destra": (0.0, -1.0)}
TROTTO_VERSI_TESTO = {"avanti": "avanti", "indietro": "indietro", "sinistra": "a sinistra", "destra": "a destra"}
TROTTO_X_LATERALE = 50.0     # mm: passo massimo di lato (per ora; si allarga dopo le prove). In diagonale vale per
                             # la parte laterale del passo (x * 0,71 <= 50: passo fino a ~70 mm)
# Diagonali (23 nov): stesso schema, spostamento dei piedi a 45 gradi.
_DIAG = math.sqrt(0.5)
TROTTO_VERSI.update({"avanti_sinistra": (_DIAG, _DIAG), "avanti_destra": (_DIAG, -_DIAG),
                     "indietro_sinistra": (-_DIAG, _DIAG), "indietro_destra": (-_DIAG, -_DIAG)})
TROTTO_VERSI_TESTO.update({"avanti_sinistra": "avanti a sinistra", "avanti_destra": "avanti a destra",
                           "indietro_sinistra": "indietro a sinistra", "indietro_destra": "indietro a destra"})
# Posa di marcia per verso (23 nov, prove 12:48): all'indietro con 420/80 i J2 anteriori portavano +40-65% rispetto
# ad avanti; da 90 a 80 erano scesi dell'8%: all'indietro il corpo sta meno avanti.
POSA_MARCIA_VERSO = {}       # 24 nov sera: una posa sola (POSA_MARCIA) per tutti i versi
# (23 nov 13:33: a 420/60 il J3 posteriore destro arrivava a 24,5-25,1 Nm; a 420/80 erano carichi i J2 anteriori: 70)


def verso_vettore(verso):
    """(avanti, sinistra) del verso: un nome (avanti, indietro, ...) oppure "a<gradi>" del controllo a pallina
    (0 = avanti, 90 = sinistra). None se non valido."""
    if verso in TROTTO_VERSI:
        return TROTTO_VERSI[verso]
    if verso in CURVA_VERSI:
        return (CURVA_VERSI[verso], 0.0)
    m = re.fullmatch(r"a(-?\d{1,3}(?:\.\d+)?)", str(verso))
    if not m or not -360.0 <= float(m.group(1)) <= 360.0:
        return None
    a = math.radians(float(m.group(1)))
    return (math.cos(a), math.sin(a))


# Rotazione sul posto (24 nov, idea di Matteo: ogni piede fa il passo sulla tangente al suo cerchio). Il passo x e'
# in GRADI per blocco (volo + pausa); i piedi si spostano su archi esatti attorno al centro del corpo (con la posa di
# marcia 420/80 i piedi anteriori stanno a ~290 mm dal centro, i posteriori a ~410). +1 = antiorario (sinistra).
TROTTO_ROTAZIONI = {"ruota_sinistra": 1.0, "ruota_destra": -1.0}
TROTTO_VERSI_TESTO.update({"ruota_sinistra": "gira a sinistra", "ruota_destra": "gira a destra"})
TROTTO_ROT_MAX = 10.0        # gradi per passo, al massimo (24 nov sera: da 8 a 10, ~30 gradi/s; i piedi posteriori
                             # fanno archi di ~70 mm, come il passo in avanti)
ROT_ANTICIPO = 1.0           # "gira di" senza trotto continuo: si ferma quando manca ~1 passo
# "Gira di" nel trotto continuo (24 nov sera, dati 18:47: si fermava a 81-83° e la chiusura aggiungeva 3-15°, finale
# 86-97°): a ogni blocco il Pi simula la fermata (rallentamento + chiusura) e sceglie se fermarsi ora, fare un altro
# blocco intero o un ultimo blocco piu' corto, in modo che girato (IMU) + resto della fermata = angolo voluto.

# Camminata in curva (24 nov sera, pallina "curva" della Guida): il corpo va avanti (o indietro) su un arco; i piedi
# ruotano attorno al centro di curvatura (a sinistra se curva > 0). Curvatura in 1/mm, al massimo 1/CURVA_R_MIN.
CURVA_VERSI = {"curva_avanti": 1.0, "curva_indietro": -1.0}
TROTTO_VERSI_TESTO.update({"curva_avanti": "avanti in curva", "curva_indietro": "indietro in curva"})
CURVA_R_MIN = 400.0          # mm: raggio piu' stretto (pallina tutta di lato). 25 nov: da 600 a 400
CURVA_VEL = 1.0 / CURVA_R_MIN / 1.5   # 1/mm al secondo: da dritto a tutta curva in 1,5 s (i piedi a terra non scattano)
CURVA_PASSO_RID = 1.0 - 45.0 / 55.0   # 25 nov: a tutta curva il passo cala da solo (55 -> 45 mm), i giunti esterni
                                      # altrimenti vanno troppo veloci; dritto resta quello voluto
ROT_RALLENTA_DEG = 25.0      # 25 nov: "gira di" a passi calanti: sotto ~25 gradi dall'arrivo il passo cala...
ROT_X_MIN = 3.0              # ...fino a 3 gradi (piu' lento = la fermata e il ritardo dell'IMU contano meno)

# ------------------------------------------------ config di prova e dinamica (25 nov) -----
# Il moteus moltiplica kp e kd della config per kp_scale e kd_scale, e kd_scale non puo' superare kp_scale
# (documentazione mjbots, registro 0x024). Quindi kd/kp effettivo <= kd/kp della config (45/2000). Per profili
# morbidi e smorzati (kp 500, kd 60) serve un kd di config piu' alto: e' solo un tetto. Nei comandi kd_scale vale
# "frazione di KD_RIF" e il Pi lo converte col kd di config letto da ogni moteus: con 45 tutto resta identico.
KD_RIF = 45.0                # Nm/(giro/s): kd di riferimento (config del 10 nov)
KP_RIF = 2000.0              # Nm/giro
KD_PROVA_CFG = 240.0         # kd di config nelle prove (tetto: kp 500 con kd 60 -> 60 * 2000 / 500 = 240)
POT_PROVA_W = 900.0          # max_power_W nelle prove e nella modalita' dinamica (r4.11: 900 W fino a 30 V)
# 25 nov sera: config "atterraggio" sempre attiva (niente piu' pulsanti a inizio taratura): kd di config 240 su tutti
# (i movimenti di sempre restano identici: kd_scale si converte) e 900 W sui J3. Si scrive da sola in sola lettura
# (all'avvio, dopo una prova, quando un moteus torna dopo essere sparito). False = come prima (45 e 500 W).
CONF_AUTO = True
CONF_PROVA_NOMI = {"servo.pid_position.kd": (45.0, 300.0), "servo.max_power_W": (500.0, 900.0)}
# Le modifiche si scrivono solo in sola lettura (conf set, senza conf write: tornano anche spegnendo) e tornano da
# sole ai valori di riferimento quando, dopo averle usate da armato, si torna in sola lettura.
# 30 nov: scheda Dinamica della GUI. Posture per salto e atterraggio: "provata" = quella di tutte le prove di
# atterraggio (tx 65), "bilanciata" = peso uguale davanti e dietro (taratura del peso del 30/11: tx 55).
POSTURE_DINAMICA = {"provata": 65.0, "bilanciata": 55.0}
# Corri: trotto veloce dritto in avanti (direzione con l'IMU), solo con la modalita' dinamica, finche' la GUI tiene
# premuto (segnale "corri_tieni" ogni 0,2 s; senza per CORRI_TIENI_S si ferma). Livelli sbloccati a salire: il
# successivo solo dopo una corsa finita senza emergenze con almeno CORRI_PASSI_OK passi. Rampa in partenza e in
# frenata (TROTTO_DV_BLOCCO per passo). Livello: passo mm, volo s.
CORRI_LIVELLI = {1: (80.0, 0.22), 2: (100.0, 0.22), 3: (110.0, 0.20), 4: (120.0, 0.18)}
CORRI_BASE = {"tp": 0.03, "h": 30.0, "s": 13.0, "sp": 0.0, "av": 1.0, "dir": 0.0, "peso": True, "impara": True,
              "comp": False, "imu": True, "marcia": True}
CORRI_TIENI_S = 0.5
CORRI_PASSI_OK = 8
CORRI_ERR_OK = 4.5           # gradi: errore massimo dei giunti per sbloccare il livello successivo (trotto: 2,5-4,4)
CORRI_T_OK = 55.0            # °C: sopra, la corsa non sblocca il livello successivo
DINAMICA_ABILITATA = True    # modalita' dinamica: si sblocca qui (poi conferma nella GUI). 30 nov: sbloccata (Matteo).
DIN_TROTTO_VEL, DIN_TROTTO_ACCEL = 2.5, 75.0   # giri/s, giri/s^2 nel controllo preventivo (normale 1,0 e 30)
DIN_SALTO_VEL = 1000.0       # gradi/s nel controllo dei bersagli saltati (normale TROTTO_SALTO_VEL)
DIN_X_MAX = 120.0            # mm: passo massimo (normale 80)
VEL_MAX_ENCODER_DIN = 5.0    # giri/s: controllo dei salti dell'encoder in dinamica, caduta e coppia-velocita'
IMU_HZ_VELOCE = 200.0        # IMU in dinamica e nel test di caduta (in pratica a ogni ciclo)
# Prove sul J3 di una gamba (robot seduto dopo ARM, la tibia gira libera)
PROFILI_ATTERRA = {"A": (2000.0, 45.0), "B": (2000.0, 80.0), "C": (1000.0, 80.0), "D": (500.0, 60.0),
                   "E": (2000.0, 80.0), "F": (2000.0, 80.0), "G": (500.0, 60.0),
                   "H": (500.0, 30.0), "I": (500.0, 15.0)}  # kp, kd
PROFILI_PROVA_KD = ("A", "B", "C", "D")
# 25 nov: atterraggio attivo (E, F): dal contatto il corpo scende di tanti mm frenando (a = v0^2 / 2s), guadagni di B
CADUTA_ATTIVO = {"E": 40.0, "F": 80.0}
PROFILI_NOMI = {"A": "rigido, kp 2000 kd 45", "B": "rigido smorzato, kp 2000 kd 80", "C": "medio, kp 1000 kd 80",
                "D": "morbido, kp 500 kd 60", "E": "attivo: scende 40 mm frenando", "F": "attivo: scende 80 mm frenando",
                "G": "attivo morbido: frena ~1,5 g su una corsa scelta dalla velocita'",
                "H": "come G con kd 30 (meno freno nel colpo)",
                "I": "come G con kd 15 (ancora meno freno: attenzione al ronzio dopo)"}
# Serie guidata (25 nov, dopo le 37 cadute libere: A, B, C fino a ~11 cm tutti senza fondo corsa, B il migliore)
# 25 nov sera: la prima serie e' arrivata solo a 3-8 cm veri; D il migliore, E/F peggio (guadagni di B: il colpo
# arriva prima della discesa). Ora per altezza crescente: B e D di confronto, G (attivo morbido) fino a 20 cm.
# 25 nov, 15:00: G il migliore (J3 29 / 41 / 53 Nm a 7 / 12 / 15,5 cm veri). Il picco arriva ~30 ms dopo il contatto
# con errore di posizione di 1-2 gradi: e' il kd che frena le gambe che cedono piu' in fretta della discesa comandata.
# Ora G contro H (kd 30), partenza a 440 mm (corsa fino a 100 mm).
# 25 nov 15:16: H (kd 30) -25% di J3 rispetto a G, nessun ronzio. Ora H contro I (kd 15), stesse altezze.
# 25 nov 15:40: H il migliore (I scende oltre il fondo e trema). Ora solo H, piu' in alto, corsa fino a 140 mm.
SERIE_CADUTA = [("H", 20), ("H", 25), ("H", 30), ("H", 35)]
# (profilo, cm ai piedi). Sopra ~14 cm la corsa (100 mm) e' piena: frena piu' forte. Al limite (J3 > 55 Nm, > 10 g,
# fondo corsa, vibra) le altezze piu' alte di quel profilo si saltano da sole.
CADUTA_H_PARTENZA = 440.0    # mm: altezza del corpo nella serie (prima la posa di marcia, 420)
CADUTA_ATTIVI_MORBIDI = ("G", "H", "I")
# Atterraggio dimostrativo (pulsante nella scheda Corpo): il robot va nella posa di partenza e atterra ogni volta con il
# profilo migliore trovato finora, finche' non si ripreme. Ogni volta che troviamo di meglio si aggiorna qui.
# 25 nov 15:05: H (J3 26 / 33 / 33 Nm a 10 / 13 / 14 cm veri, contro 40 / 42 di G; nessun ronzio dopo).
CADUTA_MIGLIORE = "H"
# 27 nov: salto. Dalla posa a 440 mm si abbassa piano a SALTO_H_BASSO, poi spinta a accelerazione costante fino a
# SALTO_H_STACCO con la velocita' di stacco sqrt(2 g h), coppia piena (70 A) e coppia del peso x (g + a) / g; in volo
# gambe a 440 con i guadagni di H; all'impatto l'atterraggio H di sempre. Altezze a salire: la prima 5 cm, poi al
# massimo +5 cm oltre l'ultimo salto riuscito, fino a SALTO_MAX_CM (da alzare dopo le prove).
SALTO_H_BASSO = 320.0        # mm: corpo all'inizio della spinta
SALTO_H_STACCO = 420.0       # mm: fine della spinta (sotto i 440 dell'atterraggio: in volo le gambe si allungano)
SALTO_PRIMO_CM = 5
SALTO_PASSO_CM = 5
SALTO_MAX_CM = 20
SALTO_FF_MAX = 30.0          # Nm per giunto: tetto della coppia del peso in spinta
SALTO_GIUNTO_MAX = 18.0      # rad/s: un giunto che allo stacco dovrebbe girare piu' veloce = salto rifiutato
SALTO_VOLO_IGNORA_S = 0.04   # s dopo lo stacco senza cercare il contatto (gambe che si scaricano)
SALTO_PAUSA_S = 0.3          # s fermo in basso prima della spinta
CADUTA_DEMO_MAX_MM = 220.0   # 25 nov notte: pulsante Atterraggio per cadute fino a ~20 cm; oltre, avviso
# G: guadagni di D; al contatto i giunti seguono la discesa del corpo alla velocita' d'impatto (niente freno del kd
# contro il colpo) e la frenano a decelerazione costante su una corsa = v0^2 / 2a (a = CADUTA_G_DECEL, corsa tra i
# limiti, a ricalcolata se la corsa e' al limite); coppia in avanti = peso x (g + a) / g dallo Jacobiano. Dopo 1,5 s
# resta giu' mentre i guadagni tornano normali, poi risale piano.
CADUTA_G_DECEL = 15.0        # m/s^2 voluti (~1,5 g oltre il peso)
CADUTA_G_CORSA = (90.0, 140.0)  # mm: corsa minima e massima (25 nov 15:40: era 100). 27 nov: minima 90 (era 30):
#   da 8 cm la frenata durava 50 mm a ~1,5 g e si sentiva dura; con 90 mm ~0,9 g. Sopra ~15 cm non cambia nulla
CADUTA_G_H_MIN = 300.0       # mm: il corpo non scende sotto (era 340; fondo corsa a 290)
CADUTA_G_FF_MAX = 28.0       # Nm per giunto: tetto della coppia in avanti (era 20: a 35 cm servono ~23 Nm)
CADUTA_J3_STOP, CADUTA_G_STOP = 45.0, 10.0   # oltre (o fondo corsa): le altezze piu' alte di quel profilo si saltano
CADUTA_J1_STOP = 45.0        # 25 nov: anche J1 (anca laterale) al limite: 36 A / 29 Nm a 20 cm con H
# 25 nov 15:40: tetto 45 Nm per J3 e J1 (picco utile del motore ~35-45 Nm: oltre satura; cinghia supposta ok)
CADUTA_T_MAX = 50.0          # gradi C: sopra, il moteus comincia a togliere corrente (margine 25 sotto i 75 del
                             # fault). Cadute e atterraggi si fanno solo con tutti i giunti sotto: coppia piena
CADUTA_V_MAX, CADUTA_V_DEFAULT = 3300.0, 1200.0   # mm/s: velocita' d'impatto (dal tempo di caduta libera) per l'attivo
PJ3_KD_TENUTA_S = 3.0        # secondi di tenuta per profilo
PJ3_KD_RONZIO = (40.0, 3.0)  # gradi/s e Nm (scarto quadratico): oltre, il profilo ronza -> prova fermata
PJ3_KD_PASSO = 10.0          # gradi: scalino dei movimenti
PJ3_CV_VEL = (3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0)   # rad/s di picco, una corsa per valore
PJ3_CV_ARCO = 90.0           # gradi di arco (meta' accelera, meta' frena), verso scelto nella GUI
PJ3_CV_ANTEPRIMA = 30.0 / 360.0   # giri/s: prima un giro lento sull'arco, per vedere che e' libero
PJ3_CV_T_MAX = 55.0          # gradi C: sopra, la serie si ferma
# Test di caduta: robot in piedi nella posa di marcia, lo sollevi a mano e lo lasci
CADUTA_SOSPESO_NM = 4.0      # J3 sotto questa coppia per CADUTA_SOSPESO_S = gambe nel vuoto
CADUTA_SOSPESO_S = 0.3
CADUTA_LIBERA = 6.0          # m/s^2: l'IMU del pi3hat toglie la gravita' (a riposo ~0,3): in caduta libera legge ~9,8
CADUTA_LIBERA_S = 0.02
CADUTA_IMPATTO_NM = 8.0      # un J3 oltre questa coppia dopo la caduta = contatto
CADUTA_REGISTRA_S = 1.5      # dati dopo il contatto
CADUTA_RITORNO_S = 0.6       # rampa dei guadagni dal profilo a quelli normali
CADUTA_FONDO_MM = 290.0      # corpo sotto questa altezza = fondo corsa (era 330, con la corsa fino a 340)
CADUTA_BASSA = 0.75          # caduta vera sotto questa frazione dell'altezza voluta: non conta, si rifa'
CADUTA_TREMOLIO_DEG = 0.5    # J3 che oscilla piu' di cosi' (scarto, 0,3-1,5 s dopo l'impatto) = "vibra"
# Taratura del peso per zampa: il corpo scorre avanti e indietro, il Pi misura le coppie e ricava le forze ai piedi
PESO_TX = (-40.0, -20.0, 0.0, 20.0, 40.0, 60.0, 80.0)
PESO_ASSESTA_S, PESO_MEDIA_S = 1.0, 1.0
TARATURE_FILE = os.path.join(os.path.dirname(BB_DIR), "tarature.json")
# 27 nov: copia sul Pi dell'ultima calibrazione accettata (zeri e versi dalla GUI del Mac). All'avvio il server la
# ricarica, cosi' si puo' armare anche dall'app del telefono senza aver aperto la GUI. La GUI la rimanda comunque a
# ogni collegamento (vale l'ultima).
CAL_FILE = os.path.join(os.path.dirname(BB_DIR), "calibrazione_giunti.json")


def verso_valido(verso):
    return verso in TROTTO_ROTAZIONI or verso in CURVA_VERSI or verso_vettore(verso) is not None


def curva_rid(verso, curva):
    """Fattore del passo in curva: 1 dritto, 45/55 a tutta curva (raggio CURVA_R_MIN)."""
    if verso not in CURVA_VERSI or not curva:
        return 1.0
    return 1.0 - CURVA_PASSO_RID * min(1.0, abs(curva) * CURVA_R_MIN)


def verso_gira(verso):
    """Versi in cui il robot gira apposta (rotazione, curva): niente tenuta di direzione con l'IMU."""
    return verso in TROTTO_ROTAZIONI or verso in CURVA_VERSI


def spostamento_piede(verso, g, d, base, curva=0.0):
    """(dx, dy) del piede g rispetto alla posizione neutra per uno spostamento d rispetto al corpo: mm lungo il
    verso, oppure gradi di rotazione attorno al centro del corpo per i versi di rotazione. In curva: rotazione
    attorno al centro di curvatura (0, 1/curva) di un angolo d * curva (verso indietro: -d * curva)."""
    if verso in CURVA_VERSI:
        sv = CURVA_VERSI[verso]
        if abs(curva) < 1e-7:
            return sv * d, 0.0
        f = astra_ik.piede_neutro(g)
        qx, qy = f[0] - base.get("tx", 0.0), f[1] - base.get("ty", 0.0) - 1.0 / curva
        a = sv * d * curva
        ca, sa = math.cos(a), math.sin(a)
        return qx * ca - qy * sa - qx, qx * sa + qy * ca - qy
    segno = TROTTO_ROTAZIONI.get(verso)
    if segno is None:
        ex, ey = verso_vettore(verso) or (1.0, 0.0)
        return d * ex, d * ey
    f = astra_ik.piede_neutro(g)
    rx, ry = f[0] - base.get("tx", 0.0), f[1] - base.get("ty", 0.0)
    a = math.radians(segno * d)
    ca, sa = math.cos(a), math.sin(a)
    return rx * ca - ry * sa - rx, rx * sa + ry * ca - ry


def verso_testo(verso):
    return TROTTO_VERSI_TESTO.get(verso) or f"a {float(str(verso)[1:]):.0f}°"


def posa_marcia(verso):
    if verso in POSA_MARCIA_VERSO:
        return POSA_MARCIA_VERSO[verso]
    v = verso_vettore(verso)
    return POSA_MARCIA_VERSO["indietro"] if v and v[0] < -0.5 else POSA_MARCIA
# Direzione con l'IMU (23 nov). Lo yaw del pi3hat cresce quando il robot gira a destra (dati 20-23 nov: con dir 0
# +0,39 gradi/s, il robot curva a destra; con dir +10% -0,12). La correzione k fa il passo (1 + k*w) volte, con w per
# gamba dal verso: k > 0 gira a sinistra in tutti i versi. w = (avanti_g * ey - sinistra_g * ex), normalizzato a 1.
# Bersaglio = yaw alla partenza del trotto. PI con anti-windup; k limitato a quello che passa il controllo delle pose.
# Sicurezze: IMU senza dati per 1 s, errore oltre 20 gradi, o correzione al massimo con errore oltre 10 gradi per 3 s
# (la correzione non basta o gira al contrario) -> correzione IMU spenta, il trotto continua come senza.
TROTTO_POS = {1: (1.0, -1.0), 2: (1.0, 1.0), 3: (-1.0, 1.0), 4: (-1.0, -1.0)}   # (avanti, sinistra): solo il segno
# 24 nov (black box 23/11 14:12): in marcia il robot ondeggiava di 5-8 gradi picco-picco con periodo ~3 s. La
# correzione fa girare il robot molto piu' di quanto stimato (~40 gradi/s per unita' di k, non 5) e cambiava solo del
# 10%/s: arrivava tardi e sbandava. Ora guadagni piu' bassi e correzione che cambia in fretta (modello con ritardo
# 0,3-0,9 s: oscillazione da 4-30 a 0,4-3 gradi).
IMU_DIR_KP = 0.02            # per grado di errore
IMU_DIR_KI = 0.002           # per grado e per secondo
IMU_DIR_VEL = 0.5            # per secondo: quanto in fretta cambia la correzione con l'IMU (a mano resta TROTTO_DIR_VEL)
IMU_DIR_MAX = 0.15           # correzione massima (se le pose la permettono, se no 0,10 o 0,05)
IMU_DIR_SPEGNI_DEG = 20.0
IMU_DIR_SATURA_DEG, IMU_DIR_SATURA_S = 10.0, 3.0
IMU_DIR_FERMA_S = 1.0        # yaw che non cambia per 1 s: IMU ferma


# Solo simulatore: yaw finto che deriva e risponde alla correzione (circa 5 gradi/s per unita' di k, dai dati)
SIM_CADUTA = {"attivo": False, "stato": "terra", "t": None, "h": 0.05}   # simulatore: test di caduta finto
SIM_YAW = {"deriva": 0.0, "guad": 5.0, "segno": 1.0, "k": 0.0, "yaw": 12.0, "t": None, "ferma": False, "giro": 0.0}


def trotto_pesi_giro(verso):
    if verso_gira(verso):
        return {g: 0.0 for g in TROTTO_POS}        # girando, la tenuta di direzione non c'e'
    ex, ey = verso_vettore(verso)
    w = {g: px * ey - py * ex for g, (px, py) in TROTTO_POS.items()}
    m = max(abs(v) for v in w.values()) or 1.0
    return {g: v / m for g, v in w.items()}
# Rampa del trotto continuo (21 nov sera, Matteo: con x 60 e volo 0,23 s, ~210 mm/s, alla fermata il robot si ribalta in
# avanti; frenava da tutta velocita' in 0,3 s). La velocita' del corpo cambia al massimo di TROTTO_DV_BLOCCO per blocco
# (volo + pausa), sia in partenza sia quando si ferma: a 210 mm/s rallenta in 3 passi, poi frena da <= 80 mm/s.
TROTTO_DV_BLOCCO = 80.0                               # mm/s: rallentamento massimo per blocco (fermata)
TROTTO_DV_SU = float("inf")                           # mm/s per blocco in partenza: nessun limite (21 nov sera, Matteo:
                                                      # partenza esplosiva, a tutta velocita' gia' nel primo volo, come
                                                      # prima della rampa; la rampa resta solo in fermata)     # +1 destra, -1 sinistra
TROTTO_DIR_VEL = 0.10                                 # per secondo
# "sp" = spinta in piu' delle gambe posteriori (20 nov sera, prove 19:30-19:41): la spinta aiuta ma il robot arretra
# ancora; il dietro cede di piu' (baricentro indietro: batteria dietro a destra). Il J3 posteriore arriva gia' a
# 25 Nm (tetto) con spinta 14: la spinta in piu' dietro puo' saturare.
# "s" = spinta delle gambe a terra (20 nov, black box 18:27): durante il volo di una coppia le due gambe a terra
# portano il doppio e si accorciano di ~9 mm in piu' (giunti indietro di 2-2,5 gradi). Il corpo scende, il piede
# in volo tocca terra 10-15 mm prima del previsto e il J3 lo rialza di colpo: picchi di 20-24 Nm (tetto 25).
# Rimedio: mentre una coppia vola, il comando dei piedi a terra scende di s mm (le gambe si allungano), con
# rampe dolci all'inizio e alla fine del volo.
# 20 nov sera (black box 18:39): con rampe del 15% la spinta entrava in ~45 ms al distacco e alzava il corpo di
# ~5 mm di colpo (J3 a terra 20-24 Nm), poi il corpo scendeva di nuovo durante il volo. Rampe piu' lente:
TROTTO_SPINTA_SU, TROTTO_SPINTA_GIU = 0.40, 0.25     # frazione del volo in cui la spinta sale / scende
# Metodi di comando nel trotto (prova "Metodo di comando", 20 nov). Nella black box del passo sul posto il ginocchio
# in volo andava a scatti (velocita' 71, -13, 158 gradi/s con il comando liscio a 57, 109, 131): la posa si calcola
# a 100 Hz, i comandi partono a ~132 Hz, quindi un comando su quattro ripete il bersaglio vecchio; il moteus lo
# insegue con 30 giri/s^2 e ronza. Per metodo: (scalini, limite di velocita', limite di accelerazione).
#   scalini False: a ogni ciclo il bersaglio avanza di velocita' x tempo dall'ultimo calcolo (max 20 ms).
#   limite negativo: nessun limite nel moteus (registri 0x028/0x029: NaN = default della configurazione
#   4 giri/s e 2 giri/s^2, negativo = nessun limite; il moteus fa avanzare da solo il bersaglio alla velocita'
#   comandata). Modo consigliato da mjbots per traiettorie mandate di continuo.
METODI = {"A": (True, 1.0, 30.0), "B": (False, 1.0, 30.0), "C": (False, -1.0, -1.0), "D": (False, 1.0, 15.0)}
METODI_NOMI = {"A": "come prima (a scalini)", "B": "senza scalini", "C": "senza scalini, senza limiti",
               "D": "senza scalini, 15 giri/s²"}   # D: la cicloide di partenza chiede ~9,6 giri/s^2
METODO_TROTTO = "C"          # scelto il 20 nov dalla prova (black box 18:55): scatti 15 °/s contro 38 di A,
                             # J3 in volo 13,8 Nm contro 21,2, J3 a terra 18,1 contro 23,4
# Controllo dei salti (20 nov): col metodo C il moteus non filtra i bersagli. Se in un ciclo il bersaglio di un giunto
# si sposta piu' di TROTTO_SALTO_BASE + TROTTO_SALTO_VEL x tempo dal comando prima, il Pi non lo manda (tiene il
# precedente) e scatta l'emergenza del trotto. Il volo piu' veloce permesso chiede 288 °/s (~2,2° a 7,5 ms).
TROTTO_SALTO_BASE, TROTTO_SALTO_VEL = 2.0, 400.0     # gradi, gradi/s
# Coppia di peso sulle gambe a terra (20 nov sera, black box 19:11): nel volo le due gambe a terra portano il doppio;
# col solo controllo in posizione i giunti restano indietro di 2-3 gradi (kp ~5,5 Nm/grado) e il piede posteriore
# va avanti di 15-22 mm rispetto al corpo: il corpo arretra a ogni volo (avanzato 146 mm su 268 comandati).
# Rimedio: nel volo il Pi manda alle gambe a terra la coppia per il quarto di peso in piu' (tau = J^T f, f verticale),
# con le rampe della spinta. Massa stimata (da pesare). Coppia limitata a TROTTO_PESO_MAX per giunto.
# Controllo coi dati del 19:11 (coppia in piu' misurata nel volo -> calcolata): J3 4,5-6,6 -> 4,8 Nm; J1 3,9-4,4 ->
# 6,3 (l'attrito laterale dei piedi aiuta); J2 0,3-7,5 -> 2,5 (forze avanti-indietro tra i piedi, non nel modello).
TROTTO_MASSA = 17.0          # kg
TROTTO_PESO_MAX = 10.0       # Nm per giunto
METODO_VOLI = 10             # voli per metodo nella prova (5 per coppia): con volo e pausa 0,3 s ~25 s in tutto
TROTTO_COPPIE = {"A": (1, 3), "B": (2, 4)}
TROTTO_V_CORPO = 150.0       # mm/s: velocita' massima dello spostamento del corpo (durata = max(tv, x/150))
TROTTO_DT_MAX = 0.02         # s: se il ciclo ritarda il passo rallenta invece di saltare avanti
TROTTO_ERR = 5.0             # gradi: un giunto che resta indietro di tanto per TROTTO_ERR_S -> chiude il passo e si
TROTTO_ERR_S = 0.10          # ferma in piedi (21 nov: prima era subito emergenza e seduta)
TROTTO_ERR_FORTE = 8.0       # gradi: oltre questo per TROTTO_ERR_S, oppure oltre TROTTO_ERR per TROTTO_ERR_LUNGO,
TROTTO_ERR_LUNGO = 0.30      # emergenza: piedi a terra e seduta
# Trotto continuo (21 nov, black box 16:11-16:16): con avanzamento nel volo 100% il corpo partiva e si fermava a ogni
# volo (~2 m/s^2): il J2 anteriore a terra stava al tetto di 25 Nm il ~20% del tempo. A 100% il corpo ora avanza a
# velocita' costante x / (volo + pausa) anche nelle pause; accelera e frena dolce solo all'inizio e alla fine.
TROTTO_T_FERMA = 60.0        # °C: oltre, il trotto chiude il passo e si ferma in piedi
TROTTO_T_PARTENZA = 55.0     # °C: per partire tutti i giunti sotto questa temperatura
TROTTO_VEL = 1.0             # giri/s: limite di velocita' dei moteus durante il trotto (360 °/s)
TROTTO_ACCEL = 30.0          # giri/s^2: limite di accelerazione. Calcolo del 19 nov con la IK: la cicloide di
                             # default (x 30, h 40, volo 0,3 s) chiede ~3450 °/s^2 (~9,6 giri/s^2) ai giunti;
                             # con 8 il moteus tagliava la cicloide. Coppia per accelerare la tibia: ~1 Nm
TROTTO_ATTERRA_S = 0.2       # emergenza: piedi in volo giu' a terra in questo tempo, poi accucciamento
COMP_V0 = 3.0 / 360.0        # giri/s: sfumatura della compensazione dell'attrito attorno a velocita' zero
COMP_MAX = 2.5               # Nm: tetto della compensazione per giunto
# Taratura dell'attrito dei joint 3: il corpo sale e scende di ATTRITO_CORSA, ATTRITO_GIRI volte senza e
# poi con la compensazione (ATTRITO_FRAZ dell'attrito misurato).
ATTRITO_CORSA = 20.0         # mm
ATTRITO_GIRI = 3
ATTRITO_VEL = 20.0           # mm/s
ATTRITO_FRAZ = 0.65
ATTRITO_FILE = os.path.join(os.path.dirname(BB_DIR), "attrito_j3.json")
GC_PULIZIA_S = 30.0          # in sola lettura: pulizia completa della memoria ogni tanto (vedi main)
DIAG_SOGLIA_S = 0.025        # giro del ciclo oltre questa durata: rapporto su chi l'ha bloccato (Diagnosi; 1 dic: era 0,04)        # il riassesta dura ~2 s: oltre questo tempo si interrompe
# Riassesta (pulsante, 16 novembre): da in piedi sale di ALZATA_SOPRA_MM e torna giu', per ritrovare
# l'attrito a favore dopo una spinta. Stessa velocita' della discesa finale (~2 s in tutto).

# Sequenza "show" (16 novembre, vista prima nella pagina Astra Show): alzata, roll, pitch, yaw,
# cerchio (roll e pitch insieme, un giro e mezzo), seduta. Ampiezze = limiti attuali dei cursori
# (pitch fermato a 17 dal limite del ginocchio a 400/60). ~19,5 s in tutto.
SHOW_ROLL, SHOW_PITCH, SHOW_YAW, SHOW_CERCHIO = 25.0, 17.0, 20.0, 8.0   # gradi (0 = mossa saltata)
# 2 dic (Matteo): pitch asimmetrico. Pitch + = muso giu' (posteriori distese): fino a SHOW_PITCH_GIU;
# pitch - = muso su (posteriori ripiegate): fino a SHOW_PITCH. (Gli errori encoder del 43 del 2 dic 15:06 e 15:16
# erano a muso su, pitch -17: 42 ~ +13, 43 ~ -88 gradi.)
SHOW_PITCH_GIU = 13.0
SHOW_MOSSA_S = 3.5           # durata di ogni mossa
SHOW_PAUSA_S = 0.5           # fermo in piedi prima e dopo le mosse
SHOW_ERR = 6.0               # gradi: se un giunto resta piu' indietro, il tempo dello show si ferma
SHOW_T_MAX = 55.0            # gradi: sopra, lo show non parte
# Prova del gioco del joint 3 (16 novembre), robot seduto: tibia tenuta a mano, il motore spinge a
# triangolo +-PJ3_GIOCO_NM (kp a zero, solo coppia). L'attrito si ricava dai dati sotto carico.
PJ3_GIOCO_NM, PJ3_GIOCO_T, PJ3_GIOCO_CICLI = 3.0, 4.0, 3     # ampiezza, periodo del triangolo, cicli
PJ3_GIOCO_KD = 0.15          # smorzamento durante la prova del gioco (frazione di kd)
PJ3_GIOCO_FUGA = 20.0        # gradi: se il ginocchio si sposta di piu', la tibia non e' tenuta -> stop
RITARDI_AVVISO = 3            # giri in ritardo in 10 s oltre i quali la voce "Ciclo di controllo" diventa gialla
STALLO_S = 0.08              # un giro del ciclo piu' lungo di cosi': i moteus possono andare in timeout (0,1 s)
RIPRESA_S = 0.5              # entro quanto dopo uno stallo del ciclo un timeout dei moteus e' colpa nostra
BLOCCO_AVVISO_S = 0.02       # un comando oltre 20 ms finisce negli eventi
BLOCCO_STATO_S = 0.04        # lo stato per la GUI oltre 40 ms (21 nov: 20-27 ms ogni tanto, quando la black box scrive;
                             # innocuo, il timeout dei moteus e' 100 ms: l'avviso a 20 ms era solo rumore)
SHOW_DT = 0.01               # passo della traiettoria preparata all'avvio
SHOW_ACCEL = 2.0             # giri/s^2 durante le mosse (la traiettoria chiede fino a ~560 gradi/s^2 = 1,6)
# Percorso di alzata/seduta: sotto H_PERCORSO_BASSO si segue la traiettoria a piede sotto l'anca
# (ginocchio = 2 x joint 2, da seduto); sopra, cinematica del corpo con il corpo che va in avanti
# man mano che sale (tx pieno da H_PERCORSO_TX in su): tibia piu' verticale, meno coppia sul joint 3.
# Il corpo avanti non si puo' gia' in basso: la coscia dovrebbe puntare in su (joint 2 < -10).
H_PERCORSO_BASSO = 100.0     # mm
H_PERCORSO_TX = 250.0        # mm
S_PERCORSO_BASSO = 0.35      # frazione del tempo per i primi 100 mm (la parte piu' faticosa: va fatta in fretta)
IN_PIEDI_H = 400.0           # mm: altezza in piedi. 13 novembre, black box 13:07: a ~400 mm con il corpo
                             # avanti di 60 mm i 4 joint 3 tenevano in tutto ~27 Nm (contro ~53 a 354 mm
                             # centrato) e la temperatura restava ferma a ~50 gradi
IN_PIEDI_TX = 60.0           # mm: a fine alzata il corpo va avanti di tanto. 13 novembre: in piedi i joint 3
                             # posteriori reggevano di piu' (baricentro indietro); Matteo ha provato a mano: 60 mm.
ALZATI_ERR = 5.0             # gradi: se un giunto resta indietro di piu', l'alzata si mette in pausa...
                             # (30 nov: era 4. Il ginocchio 13 sta di solito a 4,0-4,2 gradi: a cavallo del limite
                             # tante micro-pause, la prima alzata delle 11:13 ci ha messo 3,1 s invece di 1,6)
ALZATI_AVVISO_S = 0.3        # la pausa scatta subito (aspetta i giunti in ritardo), ma l'avviso rosso solo dopo questo
                             # tempo. 21 nov: con la pausa solo dopo 0,15 s i J3 posteriori restavano indietro fino a
                             # 7,6-8,3 gradi (prima 4,4-4,6) e l'alzata era strana: le micro-pause di ~0,06 s servono.
ALZATI_PAUSA_MAX_S = 3.0     # pausa piu' lunga di cosi': alzata ferma (si sceglie: Siediti o STOP)
# 1 dic: alzata ferma se il corpo si inclina (verso sbagliato, gamba che cede). In 100 alzate normali (20 nov - 1 dic)
# roll/pitch sono cambiati al massimo di 3,6 gradi; nei problemi del 21 nov 17:35-17:39 di 8,7-24 gradi.
ALZATA_INCL_MAX = 6.0        # gradi di roll o pitch rispetto all'inizio dell'alzata
ALZATA_INCL_S = 0.1          # oltre soglia almeno cosi' a lungo (un picco dell'IMU non basta)
SEDUTA_STOP_S = 2.0          # STOP da in piedi: seduta coordinata in questo tempo, poi accucciamento normale

def profilo(tau):
    """Percorso dell'alzata nel tempo: velocita' costante, poi frenata dolce nell'ultimo 25%
    (13 novembre: con la fermata secca il ginocchio andava 15 gradi oltre e il robot "decollava").
    tau = tempo da 0 a 1 (in salita), risultato s da 0 a 1."""
    v = 1.0 / 0.875
    if tau <= 0.75:
        return v * tau
    d = tau - 0.75
    return v * (0.75 + d - d * d / 0.5)


def profilo_d(tau):
    v = 1.0 / 0.875
    return v if tau <= 0.75 else v * (1.0 - (tau - 0.75) / 0.25)


def v_seduta(s):
    """Velocita' di discesa (unita' di s al secondo, positiva) in funzione di s."""
    v = (1.0 / 0.875) / SIEDITI_S                    # velocita' piena di prima
    partenza = math.sqrt(max(1.0 - s, 0.0) / 0.143)   # partenza dolce da in piedi (come prima)
    if s >= SIEDI_S_FRENA:
        atterra = 1.0
    elif s <= SIEDI_S_ATTERRA:
        atterra = SIEDI_V_ATTERRA
    else:
        atterra = SIEDI_V_ATTERRA + (1 - SIEDI_V_ATTERRA) * (s - SIEDI_S_ATTERRA) / (SIEDI_S_FRENA - SIEDI_S_ATTERRA)
    return v * max(0.03, min(1.0, partenza, atterra))


def durata_seduta():
    t, s, dt = 0.0, 1.0, 0.001
    while s > 0:
        s -= v_seduta(s) * dt
        t += dt
    return t


def _dolce(u):
    """Da 0 a 1 partendo e arrivando fermo (velocita' e accelerazione nulle agli estremi)."""
    return u * u * u * (u * (6 * u - 15) + 10)


def show_fasi():
    f = [("Pausa", SHOW_PAUSA_S)]
    for nome, amp in (("Roll", SHOW_ROLL), ("Pitch", SHOW_PITCH), ("Yaw", SHOW_YAW), ("Cerchio", SHOW_CERCHIO)):
        if amp > 0:
            f.append((nome, SHOW_MOSSA_S))
    f.append(("Pausa finale", SHOW_PAUSA_S))
    return f


def show_durata():
    return sum(d for _, d in show_fasi())


def show_posa(t):
    """Posa del corpo al tempo t dello show (da in piedi a in piedi). Ritorna (posa, nome della fase)."""
    posa = dict(astra_ik.NEUTRA, h=IN_PIEDI_H, tx=IN_PIEDI_TX)
    t = max(0.0, t)
    for nome, dur in show_fasi():
        if t < dur:
            u = t / dur
            onda = math.sin(2 * math.pi * _dolce(u))
            if nome == "Roll":
                posa["roll"] = SHOW_ROLL * onda
            elif nome == "Pitch":
                # 2 dic: +SHOW_PITCH_GIU e -SHOW_PITCH agli estremi con una curva liscia (a*onda + b*onda^2,
                # monotona): velocita' continua nel passaggio per zero, niente scatti
                a_, b_ = (SHOW_PITCH_GIU + SHOW_PITCH) / 2, (SHOW_PITCH_GIU - SHOW_PITCH) / 2
                posa["pitch"] = a_ * onda + b_ * onda * onda
            elif nome == "Yaw":
                posa["yaw"] = SHOW_YAW * onda
            elif nome == "Cerchio":
                inv = _dolce(u / 0.25) if u < 0.25 else _dolce((1 - u) / 0.25) if u > 0.75 else 1.0
                th = 2 * math.pi * 1.5 * u
                posa["roll"], posa["pitch"] = SHOW_CERCHIO * inv * math.sin(th), SHOW_CERCHIO * inv * math.cos(th)
            return posa, nome
        t -= dur
    return posa, None


# ---- Calcoli pesanti: SI FANNO UNA VOLTA ALL'AVVIO, MAI DENTRO IL CICLO DI CONTROLLO.
# 16 novembre: il controllo della traiettoria dello show (300 pose) fatto al clic ha fermato il
# ciclo per 0,3 s; i moteus sono andati in timeout (0,1 s), il server ha tagliato e il robot,
# che era in piedi, e' caduto. Qualunque calcolo oltre qualche millisecondo va preparato qui.
PRONTO = {}


def prepara_calcoli():
    PRONTO["durata_seduta"] = durata_seduta()
    PRONTO["show_durata"] = show_durata()
    # traiettoria dello show: angoli canonici ogni SHOW_DT, gia' controllati contro i limiti
    tab, nomi, motivo = [], [], ""
    n = int(round(show_durata() / SHOW_DT)) + 1
    for i in range(n + 1):
        posa, nome = show_posa(min(i * SHOW_DT, show_durata() - 1e-9))
        a, prob = astra_ik.valuta(posa)
        if a is None or prob:
            motivo = motivo or (f"a {i * SHOW_DT:.1f} s la posa esce dai limiti ("
                                + "; ".join(prob or ["piede non raggiungibile"]) + ")")
            a = tab[-1][1] if tab else None
        tab.append((posa, a))
        nomi.append(nome)
    PRONTO["show_tab"], PRONTO["show_nomi"], PRONTO["show_motivo"] = tab, nomi, motivo
    # la cima dell'alzata (posa in piedi + ALZATA_SOPRA_MM) deve essere valida
    a, prob = astra_ik.valuta(dict(astra_ik.NEUTRA, h=IN_PIEDI_H + ALZATA_SOPRA_MM, tx=IN_PIEDI_TX))
    PRONTO["alzata_sopra_ok"] = bool(a) and not prob


def profilo_inverso(s):
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if profilo(mid) < s:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# Posa di accensione: all'accensione il moteus sceglie la posizione d'uscita entro +-18 gradi
# (settore dell'encoder del motore, riduzione 10:1). Se un giunto si accende appena fuori dal
# solito settore, la sua posizione risulta spostata di 36 gradi e gli zeri non valgono piu'.
# Controllo: la prima lettura di ogni moteus deve stare entro ACCENSIONE_TOLL dalla posa RIPOSO.
ACCENSIONE_TOLL = 10.0       # gradi

# ----------------------------------------------------------- sicurezza -----
CICLI_MUTO = 3              # moteus "muto" dopo almeno tante risposte mancate di fila...
MUTO_S = 0.05               # ...e almeno questo tempo senza risposte (indipendente dalla frequenza)
HEARTBEAT_MAX_S = 1.0       # da armato: accuccia se la GUI tace per piu' di cosi'
VEL_MAX_ENCODER = 2.5       # giri/s: sopra, la posizione letta e' un salto impossibile. 21 nov: era 8; l'encoder
                            # esterno del 13 (cavo SPI) ha dato salti di 12 gradi in ~10 ms (~3,3 giri/s) non presi.
                            # Il trotto piu' veloce chiede ~0,9 giri/s ai giunti.
# Encoder bloccato (21 nov, black box 17:53 e 17:58): la lettura del 13 restava identica mentre il moteus spingeva
# 25 Nm (30 A) fisso verso un bersaglio lontano. Da armato: stessa lettura per ENC_FERMO_S, coppia >= ENC_FERMO_NM e
# bersaglio a oltre ENC_FERMO_ERR -> anomalia encoder (stop a quel moteus, gli altri si siedono). Da fermi in piedi la
# lettura puo' restare uguale anche 1 s (attrito), ma con il bersaglio vicino: non scatta.
ENC_FERMO_S, ENC_FERMO_NM, ENC_FERMO_ERR = 0.2, 5.0, 3.0
# 25 nov (black box 13:44, 13:54, 14:21): con i guadagni morbidi delle cadute (kp 500-1000) il robot a terra resta
# fermo a ~5 gradi dal bersaglio con ~7 Nm: e' normale, ma sembrava "lettura bloccata" (falso allarme sul 13, sempre
# alla terza caduta, la prima col profilo D). Con kp_scale < ENC_FERMO_KP_MIN il controllo "lettura bloccata" e'
# spento; il controllo "salto" (e i fault del moteus) restano sempre attivi.
ENC_FERMO_KP_MIN = 0.9
T_ARM_AVVISO = 60.0         # sopra: per armare serve la conferma esplicita (override)
T_ACCUCCIA = 68.0           # sopra: accucciamento automatico di tutti
LIMITE_TEMP_S = 1.0         # codice 100 (coppia tagliata per temperatura) attivo cosi' a lungo -> accuccia
CODICE_LIMITE_TEMP = 100

# Accucciamento. COPPIA PROVVISORIA: da decidere ai test in piedi (claude/12).
ACCUCCIA_COPPIA_NM = 8.0
ACCUCCIA_VEL = 0.25         # giri/s all'uscita (90 gradi/s)
ACCUCCIA_ACCEL = 1.0        # giri/s^2
ACCUCCIA_KP_SCALE = 0.25    # kp 2000 -> 500
ACCUCCIA_KD_SCALE = 0.5     # kd 45 -> 22 (regola kd ~ radice di kp)
ACCUCCIA_TOLL = 0.01        # giri (3,6 gradi): entro questa distanza il giunto e' "a riposo"
ACCUCCIA_TIMEOUT_S = 6.0    # se non finisce entro questo tempo: taglio

BUS_MAP = {g: [10 * g + j for j in (1, 2, 3)] for g in (1, 2, 3, 4)}
IDS = [i for ids in BUS_MAP.values() for i in ids]

NAN = math.nan
# Configurazione di riferimento (claude/10, 10 novembre 2026)
CONFIG_COMUNE = {
    "servo.max_voltage": 39,
    "servo.flux_brake_margin_voltage": 3,
    "servo.max_current_A": 70,
    "servo.max_power_W": 500,
    "servo.fault_temperature": 75,
    "servo.temperature_margin": 25,
    "servo.default_timeout_s": 0.1,
    "servo.timeout_mode": 12,
    "servo.timeout_max_torque_Nm": 8,
    "servo.pid_position.kp": 2000,
    "servo.pid_position.ki": 0,
    "servo.pid_position.kd": 45,
    "servo.pid_position.ilimit": 0,
}
LIMITI = {
    11: (-0.1024, 0.1476), 12: (-0.0796, 0.2537), 13: (NAN, NAN),
    21: (-0.1054, 0.1446), 22: (-0.3090, 0.0244), 23: (NAN, NAN),
    31: (-0.1401, 0.1099), 32: (-0.2425, 0.0908), 33: (NAN, NAN),
    41: (-0.1096, 0.1404), 42: (-0.0814, 0.2519), 43: (NAN, NAN),
}
# Posa di riposo = letture all'accensione del 10 novembre (giri all'uscita, claude/10)
# 27 nov: 11 e 21 rimontati nei case nuovi (riduttore riassemblato): lette a riposo +8,13 e +7,064 gradi (zeri della GUI, 27 nov 12:01)
RIPOSO = {
    11: 0.0226, 12: -0.0240, 13: 0.0257,          # 11 e 21: 27 nov, case nuovi dopo il crollo
    21: 0.0196, 22: -0.0312, 23: 0.0399,          # (prima -0.0272 e -0.0437)
    31: -0.0151, 32: 0.0353, 33: 0.0309,
    41: 0.0154, 42: -0.0258, 43: 0.0106,
}

V_MIN, V_MAX = 28.5, 34.5    # batteria 8S: 33,6 V carica, ricaricare a 28-29 V
V_SPREAD_MAX = 0.5           # differenza massima tra i moteus, tolta la taratura di ogni scheda
V_TARATURA_CICLI = 300       # letture complete a motori fermi per misurare la taratura (~1 s)
V_SPREAD_DURATA_S = 1.0      # la differenza deve restare oltre soglia almeno cosi' a lungo (25 nov: era 0,3)
# 25 nov sera (robot sfondato, black box 15:44): all'impatto da 30 cm la batteria e' scesa da 30,8 a 28,5 V per UN
# giro; il controllo guardava l'istante -> seduta a meta' frenata -> gambe cedute -> "salti" encoder veri -> TAGLIO.
# Ora ogni controllo generale deve restare fuori per un tempo minimo.
V_FUORI_S = 1.0              # batteria fuori da V_MIN..V_MAX almeno cosi' a lungo prima dell'allarme
POS_FUORI_S = 0.3            # giunto fuori dai limiti di posizione almeno cosi' a lungo
ENC_NAN_CICLI = 2            # letture non valide di fila prima dell'anomalia encoder
VEL_ENC_ASSOLUTO = 8.0       # giri/s: oltre, salto impossibile comunque (anche se la velocita' del moteus lo spiega)
ENC_SCARTO_DEG, ENC_SCARTO_FRAZ = 5.0, 0.5   # salto "spiegato" se differisce da velocita' x tempo meno di cosi'
PROTEZIONE_MAX_S = 2.0       # atterraggio protetto (niente seduta o taglio automatici) al massimo cosi' a lungo
# 1 dic (J13 rotto il 30 nov 09:24): all'impatto le 4 ginocchia hanno piegato di ~28 gradi in una lettura mentre la
# velocita' del moteus (filtrata, in ritardo all'urto) ne spiegava 6, con il ciclo fermo 34 ms proprio li'. Falso
# "salto encoder" -> i 4 J3 fermati subito -> robot crollato. Durante spinta/caduta/impatto un salto NELLO STESSO
# VERSO della velocita' letta, sotto VEL_ENC_ASSOLUTO e sotto ENC_FRENATA_MAX_DEG, e' movimento vero: si annota e
# basta (lettura non valida, salto oltre questi limiti o in verso opposto, fault, STOP e TAGLIA restano immediati).
ENC_DT_EXTRA_MAX_S = 0.15    # 2 dic: tempo in piu' tra due letture ammesso dal giro CAN (oltre: timeout moteus)
ENC_FRENATA_MAX_DEG = 45.0   # gradi: salto piu' grande in una lettura, anche in frenata, = anomalia
ENC_FRENATA_VMIN = 0.1       # giri/s: la velocita' letta deve andare davvero in quel verso (36 gradi/s)
INVIO_FRENATA_MAX_S = 0.5    # 1 dic: durante spinta/caduta/impatto lo stato alla GUI si salta (costa fino a 30 ms
                             # di ciclo fermo), ma mai per piu' di cosi' (la GUI si dice scollegata dopo 1 s)
# Le tensioni si confrontano solo tra moteus FERMI: sotto carico la lettura cambia
# (+0,3 V sul joint 21 a 0,8 A, prova del 12 novembre).

MODO_STOP, MODO_FAULT, MODO_TIMEOUT = 0, 1, 11

LETTURA, ARMATO, ACCUCCIA = "lettura", "armato", "accuccia"


def gamba(mid):
    return mid // 10


def uguali(a, b):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) < 1e-4


def num(x):
    """Numero serializzabile in JSON (nan -> None)."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else x


# ------------------------------------------------------------ sistema Pi ---
class Sistema:
    def __init__(self):
        self.t0 = time.monotonic()
        self._cpu_prec = self._cpu_raw()

    @staticmethod
    def _cpu_raw():
        try:
            with open("/proc/stat") as f:
                v = [int(x) for x in f.readline().split()[1:]]
            return sum(v), v[3] + v[4]
        except OSError:
            return None

    def leggi(self):
        cpu = None
        ora = self._cpu_raw()
        if ora and self._cpu_prec:
            dt, di = ora[0] - self._cpu_prec[0], ora[1] - self._cpu_prec[1]
            cpu = 100.0 * (1 - di / dt) if dt else None
        self._cpu_prec = ora
        try:
            with open("/sys/class/thermal/thermal_zone0/temp") as f:
                temp = int(f.read()) / 1000.0
        except OSError:
            temp = None
        cartella = "/data" if os.path.isdir("/data") else "/"
        libero = shutil.disk_usage(cartella).free / 1e9
        return {"cpu": cpu, "pi_temp": temp, "data_free_gb": libero,
                "uptime": time.monotonic() - self.t0}


# ------------------------------------------------------------- comandi -----
# Un comando per moteus a ogni ciclo. Tutti chiedono anche la telemetria.
#   ("leggi",)                         solo lettura, nessun effetto sul motore
#   ("stop",)                          nessuna coppia
#   ("pos", bersaglio, parametri)      posizione; parametri = dict per make_position
def cmd_accuccia(mid):
    return ("pos", RIPOSO[mid], dict(velocity=0.0, maximum_torque=ACCUCCIA_COPPIA_NM,
                                     kp_scale=ACCUCCIA_KP_SCALE, kd_scale=ACCUCCIA_KD_SCALE,
                                     velocity_limit=ACCUCCIA_VEL, accel_limit=ACCUCCIA_ACCEL))


def leggi_imu(r):
    """Assetto dal pi3hat. Usa gli angoli gia' calcolati se ci sono, altrimenti il quaternione."""
    g, a = r.rate_dps, r.accel_mps2
    e = getattr(r, "euler_rad", None)
    if e is not None and hasattr(e, "roll"):          # pi3hat: Euler(roll, pitch, yaw)
        roll, pitch, yaw = e.roll, e.pitch, e.yaw
    elif e is not None and hasattr(e, "x"):
        roll, pitch, yaw = e.x, e.y, e.z
    else:
        q = r.attitude
        w, x, y, z = q.w, q.x, q.y, q.z
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return {"roll": math.degrees(roll), "pitch": math.degrees(pitch), "yaw": math.degrees(yaw),
            "gx": g.x, "gy": g.y, "gz": g.z, "ax": a.x, "ay": a.y, "az": a.z}


# ------------------------------------------------------- moteus veri -------
class Moteus:
    """Lettura e comando tramite pi3hat."""

    def __init__(self):
        import moteus
        import moteus_pi3hat
        self.m = moteus
        self.transport = moteus_pi3hat.Pi3HatRouter(servo_bus_map=BUS_MAP)
        R = moteus.Register
        # Un solo formato di lettura per tutti, a ogni ciclo. Il 13 novembre la lettura "veloce"
        # mescolata a quella completa a rotazione (risposte da 32 e 48 byte per lo stesso ID)
        # mandava in errore ~1% dei cicli: "unpack_from requires a buffer of at least 34 bytes"
        # (risposta lunga letta come corta). Tolti anche i registri dell'encoder grezzo (servivano
        # solo alla black box): risposta piu' corta, ciclo piu' veloce.
        qr = moteus.QueryResolution()
        qr.q_current = moteus.F32
        qr.voltage = moteus.F32
        qr.power = moteus.F32
        self.ctrl = {m: moteus.Controller(id=m, transport=self.transport, query_resolution=qr)
                     for m in IDS}
        self.ctrl_v = self.ctrl
        self.giro = 0                                  # rotazione della lettura completa
        self.tempi = {}                                # inizio/fine di giro CAN e IMU (diagnosi dei blocchi)
        self.lenti = {m: {} for m in IDS}              # ultimi valori della lettura completa
        self.t_imu = 0.0
        # IMU letta con una chiamata separata, 20 volte al secondo: chiederla nello stesso ciclo
        # dei moteus manda in errore la libreria moteus 1.1.3 ("no attribute 'channel'", 12 novembre)
        self.imu_attiva, self.imu_errore = True, False
        self.imu_ultima, self.imu_cicli, self.imu_fallimenti = None, 0, 0
        # Giro "parziale": come transport.cycle di moteus 1.1.3, ma allo scadere tiene le risposte
        # arrivate. Usa parti interne della libreria: se non ci sono, si torna a transport.cycle.
        try:
            from moteus.transport_device import TransportDevice
            self.TD, self.parziale = TransportDevice, True
            self.tr = self.transport._transport
        except Exception as e:
            print(f"Giro parziale non disponibile ({e}): uso transport.cycle", flush=True)
            self.parziale = False
        self.scaduti = 0                               # giri con almeno una risposta mancante
        self.kd_cfg = {m: KD_RIF for m in IDS}         # kd di config letto da ogni moteus (conversione di kd_scale)
        self.imu_hz = IMU_HZ                           # la decide lo stato (piu' veloce in dinamica e nella caduta)

    async def _giro_parziale(self, lista):
        tr = self.tr
        gruppi, richieste = collections.defaultdict(list), []
        for c in lista:
            frame = tr._command_to_frame(c)
            filtro = tr._make_response_filter(c) if c.reply_required else None
            for d in await tr._get_devices_for_command(c):
                padre = d.parent()
                r = self.TD.Request(frame=frame, child_device=d if padre else None,
                                    frame_filter=filtro, expected_reply_size=c.expected_reply_size)
                r.command = c
                gruppi[padre or d].append(r)
                richieste.append(r)
        compiti = [asyncio.ensure_future(d.transaction(rr)) for d, rr in gruppi.items()]
        fatti, pendenti = await asyncio.wait(compiti, timeout=CICLO_TIMEOUT_S)
        if pendenti:
            # i comandi sono gia' partiti; manca almeno una risposta: si chiude il giro e si va avanti
            self.scaduti += 1
            for t in pendenti:
                t.cancel()
            _, ancora = await asyncio.wait(pendenti, timeout=CICLO_TIMEOUT_S)
            if ancora:
                raise asyncio.TimeoutError("il pi3hat non chiude il giro")
        for t in fatti:
            if t.exception() is not None:
                raise t.exception()
        return [tr._fix_result_frame(r.command.parse(f)) for r in richieste for f in r.responses]

    async def leggi_config(self, solo=None):
        """Legge i parametri di riferimento da ogni moteus (o solo da quelli in `solo`)."""
        cfg, diff = {}, {}
        for mid, c in self.ctrl.items():
            if solo is not None and mid not in solo:
                continue
            attesa = dict(CONFIG_COMUNE)
            attesa["servopos.position_min"], attesa["servopos.position_max"] = LIMITI[mid]
            letti, diversi = {}, []

            async def leggi_uno():
                s = self.m.Stream(c)
                for _ in range(10):
                    try:
                        await s.flush_read()
                        break
                    except RuntimeError:
                        continue
                for nome, valore in attesa.items():
                    r = await s.command(f"conf get {nome}".encode(), allow_any_response=True)
                    letto = float(r.decode().strip())
                    letti[nome] = letto
                    if not uguali(letto, float(valore)):
                        diversi.append(f"{nome} = {letto:g} (atteso {valore:g})")
                    if nome == "servo.pid_position.kd" and letto > 0:
                        self.kd_cfg[mid] = letto

            try:
                await asyncio.wait_for(leggi_uno(), CONFIG_TIMEOUT_S)
            except asyncio.TimeoutError:
                diversi.append("lettura non riuscita (nessuna risposta)")
            except Exception as e:
                diversi.append(f"lettura non riuscita ({e})")
            cfg[mid], diff[mid] = letti, diversi
        return cfg, diff

    async def ciclo(self, comandi):
        lista = []
        self.giro += 1
        completi = {IDS[(self.giro * COMPLETA_OGNI + k) % 12] for k in range(COMPLETA_OGNI)}
        for mid in IDS:
            c = self.ctrl[mid] if mid in completi else self.ctrl_v[mid]
            lista.append(self._comando(c, comandi.get(mid, ("leggi",))))
        ris = None
        self.tempi["giro_can_inizio"], self.tempi["giro_can_fine"] = time.monotonic(), None
        if self.parziale:
            try:
                ris = await self._giro_parziale(lista)
            except (AttributeError, TypeError, NameError) as e:
                print(f"Giro parziale non riuscito ({type(e).__name__}: {e}): uso transport.cycle", flush=True)
                self.parziale = False
        if ris is None:
            ris = await asyncio.wait_for(self.transport.cycle(lista), CICLO_TIMEOUT_S)
        self.tempi["giro_can_fine"] = time.monotonic()
        R = self.m.Register
        out, imu = {}, None
        for r in ris:
            if not isinstance(getattr(r, "values", None), dict):
                # non e' la risposta di un moteus: e' l'IMU del pi3hat (o altro da ignorare)
                if hasattr(r, "attitude"):
                    try:
                        imu = leggi_imu(r)
                    except Exception as e:
                        if not self.imu_errore:
                            print(f"IMU: formato non riconosciuto ({e}), la ignoro", flush=True)
                        self.imu_errore = True
                continue
            mid = getattr(r, "id", None)
            if mid is None:
                mid = (r.arbitration_id >> 8) & 0x7F
            if mid not in self.ctrl:
                continue
            v = r.values
            lenti = self.lenti[mid]
            if R.VOLTAGE in v:                         # era la lettura completa: aggiorna i lenti
                lenti.update({"voltage": v.get(R.VOLTAGE), "power": v.get(R.POWER),
                              "enc_pos": v.get(R.ENCODER_0_POSITION),
                              "enc_vel": v.get(R.ENCODER_0_VELOCITY),
                              "enc_valid": v.get(R.ENCODER_VALIDITY)})
            out[mid] = {
                "mode": int(v.get(R.MODE, -1)), "fault": int(v.get(R.FAULT, 0)),
                "pos": v.get(R.POSITION), "vel": v.get(R.VELOCITY),
                "torque": v.get(R.TORQUE), "q_A": v.get(R.Q_CURRENT),
                "voltage": lenti.get("voltage"), "temp": v.get(R.TEMPERATURE),
                "power": lenti.get("power"),
                "enc_pos": lenti.get("enc_pos"), "enc_vel": lenti.get("enc_vel"),
                "enc_valid": lenti.get("enc_valid"), "completa": R.VOLTAGE in v,
            }
        return out, await self._imu()

    async def conf_set(self, voci):
        """Scrive parametri di config (conf set, senza conf write) e li rilegge. voci: [(ID, nome, valore)].
        Solo in sola lettura (come leggi_config): il ciclo aspetta. Ritorna {(ID, nome): (ok, letto o errore)}."""
        esito = {}
        per_id = collections.defaultdict(list)
        for mid, nome, valore in voci:
            per_id[mid].append((nome, valore))
        for mid, lista in per_id.items():
            c = self.ctrl[mid]

            async def scrivi():
                s = self.m.Stream(c)
                for _ in range(10):
                    try:
                        await s.flush_read()
                        break
                    except RuntimeError:
                        continue
                for nome, valore in lista:
                    await s.command(f"conf set {nome} {valore:g}".encode(), allow_any_response=True)
                    r = await s.command(f"conf get {nome}".encode(), allow_any_response=True)
                    letto = float(r.decode().strip())
                    esito[(mid, nome)] = (uguali(letto, float(valore)), letto)
                    if nome == "servo.pid_position.kd" and letto > 0:
                        self.kd_cfg[mid] = letto

            try:
                await asyncio.wait_for(scrivi(), CONFIG_TIMEOUT_S)
            except Exception as e:
                for nome, _ in lista:
                    esito.setdefault((mid, nome), (False, f"{type(e).__name__}: {e}"))
        return esito

    def _comando(self, c, cmd):
        if cmd[0] == "stop":
            return c.make_stop(query=True)
        if cmd[0] == "pos":
            p = cmd[2]
            kc = self.kd_cfg.get(c.id, KD_RIF)
            if kc != KD_RIF:                          # kd_scale = frazione di KD_RIF -> frazione del kd di config
                p = dict(p, kd_scale=p.get("kd_scale", 1.0) * KD_RIF / kc)
            return c.make_position(position=cmd[1], query=True, **p)
        return c.make_query()

    async def _imu(self):
        """IMU del pi3hat IMU_HZ volte al secondo. Se continua a fallire si spegne: i moteus vengono prima."""
        if not self.imu_attiva:
            return None
        ora = time.monotonic()
        if ora - self.t_imu < 1.0 / self.imu_hz:
            return self.imu_ultima
        self.t_imu = ora
        self.tempi["imu_inizio"], self.tempi["imu_fine"] = ora, None
        try:
            att = await asyncio.wait_for(self.transport.attitude(), CICLO_TIMEOUT_S)
            self.tempi["imu_fine"] = time.monotonic()
            if att is not None:
                self.imu_ultima = leggi_imu(att)
                self.imu_fallimenti = 0
        except Exception as e:
            self.imu_fallimenti += 1
            if self.imu_fallimenti >= 3:
                self.imu_attiva, self.imu_ultima = False, None
                print(f"IMU disattivata dopo 3 errori: {e}", flush=True)
        return self.imu_ultima


# ---------------------------------------------------- moteus simulati ------
class MoteusSim:
    """Motori finti che obbediscono ai comandi, per provare server e GUI senza robot.
    Guasti finti dalla rete (solo con --sim): sim_muto, sim_fault, sim_encoder,
    sim_blocca, sim_temp, sim_sposta, sim_ok. 25 nov: sim_calo (batteria giu' di value V per 30 ms),
    sim_glitch (una lettura spostata di value gradi), sim_veloce (giunto che gira davvero a value gradi/s per 60 ms)."""

    def __init__(self):
        # si parte vicino alla posa di riposo, come il robot vero all'accensione
        self.pos = {m: RIPOSO[m] + random.uniform(-0.005, 0.005) for m in IDS}
        self.modo = {m: MODO_STOP for m in IDS}
        self.vel = {m: 0.0 for m in IDS}
        self.muti, self.fault, self.encoder, self.bloccati = set(), set(), set(), set()
        self.temp_extra = {}
        self.calo = (0.0, 0.0)              # (volt in meno, fino a quando)
        self.glitch = {}                    # ID -> gradi da aggiungere alla prossima lettura
        self.veloce = {}                    # ID -> (giri/s, fino a quando)
        self.tempi = {}                     # 2 dic: inizio/fine del giro, come Moteus (controllo encoder)
        self.ritardo = 0.0                  # 2 dic: sim_ritardo, letture elaborate in ritardo (ciclo bloccato)
        self.t_prec = time.monotonic()
        self.kd_cfg = {m: KD_RIF for m in IDS}
        self.imu_hz = IMU_HZ
        self.conf = {m: {k: float(v) for k, v in CONFIG_COMUNE.items()} for m in IDS}

    async def leggi_config(self, solo=None):
        cfg = {}
        for mid in (IDS if solo is None else [m for m in IDS if m in solo]):
            d = dict(self.conf[mid])
            d["servopos.position_min"], d["servopos.position_max"] = LIMITI[mid]
            cfg[mid] = d
        return cfg, {mid: [] for mid in cfg}

    async def conf_set(self, voci):
        await asyncio.sleep(0.05 * len(voci))         # come il vero: qualche decina di ms per parametro
        esito = {}
        for mid, nome, valore in voci:
            self.conf[mid][nome] = float(valore)
            if nome == "servo.pid_position.kd":
                self.kd_cfg[mid] = float(valore)
            esito[(mid, nome)] = (True, float(valore))
        return esito

    async def ciclo(self, comandi):
        self.tempi["giro_can_inizio"], self.tempi["giro_can_fine"] = time.monotonic(), None
        await asyncio.sleep(0.002)
        ora = time.monotonic()
        dt, self.t_prec = ora - self.t_prec, ora
        out = {}
        for mid in IDS:
            cmd = comandi.get(mid, ("leggi",))
            # watchdog come sul moteus: senza comandi per 0,1 s va in timeout e ci resta fino a uno stop
            if self.modo[mid] == 10 and dt > CONFIG_COMUNE["servo.default_timeout_s"]:
                self.modo[mid] = MODO_TIMEOUT
            if mid not in self.muti:
                if cmd[0] == "stop":
                    self.modo[mid] = MODO_STOP
                elif cmd[0] == "pos" and self.modo[mid] not in (MODO_FAULT, MODO_TIMEOUT) \
                        and cmd[2].get("kp_scale", 1.0) == 0.0:
                    # solo coppia (prova del gioco): tibia tenuta, il motore si sposta nel gioco (3,6 gradi)
                    # piu' una cedevolezza di 0,1 gradi/Nm
                    self.modo[mid] = 10
                    ff = cmd[2].get("feedforward_torque", 0.0)
                    base = self.__dict__.setdefault("tenuta", {}).setdefault(mid, self.pos[mid])
                    self.pos[mid] = base + (1.8 * max(-1.0, min(1.0, ff)) + 0.1 * ff) / 360.0
                    self.vel[mid] = 0.0
                    self.ff = getattr(self, "ff", {}); self.ff[mid] = ff
                elif cmd[0] == "pos" and self.modo[mid] not in (MODO_FAULT, MODO_TIMEOUT):
                    getattr(self, "tenuta", {}).pop(mid, None)
                    getattr(self, "ff", {}).pop(mid, None)
                    self.modo[mid] = 10
                    vmax = cmd[2].get("velocity_limit") or 4.0
                    if not vmax > 0:                       # negativo = nessun limite (moteus)
                        vmax = 4.0
                    errore = cmd[1] - self.pos[mid]
                    # attrito: il giunto si ferma a ~0,5 gradi dal bersaglio, come sul robot
                    if abs(errore) < 0.0015:
                        errore = 0.0
                    passo = max(-vmax * dt, min(vmax * dt, errore))
                    if mid not in self.bloccati:
                        self.pos[mid] += passo
                        self.vel[mid] = passo / dt if dt else 0.0
                        if abs(self.vel[mid]) > 0.005:     # verso dell'attrito: resta per 0,1 s anche
                            self.__dict__.setdefault("verso_att", {})[mid] = (1 if passo > 0 else -1, time.monotonic())
            vz = self.veloce.get(mid)
            if vz and ora < vz[1]:                         # movimento vero veloce (gamba che cede)
                self.pos[mid] += vz[0] * dt
                self.vel[mid] = vz[0]
            elif vz:
                self.veloce.pop(mid, None)
                self.vel[mid] = 0.0
            if mid in self.fault:
                self.modo[mid] = MODO_FAULT
            if mid in self.muti or random.random() < 0.0005:
                continue
            pos = self.pos[mid] + (random.uniform(-0.3, 0.3) if mid in self.encoder else 0.0)
            pos += self.glitch.pop(mid, 0.0) / 360.0
            attivo = self.modo[mid] == 10
            enc = (pos * 10.0) % 1.0 + random.uniform(-2e-5, 2e-5)
            out[mid] = {
                "enc_pos": enc, "enc_vel": random.uniform(-1e-3, 1e-3), "enc_valid": 3,
                "mode": self.modo[mid], "fault": 33 if self.modo[mid] == MODO_FAULT else 0,
                "pos": pos, "vel": self.vel[mid] if (attivo or mid in self.veloce) else 0.0,
                "torque": (getattr(self, "ff", {}).get(mid) if mid in getattr(self, "ff", {}) else
                           (1.5 + (2.5 if mid % 10 == 3 else 0.5) * self.verso_attrito(mid))
                           if attivo else 0.0),
                "q_A": 1.8 if attivo else 0.0,
                "voltage": 32.6 + (mid % 7) * 0.12 + random.uniform(-0.02, 0.02) + (0.35 if attivo else 0.0)
                - (self.calo[0] if ora < self.calo[1] else 0.0),
                "temp": 27.0 + (mid % 10) + self.temp_extra.get(mid, 0.0),
                "power": 6.0 if attivo else 0.0,
            }
        t = time.monotonic()
        sy = SIM_YAW
        if sy["t"] is not None and not sy["ferma"]:
            sy["yaw"] += (sy["deriva"] - sy["segno"] * sy["guad"] * sy["k"]) * (t - sy["t"]) + random.uniform(-0.01, 0.01)
        sy["t"] = t
        imu = {"roll": (0.3 * math.sin(t / 3) + sy.get("roll", 0.0) + 180.0) % 360.0 - 180.0,
               "pitch": -1.2 + 0.2 * math.sin(t / 5) + sy.get("pitch", 0.0),
               "yaw": (sy["yaw"] + sy["giro"] + 180.0) % 360.0 - 180.0,
               "gx": random.uniform(-0.2, 0.2), "gy": random.uniform(-0.2, 0.2), "gz": random.uniform(-0.2, 0.2),
               "ax": 0.2, "ay": -0.1, "az": 0.3}        # come il pi3hat: gravita' tolta
        sc = SIM_CADUTA
        if sc["attivo"]:                                # test di caduta finto: coppie dei J3 e accelerazione
            j3 = 12.0
            if sc["stato"] == "sospeso":
                j3 = 1.0
            elif sc["stato"] == "cade":
                dtc = t - sc["t"]
                t_ff = math.sqrt(2 * sc["h"] / 9.81)
                if dtc < t_ff:
                    j3, imu["az"] = 1.0, -9.6
                elif dtc < t_ff + 0.08:
                    j3, imu["az"] = 22.0, 25.0
                else:
                    sc["stato"] = "terra"
            for mid in out:
                if mid % 10 == 3 and out[mid]["mode"] == 10:
                    out[mid]["torque"] = j3 * (1 if mid in (13, 23) else -1)
        if self.ritardo > 0:                # 2 dic: letture gia' prese, il ciclo si blocca prima di elaborarle
            time.sleep(self.ritardo)
            self.ritardo = 0.0
        self.tempi["giro_can_fine"] = time.monotonic()
        return out, imu

    def verso_attrito(self, mid):
        """Simulatore: verso dell'ultimo movimento negli ultimi 0,1 s (il giunto insegue a scatti)."""
        v = getattr(self, "verso_att", {}).get(mid)
        return v[0] if v and time.monotonic() - v[1] < 0.1 else 0

    def guasto(self, cmd, mid, valore=None):
        for s in (self.muti, self.fault, self.encoder, self.bloccati):
            if cmd == "sim_ok":
                s.discard(mid)
        if cmd == "sim_ok":
            self.temp_extra.pop(mid, None)
            if self.modo[mid] == MODO_FAULT:
                self.modo[mid] = MODO_STOP
        elif cmd == "sim_temp":
            self.temp_extra[mid] = float(valore)
        elif cmd == "sim_sposta":            # sposta il giunto lontano dalla posa di riposo
            self.pos[mid] = RIPOSO[mid] + float(valore)
        elif cmd == "sim_calo":                       # value: volt, oppure "volt,secondi" (default 30 ms)
            v_, *d_ = str(valore).split(",")
            self.calo = (float(v_), time.monotonic() + (float(d_[0]) if d_ else 0.03))
        elif cmd == "sim_glitch":
            self.glitch[mid] = float(valore)
        elif cmd == "sim_veloce":
            self.veloce[mid] = (float(valore) / 360.0, time.monotonic() + 0.06)
        elif cmd == "sim_ritardo":           # 2 dic: un blocco come quello delle 11:24:43 ("ms" o "ms,gradi/s":
            parti = [float(x) for x in str(valore).split(",")]   # con il giunto che intanto gira davvero)
            self.ritardo = parti[0] / 1000.0
            if len(parti) > 1:
                self.veloce[mid] = (parti[1] / 360.0, time.monotonic() + self.ritardo + 0.1)
        elif cmd == "sim_urto":              # 1 dic: giunto spostato davvero di "gradi" in un colpo, velocita' letta
            g_, v_ = (float(x) for x in str(valore).split(","))   # in ritardo ("gradi,gradi/s", come il 30 nov)
            self.pos[mid] += g_ / 360.0
            self.veloce[mid] = (v_ / 360.0, time.monotonic() + 0.03)
        else:
            {"sim_muto": self.muti, "sim_fault": self.fault,
             "sim_encoder": self.encoder, "sim_blocca": self.bloccati}[cmd].add(mid)


# ------------------------------------------------------------ black box -----
CAMPI_MOTORE = ["cmd", "cmd_pos", "cmd_coppia_max", "mode", "fault", "pos", "vel", "torque",
                "q_A", "voltage", "temp", "power", "enc_pos", "enc_vel", "enc_valid",
                "cmd_kp_scale", "cmd_kd_scale"]   # 7 dic: scale mandate al moteus (kd gia' convertito sul kd di config;
                                                  # vuoto = default del moteus 1.0; il moteus taglia kd_scale a kp_scale)
CAMPI_IMU = ["roll", "pitch", "yaw", "gx", "gy", "gz", "ax", "ay", "az"]
# sezioni ancora vuote: si riempiranno quando ci saranno controllo e andatura
CAMPI_VUOTI = ["utente_cmd", "andatura", "fase_gambe", "piedi_target", "piedi_calcolati"]
# 7 dic: limiti di traiettoria dei comandi di posizione di quella riga (giri/s, giri/s^2): un numero se uguali su tutti i
# moteus comandati (-1 = nessun limite, vuoto = default del moteus), "var" se diversi (dettaglio nei comandi)
CAMPI_LIMITI = ["cmd_vel_lim", "cmd_acc_lim"]
INTESTAZIONE = (["t_pi", "t_mac", "fase", "durata_ciclo_ms", "risposte_mancanti", "periodo_ms"] +
                [f"{m}_{c}" for m in IDS for c in CAMPI_MOTORE] +
                [f"imu_{c}" for c in CAMPI_IMU] + CAMPI_VUOTI + CAMPI_LIMITI)
INTESTAZIONE_SYS = ["t_pi", "t_mac", "cpu", "pi_temp", "tensione", "corrente", "potenza",
                    "loop_hz", "risposte_perse_10s"]


def _fmt(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return "" if math.isnan(x) else f"{x:.7g}"
    return str(x)


def _t(x):
    """Istante (secondi epoch) con i millisecondi, come testo per il CSV."""
    return "" if x is None else f"{x:.3f}"


class Diagnosi:
    """Registro dei tempi per capire i blocchi del ciclo (19 novembre: 89 e 119 ms senza risposte).
    Solo misura: non cambia niente del controllo. Tre testimoni indipendenti:
      - garbage collector di Python: ogni raccolta oltre 2 ms (generazione e durata);
      - sentinella in un thread a parte: se dorme molto piu' del previsto, qualcuno ha tenuto il GIL
        (garbage collector o codice C che non lo rilascia);
      - ritardo del ciclo asyncio: un compito che dorme 5 ms; se si sveglia tardi, il ciclo era fermo.
    Piu' i tempi del giro CAN e dell'IMU (Moteus.ciclo) e i lavori del thread della black box."""

    def __init__(self):
        self.gc = collections.deque(maxlen=100)        # (t_inizio, t_fine, generazione)
        self.sentinella = collections.deque(maxlen=100) # (t, ritardo_ms)
        self.asyncio = collections.deque(maxlen=100)    # (t, ritardo_ms)
        self.bb = collections.deque(maxlen=100)         # (t_inizio, t_fine) lavori di scrittura
        self.bb_parti = collections.deque(maxlen=100)   # 1 dic: (t_inizio, t_fine, {parte: ms}) dei salvataggi
        self.http = collections.deque(maxlen=100)       # 1 dic: (t_inizio, t_fine, byte) file mandati alla GUI
        self._gc_t0 = None
        self.t_report = 0.0
        try:
            gc.callbacks.append(self._gc_cb)
        except Exception:
            pass
        threading.Thread(target=self._sentinella, daemon=True).start()

    def _gc_cb(self, fase, info):
        try:
            if fase == "start":
                self._gc_t0 = time.monotonic()
            elif self._gc_t0 is not None:
                t1 = time.monotonic()
                if t1 - self._gc_t0 > 0.002:
                    self.gc.append((self._gc_t0, t1, info.get("generation")))
                self._gc_t0 = None
        except Exception:
            pass

    def _sentinella(self):
        while True:
            try:
                t = time.monotonic()
                time.sleep(0.005)
                ritardo = time.monotonic() - t - 0.005
                if ritardo > 0.010:
                    self.sentinella.append((t, ritardo * 1000))
            except Exception:
                time.sleep(1.0)

    async def ritardo_asyncio(self):
        while True:
            try:
                t = time.monotonic()
                await asyncio.sleep(0.005)
                ritardo = time.monotonic() - t - 0.005
                if ritardo > 0.010:
                    self.asyncio.append((t, ritardo * 1000))
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(1.0)

    def rapporto(self, t0, t1, sorgente):
        """Testo con quello che e' successo tra t0 e t1 (monotonic). Non solleva mai eccezioni."""
        try:
            a, b = t0 - 0.05, t1 + 0.01

            def dentro(x0, x1):
                return x1 >= a and x0 <= b

            parti = []
            g = [f"gen{gen} {(x1 - x0) * 1000:.0f} ms (a {(x0 - t0) * 1000:+.0f})"
                 for x0, x1, gen in list(self.gc) if dentro(x0, x1)]
            parti.append("GC: " + (", ".join(g) if g else "nessuno"))
            sn = [f"{r:.0f} ms (a {(x - t0) * 1000:+.0f})" for x, r in list(self.sentinella) if dentro(x, x + r / 1000)]
            parti.append("thread sentinella in ritardo: " + (", ".join(sn) if sn else "no (GIL libero)"))
            la = [f"{r:.0f} ms (a {(x - t0) * 1000:+.0f})" for x, r in list(self.asyncio) if dentro(x, x + r / 1000)]
            parti.append("ciclo asyncio fermo: " + (", ".join(la) if la else "no"))
            w = [f"{(x1 - x0) * 1000:.0f} ms (a {(x0 - t0) * 1000:+.0f})" for x0, x1 in list(self.bb) if dentro(x0, x1)]
            parti.append("scrittura black box: " + (", ".join(w) if w else "no"))
            # 1 dic: l'ultimo salvataggio prima del giro lento, a pezzi (csv, zip, fsync), e i file mandati alla GUI
            prima = [x for x in list(self.bb_parti) if x[0] <= b]
            if prima:
                x0, x1, pz = prima[-1]
                parti.append(f"ultimo salvataggio: a {(x0 - t0) * 1000:+.0f} ms, finito a {(x1 - t0) * 1000:+.0f} ms ("
                             + ", ".join(f"{k} {v:.0f} ms" for k, v in pz.items()) + ")")
            h = [f"{n_ // 1024} kB {(x1 - x0) * 1000:.0f} ms (a {(x0 - t0) * 1000:+.0f})"
                 for x0, x1, n_ in list(self.http) if x1 >= t0 - 0.5 and x0 <= b]
            parti.append("file alla GUI: " + (", ".join(h) if h else "no"))
            tg = getattr(sorgente, "tempi", None)
            if tg:
                def pezzo(nome):
                    i, f = tg.get(nome + "_inizio"), tg.get(nome + "_fine")
                    if i is None or i < a:
                        return f"{nome}: non partito"
                    if f is None or f < i:
                        return f"{nome}: partito a {(i - t0) * 1000:+.0f} ms, mai finito"
                    return f"{nome}: {(f - i) * 1000:.0f} ms (a {(i - t0) * 1000:+.0f})"
                parti.append(pezzo("giro_can") + ", " + pezzo("imu"))
            return "; ".join(parti)
        except Exception as e:
            return f"rapporto non riuscito ({e})"


DIAG = Diagnosi()


class BlackBox:
    """Buffer circolare + registrazione in un thread separato.
    La registrazione scrive direttamente nello zip finale, a pezzi: ogni BB_AGGIORNA_S aggiunge
    control_NNNN.csv, sys_NNNN.csv, events_NNNN.csv (ognuno con intestazione). Per avere il file
    intero basta concatenare i pezzi in ordine. Alla chiusura: meta_fine.json (motivi)."""

    def __init__(self, cicli_s=100):
        os.makedirs(BB_DIR, exist_ok=True)
        self.ring = collections.deque(maxlen=int(BB_PRIMA_S * cicli_s))
        self.ring_sys = collections.deque(maxlen=int(BB_PRIMA_S) + 5)
        self.ring_ev = collections.deque(maxlen=2000)
        self.attiva = None          # dict: tipo ("manuale"/"auto"/"run"), nome, fino_a, motivi
        self.ultimo_file = ""
        self.q = queue.Queue()
        threading.Thread(target=self._scrittore, daemon=True).start()

    def _scrittore(self):
        while True:
            lavoro = self.q.get()
            t = time.monotonic()
            try:
                lavoro()
            except Exception as e:
                print(f"Black box: errore di scrittura ({e})", flush=True)
            DIAG.bb.append((t, time.monotonic()))

    def file(self):
        try:
            return sorted(f for f in os.listdir(BB_DIR) if f.endswith(".zip"))
        except OSError:
            return []

    # ---- dati
    def riga(self, r):
        r = tuple(r)    # 6 dic: tupla di numeri e testo = non seguita dal garbage collector (pulizia 110 -> pochi ms)
        self.ring.append(r)
        if self.attiva:
            self.attiva["righe"].append(r)

    def riga_sys(self, r):
        r = tuple(r)
        self.ring_sys.append(r)
        if self.attiva:
            self.attiva["righe_sys"].append(r)

    def evento(self, t_pi, t_mac, tipo, testo):
        e = (t_pi, t_mac, tipo, testo)
        self.ring_ev.append(e)
        if self.attiva:
            self.attiva["eventi"].append(e)

    # ---- avvio / arresto
    def _apri(self, tipo, nome, meta, cfg, prima_s=None):
        percorso = os.path.join(BB_DIR, nome + ".zip")
        righe, righe_sys = list(self.ring), list(self.ring_sys)
        if prima_s is not None:             # solo gli ultimi prima_s secondi (il buffer e' a BB_HZ righe/s)
            righe = righe[-int(prima_s * BB_HZ):]
            righe_sys = righe_sys[-int(prima_s) - 2:]
        reg = {"tipo": tipo, "nome": nome, "zip": percorso, "fino_a": None, "parte": 0,
               "t_svuota": time.monotonic(),
               "righe": righe, "righe_sys": righe_sys, "eventi": list(self.ring_ev),
               "motivi": []}
        self.attiva = reg
        self.ultimo_file = nome + ".zip"

        def prepara():
            with BB_LOCK:
                with zipfile.ZipFile(percorso, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                    z.writestr(f"{nome}/meta.json", json.dumps(meta, indent=2))
                    z.writestr(f"{nome}/config/moteus_parametri_letti.json",
                               json.dumps({str(k): v for k, v in cfg.items()}, indent=2))
                    z.writestr(f"{nome}/LEGGIMI.txt",
                               "I dati sono a pezzi di 5 s: control_0001.csv, control_0002.csv, ... "
                               "(stessa intestazione). Concatenarli in ordine.\n")
        self.q.put(prepara)
        self.svuota()

    def svuota(self, fine=None):
        """Aggiunge allo zip le righe accumulate (nel thread di scrittura)."""
        reg = self.attiva
        if not reg:
            return
        righe, righe_sys, eventi = reg["righe"], reg["righe_sys"], reg["eventi"]
        reg["righe"], reg["righe_sys"], reg["eventi"] = [], [], []
        reg["t_svuota"] = time.monotonic()
        reg["parte"] += 1
        n, nome, percorso = reg["parte"], reg["nome"], reg["zip"]

        def scrivi():
            t_a = time.monotonic()
            BB_CSV[0] = t_a                         # 2 dic: intanto niente stato alla GUI (INVIO_BB_MAX_S)
            pezzi = []
            for base, intest, dati in (("control", INTESTAZIONE, righe), ("sys", INTESTAZIONE_SYS, righe_sys),
                                       ("events", ["t_pi", "t_mac", "tipo", "testo"], eventi)):
                if dati:
                    buf = io.StringIO()
                    w = csv.writer(buf)
                    w.writerow(intest)
                    for i, r in enumerate(dati):
                        w.writerow([_fmt(x) for x in r])
                        if i % BB_LOTTO == BB_LOTTO - 1:
                            time.sleep(0.004)       # lascia il processore al ciclo di controllo
                    pezzi.append((f"{nome}/{base}_{n:04d}.csv", buf.getvalue()))
            if fine is not None:
                pezzi.append((f"{nome}/meta_fine.json", json.dumps(fine, indent=2)))
            BB_CSV[0] = 0.0
            if not pezzi:
                return
            t_b = time.monotonic()
            with BB_LOCK:
                with zipfile.ZipFile(percorso, "a", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                    inizio = z.start_dir     # da qui in poi lo zip viene riscritto
                    for nome_f, testo in pezzi:
                        z.writestr(nome_f, testo)
                BB_STABILE[nome + ".zip"] = inizio
            t_c = time.monotonic()
            # 25 nov: su disco subito (nel thread di scrittura, non nel ciclo). Prima lo spegnimento dal pulsante
            # perdeva gli ultimi secondi (i dati erano ancora solo in memoria: zip con una coda di zeri).
            try:
                fd = os.open(percorso, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError:
                pass
            t_d = time.monotonic()
            DIAG.bb_parti.append((t_a, t_d, {"csv": (t_b - t_a) * 1000, "zip": (t_c - t_b) * 1000,
                                             "fsync": (t_d - t_c) * 1000}))
            if fine is not None:
                print(f"Black box salvata: {percorso}", flush=True)
        self.q.put(scrivi)

    def chiudi(self):
        reg = self.attiva
        if not reg:
            return
        self.svuota(fine={"motivi": reg["motivi"], "fine_t_pi": time.time(), "parti": reg["parte"] + 1})
        self.attiva = None

    def avvia_manuale(self, nome, meta, cfg):
        if self.attiva:                     # una registrazione in corso diventa manuale
            self.attiva["tipo"], self.attiva["fino_a"] = "manuale", None
            return
        self._apri("manuale", nome, meta, cfg)

    def ferma_manuale(self, armato=False):
        if self.attiva and self.attiva["tipo"] == "manuale":
            if armato and BB_RUN_ARM:        # da armato la registrazione della sessione continua
                self.attiva["tipo"] = "run"
            else:
                self.chiudi()

    def avvia_run(self, nome, meta, cfg):
        """All'ARM: registra tutta la sessione (piu' i BB_PRIMA_RUN_S secondi prima)."""
        if self.attiva:
            if self.attiva["tipo"] == "auto":
                self.attiva["tipo"], self.attiva["fino_a"] = "run", None
            return
        self._apri("run", nome, meta, cfg, prima_s=BB_PRIMA_RUN_S)

    def fine_run(self, ora):
        """Ritorno in sola lettura: la registrazione della sessione chiude dopo BB_DOPO_S."""
        if self.attiva and self.attiva["tipo"] == "run":
            self.attiva["tipo"], self.attiva["fino_a"] = "auto", ora + BB_DOPO_S

    def automatico(self, nome, meta, cfg, motivo, ora):
        if self.attiva is None:
            self._apri("auto", nome, meta, cfg)
        reg = self.attiva
        reg["motivi"].append(motivo)
        if reg["tipo"] == "auto":
            reg["fino_a"] = ora + BB_DOPO_S

    def periodico(self, ora, rinvia=False):
        """Ogni secondo circa: chiude le registrazioni automatiche finite, ogni BB_AGGIORNA_S scrive.
        1 dic: con rinvia (spinta/caduta/impatto) si aspetta, al massimo BB_RINVIO_MAX_S oltre il solito."""
        reg = self.attiva
        if reg and rinvia and ora - reg["t_svuota"] < BB_AGGIORNA_S + BB_RINVIO_MAX_S:
            return
        if reg:
            if reg["tipo"] == "auto" and ora > reg["fino_a"]:
                self.chiudi()
            elif ora - reg["t_svuota"] >= BB_AGGIORNA_S:
                self.svuota()


class FileHandler(http.server.BaseHTTPRequestHandler):
    """Solo lettura: /index.json e i file .zip della black box."""

    def do_GET(self):
        if self.path == "/index.json":
            try:
                with BB_LOCK:
                    elenco = [{"nome": f, "byte": os.path.getsize(os.path.join(BB_DIR, f)),
                               "stabile": BB_STABILE.get(f, 0)}
                              for f in sorted(os.listdir(BB_DIR)) if f.endswith(".zip")]
            except OSError:
                elenco = []
            dati = json.dumps(elenco).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(dati)))
            self.end_headers()
            self.wfile.write(dati)
            return
        nome = self.path.lstrip("/")
        if re.fullmatch(r"[A-Za-z0-9_.\-]+\.zip", nome) and os.path.isfile(os.path.join(BB_DIR, nome)):
            p = os.path.join(BB_DIR, nome)
            da = 0
            m = re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range", ""))
            if m:
                da = int(m.group(1))
            t_w = time.monotonic()          # 1 dic: in frenata si aspetta (al massimo BB_RINVIO_MAX_S)
            while BB_FRENATA[0] and time.monotonic() - t_w < BB_RINVIO_MAX_S:
                time.sleep(0.05)
            t_h = time.monotonic()
            with BB_LOCK:                   # copia coerente anche se la registrazione e' in corso
                with open(p, "rb") as f:
                    f.seek(da)
                    dati = f.read()
            self.send_response(206 if m else 200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(dati)))
            self.end_headers()
            self.wfile.write(dati)
            DIAG.http.append((t_h, time.monotonic(), len(dati)))
            return
        self.send_error(404)

    def log_message(self, *args):
        pass


def avvia_server_file():
    srv = http.server.ThreadingHTTPServer(("0.0.0.0", PORTA_FILE), FileHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


# ------------------------------------------------------ stato e logica -----
class Stato:
    def __init__(self, cfg, cfg_diff, simulato):
        self.cfg, self.cfg_diff, self.simulato = cfg, cfg_diff, simulato
        self.ultimo = {}                              # ultima lettura valida per ID
        self.muto = {m: CICLI_MUTO for m in IDS}      # risposte mancate di fila
        self.t_risposta = {m: -1e9 for m in IDS}      # ora dell'ultima risposta
        self.enc_prec = {}                            # ID -> (tempo, posizione) per il controllo dei salti
        self.enc_anomalo = set()
        self.enc_motivo = {}                          # ID -> "salto" / "lettura bloccata" (ultima anomalia encoder)
        self.enc_fermo = {}                           # ID -> (lettura, da quando non cambia)
        self.enc_errori = {}                          # ID -> testo: errore encoder da armato, ARM bloccato finche'
                                                      # quel moteus non si spegne (riferimento forse spostato di 36 gradi)
        self.t_limite_temp = {}                       # ID -> da quando il codice 100 e' attivo
        self.perse = []                               # (tempo, ID) delle risposte perse
        self.ritardi = []                             # tempi dei giri senza nessuna risposta (ritardo del Pi)
        self.pj3, self.pj3_ris = None, None           # prova del joint 3 in corso, ultimi risultati
        # 25 nov: config di prova scritta dal Pi, modalita' dinamica, test di caduta, peso per zampa
        self.conf_prova = {}                          # ID -> {nome: valore} diversi dal riferimento
        self.conf_coda = []                           # (ID, nome, valore) da scrivere appena in sola lettura
        self.conf_esito, self.conf_usata = "", False
        self.conf_parziale = {}                       # esiti dei moteus gia' scritti (uno per giro)
        self.allarme = None                           # 25 nov: ultima reazione automatica (finestra rossa nella GUI)
        self.dinamica = False
        self.caduta, self.caduta_ris = None, []       # test di caduta in corso, risultati della sessione
        self.salto_ok_cm = 0                          # 27 nov: salto piu' alto riuscito in questa sessione del server
        self.corri_ok = 0                             # 30 nov: livello di corsa piu' alto riuscito (sessione del server)
        self.corri_tieni_t = None                     # 30 nov: ultimo "corri_tieni" dalla GUI
        self.peso, self.peso_ris = None, None         # taratura del peso per zampa
        try:
            with open(TARATURE_FILE) as f:
                self.peso_ris = (json.load(f) or {}).get("peso")
        except Exception:
            pass
        self.conf_rileggi = set()                     # moteus spariti (forse spenti): config da riscrivere
        if CONF_AUTO:                                 # config atterraggio: si scrive sempre all'avvio (cosi' la
            self.conf_coda = [(mid, nome, v) for mid in IDS for nome, v in self.conf_voluta(mid).items()]
            self.conf_esito = "scrivo la config atterraggio (kd 240, J3 900 W)"   # si sa cosa c'e' davvero)
        else:
            for mid in IDS:                           # valori di prova rimasti nei moteus (server riavviato)?
                for nome in CONF_PROVA_NOMI:
                    v = (cfg.get(mid) or {}).get(nome)
                    if v is not None and not uguali(v, float(CONFIG_COMUNE[nome])):
                        self.conf_coda.append((mid, nome, float(CONFIG_COMUNE[nome])))
            if self.conf_coda:
                self.conf_esito = f"trovati {len(self.conf_coda)} valori di prova nei moteus: li rimetto come sempre"
        self.t_gc = time.monotonic()                  # ultima pulizia completa della memoria
        self.trotto = None                            # trotto o passo sul posto in corso
        self.trotto_par = dict(TROTTO_DEFAULT)
        self.controlli_memo = {}                      # 27 nov: risultati di _trotto_controlla (calcolo puro)
        self.trotto_attesa = None                     # 27 nov: trotto in curva in attesa del controllo pose (thread)
        self.metodi_ris = None                        # ultima prova del metodo di comando        # parametri attuali (anche a trotto fermo)
        self.trotto_ris = None                        # riassunto dell'ultimo trotto
        self.attrito_ris = None                       # ultima taratura dell'attrito dei joint 3
        try:
            with open(ATTRITO_FILE) as f:
                self.attrito_ris = json.load(f)
        except Exception:
            pass
        self.durate = collections.deque(maxlen=2000)  # durate del giro CAN (ultimi ~5 s)
        self.periodi = collections.deque(maxlen=2000) # periodo completo del ciclo
        self.cicli_t = collections.deque()

        self.fase = LETTURA
        self.proprietario = None                      # la connessione GUI che ha armato
        self.t_heartbeat = 0.0
        self.esclusi = {}                             # ID -> motivo (anomalia, reazione A)
        self.t_v_fuori = None                         # 25 nov: da quando la batteria e' fuori limite
        self.t_pos_fuori = {}                         # ID -> da quando e' fuori dai limiti di posizione
        self.enc_nan = {}                             # ID -> letture non valide di fila
        self.reazione_rimandata = None                # motivo di una seduta rimandata a fine atterraggio
        self.t_protetto = None
        self.accuccianti = set()                      # ID che stanno tornando a riposo
        self.t_accuccia = 0.0
        self.stop_una_volta = set()                   # ID a cui mandare lo stop al prossimo ciclo
        self.t_stallo = -99.0                         # ultimo giro del ciclo oltre STALLO_S
        self.ripresa, self.t_ripresa = set(), -99.0   # moteus riportati fuori dal timeout dopo uno stallo
        self.evento = "Avviato in sola lettura"
        self.t_config = time.monotonic()

        self.imu = None
        self.verso = None                             # prova del verso in corso
        self.verso_risultati = {}                     # ID -> dict con la risposta
        self.micro = None                             # stato del micro-movimento in corso
        self.cal = None                               # calibrazione dei giunti (zeri, versi)
        self.cal_info = "manca: servono la prova del verso e l'allineamento degli zeri"
        self.giunti = {}                              # ID -> bersaglio in giri, vel, controllo blocco
        self.micro_esito = None                       # (ok, dettaglio, ora) dell'ultimo micro-movimento
        self.home = None                              # homing in corso
        self.home_esito = None                        # (ok, dettaglio, ora) dell'ultimo homing
        self.pos_accensione = {}                      # ID -> prima posizione letta (giri)
        self.ik = None                                # modalita' corpo in corso
        self.errori_ciclo = 0                         # cicli finiti con un'eccezione del trasporto
        self.t_ciclo = time.monotonic()               # fine dell'ultimo ciclo completato
        self.seduta = None                            # STOP da in piedi: seduta coordinata in corso
        self.policy = None                            # 6 dic: Modalita' Policy (astra_policy.Controllore)
        if astra_policy is not None:
            try:
                self.policy = astra_policy.Controllore(self, ik_segno=IK_SEGNO)
            except Exception as e:
                print(f"Modalita' Policy non avviata: {e}", flush=True)
        self.ultimi_cmd = {}                          # comandi dell'ultimo ciclo (per la black box)
        self.delta_mac = None                         # orologio del Mac - orologio del Pi
        self.fault_visti = set()
        self.bb = BlackBox(cicli_s=BB_HZ)
        self.t_bb_riga = 0.0
        self.t_bb = 0.0
        try:
            with open(os.path.abspath(__file__), "rb") as f:
                self.versione = hashlib.sha256(f.read()).hexdigest()[:12]
        except OSError:
            self.versione = "?"

        # Ogni scheda misura la tensione con una sua taratura (fino a ~1 V di differenza
        # a motori fermi): si memorizza lo scarto di ognuna dalla media a riposo.
        self.v_campioni = {m: [] for m in IDS}
        self.v_offset = None
        self.v_spread = None          # differenza netta tra moteus fermi, ultimo ciclo
        self.t_v_ko = None            # da quando la differenza e' oltre soglia
        self.sistema = Sistema()
        self.sys_cache = self.sistema.leggi()
        self.sys_t = 0.0

    @property
    def armato(self):
        return self.fase != LETTURA

    def dici(self, testo, tipo="evento"):
        self.evento = testo
        print(testo, flush=True)
        self.bb.evento(_t(time.time()), _t(self.ora_mac()), tipo, testo)

    # ---- orologio e black box
    def ora_mac(self):
        """Ora del Mac (il Pi senza internet non ha l'ora giusta), se nota."""
        return None if self.delta_mac is None else time.time() + self.delta_mac

    def nome_file(self, motivo):
        t = self.ora_mac()
        base = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(t if t else time.time()))
        pulito = re.sub(r"[^A-Za-z0-9]+", "-", motivo)[:30].strip("-")
        return f"blackbox_{base}{'' if t else '_orapi'}_{pulito}"

    def meta(self, motivo):
        return {"motivo": motivo, "inizio_t_pi": time.time(), "inizio_t_mac": self.ora_mac(),
                "versione_server": self.versione, "simulato": self.simulato, "fase": self.fase,
                "nota": "t_mac vuoto se il Mac non ha ancora mandato l'ora",
                "parametri": {"ACCUCCIA_COPPIA_NM": ACCUCCIA_COPPIA_NM, "T_ACCUCCIA": T_ACCUCCIA,
                              "T_ARM_AVVISO": T_ARM_AVVISO, "MICRO_DELTA_gradi": MICRO_DELTA * 360, "MICRO_VEL": MICRO_VEL},
                "sezioni_vuote": CAMPI_VUOTI + ["servo_stats"]}

    def bb_auto(self, motivo, subito=False):
        self.bb.evento(_t(time.time()), _t(self.ora_mac()), "salvataggio_auto", motivo)
        self.bb.automatico(self.nome_file(motivo), self.meta(motivo), self.cfg, motivo, time.monotonic())
        if subito and self.bb.attiva and time.monotonic() - self.bb.attiva["t_svuota"] > 0.5:
            self.bb.svuota()                  # 25 nov: anomalia -> i dati di quel momento vanno su disco subito

    def bb_manuale(self, avvia):
        if avvia:
            self.bb.avvia_manuale(self.nome_file("manuale"), self.meta("manuale"), self.cfg)
            self.dici("Black box: registrazione avviata", "blackbox")
        else:
            self.dici("Black box: registrazione fermata", "blackbox")
            self.bb.ferma_manuale(self.armato)

    def marker(self, testo):
        self.dici("Marker: " + (testo or "(senza testo)"), "marker")

    def registra_bb(self, durata, periodo=None):
        ora = time.monotonic()
        BB_FRENATA[0] = self.in_frenata()                # 1 dic: niente salvataggi e invii di file in frenata
        if (ora - self.t_bb_riga < 1.0 / BB_HZ - 0.0005
                and not (self.policy is not None and self.policy.pace_attivo())):   # BB_HZ; 8 Dec: PACE every cycle
            return
        self.t_bb_riga = ora
        mancanti = sum(1 for m in IDS if self.muto[m] > 0)
        r = [_t(time.time()), _t(self.ora_mac()), self.fase, durata * 1000, mancanti,
             None if periodo is None else periodo * 1000]
        vl, al = [], []
        for m in IDS:
            c = self.ultimi_cmd.get(m, ("leggi",))
            u = self.ultimo.get(m, {}) if self.muto[m] == 0 else {}
            p = c[2] if len(c) > 2 else None
            r += [c[0], c[1] if len(c) > 1 else None, p.get("maximum_torque") if p else None]
            r += [u.get(k) for k in ("mode", "fault", "pos", "vel", "torque", "q_A", "voltage",
                                     "temp", "power", "enc_pos", "enc_vel", "enc_valid")]
            if p and c[0] == "pos":                    # 7 dic: guadagni e limiti mandati davvero
                kd = p.get("kd_scale")
                r += [p.get("kp_scale"), None if kd is None else kd * KD_RIF / self.kd_cfg(m)]
                vl.append(p.get("velocity_limit"))
                al.append(p.get("accel_limit"))
            else:
                r += [None, None]
        imu = self.imu or {}
        r += [imu.get(k) for k in CAMPI_IMU]
        reg = self.policy.registro if self.policy_attiva() else None
        if reg and len(reg) == len(CAMPI_VUOTI):       # 6 dic: policy. 7 dic: fase e cursore di questo giro
            r += [reg[0], self.policy.etichetta() or reg[1], reg[2], reg[3], reg[4]]
        elif self.policy_attiva():                     # 7 dic: anche prima del primo passo (rampa, guadagni)
            r += [None, self.policy.etichetta(), None, None, None]
        else:
            r += [None] * len(CAMPI_VUOTI)
        r += [(vl[0] if all(x == vl[0] for x in vl) else "var") if vl else None,
              (al[0] if all(x == al[0] for x in al) else "var") if al else None]
        self.bb.riga(r)
        if ora - self.t_bb > 1.0:
            self.t_bb = ora
            s = self.sys_cache
            snap_sys = self.sistema_corrente()
            self.bb.riga_sys([_t(time.time()), _t(self.ora_mac()), s.get("cpu"), s.get("pi_temp"),
                              snap_sys["voltage"], snap_sys["current"], snap_sys["power"],
                              len(self.cicli_t) / 2.0, len(self.perse)])
            self.bb.periodico(ora, rinvia=BB_FRENATA[0])

    def sistema_corrente(self):
        volt = [self.ultimo[m]["voltage"] for m in IDS if m in self.ultimo and self.ultimo[m]["voltage"] is not None]
        pot = [self.ultimo[m]["power"] for m in IDS if m in self.ultimo and self.ultimo[m]["power"] is not None]
        v_media = sum(volt) / len(volt) if volt else None
        p_tot = sum(pot) if len(pot) == 12 else None
        return {"voltage": v_media, "power": p_tot,
                "current": (p_tot / v_media) if (p_tot is not None and v_media) else None}

    # ---- letture
    def e_muto(self, m):
        """Moteus muto: almeno CICLI_MUTO risposte mancate di fila e MUTO_S senza risposte."""
        return self.muto[m] >= CICLI_MUTO and time.monotonic() - self.t_risposta[m] >= MUTO_S

    def registra(self, letture, durata, imu=None):
        ora = time.monotonic()
        # 2 dic: finestra del giro CAN in cui sono state prese queste letture (controllo dei salti encoder)
        t_ini, t_fin = getattr(self, "t_can", (None, None)) or (None, None)
        if not (isinstance(t_ini, float) and isinstance(t_fin, float) and t_ini <= t_fin <= ora + 1e-3
                and ora - t_ini < 1.0):
            t_ini = t_fin = None
        self.imu = imu
        # Giro senza nessuna risposta e piu' lungo dell'attesa: e' il Pi che ha letto in ritardo
        # (16 nov: un giro da 24-87 ms ogni minuto o due, 12 "perse" tutte insieme), non 12 moteus
        # che non rispondono. Si conta a parte; per la sicurezza (muto) vale come prima.
        ritardo = not letture and durata >= CICLO_TIMEOUT_S
        if ritardo:
            self.ritardi.append(ora)
        for mid in IDS:
            l = letture.get(mid)
            if l is None:
                self.muto[mid] += 1
                if not ritardo:
                    self.perse.append((ora, mid))
                if self.e_muto(mid):          # forse si e' spento: si ricontrolla quando torna
                    self.conf_rileggi.add(mid)  # 25 nov: se si e' riacceso ha kd 45 / 500 W: si riscrive la config
                    self.pos_accensione.pop(mid, None)
                    if self.fase == LETTURA and self.enc_errori.pop(mid, None):
                        print(f"Moteus {mid} spento: errore encoder azzerato", flush=True)
                continue
            self.muto[mid] = 0
            self.t_risposta[mid] = ora
            self.ultimo[mid] = l
            p0 = l.get("pos")
            if mid not in self.pos_accensione and p0 is not None and math.isfinite(p0):
                self.pos_accensione[mid] = p0
            # encoder: posizione non valida o salto impossibile tra due letture
            p = l["pos"]
            if p is None or math.isnan(p):
                self.enc_nan[mid] = self.enc_nan.get(mid, 0) + 1
                if self.enc_nan[mid] >= ENC_NAN_CICLI:          # 25 nov: una sola lettura non valida non basta
                    self.enc_anomalo.add(mid)
            else:
                self.enc_nan[mid] = 0
                prec = self.enc_prec.get(mid)
                v_ora = l.get("vel")
                if prec and ora > prec[0] and abs(p - prec[1]) / (ora - prec[0]) > self._vel_enc(mid):
                    # 2 dic (caduta nel trotto 11:24:43): le letture sono prese durante il giro CAN, non quando il
                    # server le elabora. Con il ciclo bloccato 75 ms dopo la lettura, 15 gradi veri in ~80 ms
                    # sembravano fatti in 13 ms. Il tempo tra due letture sta in [inizio giro ora - fine giro prima,
                    # fine giro ora - inizio giro prima]: lo spostamento e' spiegato se la velocita' letta lo
                    # copre per un tempo in quell'intervallo (mai piu' severo di prima: dt_ e' dentro).
                    dt_ = ora - prec[0]
                    t0p, t1p = prec[3], prec[4]
                    dt_max = max(dt_, t_fin - t0p) if (t0p is not None and t_fin is not None) else dt_
                    dt_min = min(dt_, max(1e-4, t_ini - t1p)) if (t1p is not None and t_ini is not None) else dt_
                    dt_max = min(dt_max, dt_ + ENC_DT_EXTRA_MAX_S)
                    dp = p - prec[1]
                    vv = [v for v in (prec[2], v_ora) if v is not None and math.isfinite(v)]
                    vm = (sum(vv) / len(vv)) if vv else 0.0
                    a_lo, a_hi = sorted((vm * dt_min, vm * dt_max))
                    atteso = min(max(dp, a_lo), a_hi)            # il piu' vicino a dp nell'intervallo
                    scarto = abs(dp - atteso) * 360.0
                    spiegato = (bool(vv) and abs(dp) / dt_max <= VEL_ENC_ASSOLUTO
                                and scarto <= max(ENC_SCARTO_DEG, ENC_SCARTO_FRAZ * abs(dp) * 360.0))
                    if not spiegato and self._salto_in_frenata(dp, dt_max, vv):
                        tl = self.caduta.setdefault("enc_tollerati", {})     # movimento vero all'impatto: si annota
                        tl[mid] = max(tl.get(mid, 0), round(abs(dp) * 360.0))
                    elif not spiegato:
                        self.enc_anomalo.add(mid)
                        self.enc_motivo[mid] = (f"salto di {abs(dp) * 360:.0f} gradi "
                                                f"(la velocita' del moteus ne spiega {abs(atteso) * 360:.0f}, "
                                                f"{dt_max * 1000:.0f} ms)")
                self.enc_prec[mid] = (ora, p, v_ora if v_ora is not None and math.isfinite(v_ora) else None,
                                      t_ini, t_fin)
                fz = self.enc_fermo.get(mid)
                if fz is None or p != fz[0]:
                    self.enc_fermo[mid] = (p, ora)
                else:
                    cmd = self.ultimi_cmd.get(mid)
                    ks = cmd[2].get("kp_scale") if cmd and len(cmd) > 2 else None
                    rigido = ks is None or ks >= ENC_FERMO_KP_MIN
                    if (self.fase == ARMATO and cmd and cmd[0] == "pos" and rigido and ora - fz[1] >= ENC_FERMO_S
                            and abs(l.get("torque") or 0.0) >= ENC_FERMO_NM
                            and abs(cmd[1] - p) * 360.0 >= ENC_FERMO_ERR):
                        self.enc_anomalo.add(mid)
                        self.enc_motivo[mid] = "lettura bloccata"
            # codice 100: il moteus sta tagliando la coppia per temperatura
            if l["fault"] == CODICE_LIMITE_TEMP and l["mode"] != MODO_FAULT:
                self.t_limite_temp.setdefault(mid, ora)
            else:
                self.t_limite_temp.pop(mid, None)
        volt_ = [self.ultimo[m]["voltage"] for m in IDS if self.muto[m] == 0 and m in self.ultimo
                 and self.ultimo[m].get("voltage") is not None]
        if volt_:
            vm_ = sum(volt_) / len(volt_)
            if V_MIN <= vm_ <= V_MAX:
                self.t_v_fuori = None
            elif self.t_v_fuori is None:
                self.t_v_fuori = ora
        for m in IDS:
            lo, hi = LIMITI[m]
            pp = (self.ultimo.get(m) or {}).get("pos")
            if self.muto[m] == 0 and pp is not None and not math.isnan(lo) and not (lo <= pp <= hi):
                self.t_pos_fuori.setdefault(m, ora)
            else:
                self.t_pos_fuori.pop(m, None)
        self.perse = [(t, m) for t, m in self.perse if ora - t < FINESTRA_PERSE_S]
        self.ritardi = [t for t in self.ritardi if ora - t < FINESTRA_PERSE_S]
        self.durate.append(durata)
        self.cicli_t.append(ora)
        while self.cicli_t and ora - self.cicli_t[0] >= 2.0:
            self.cicli_t.popleft()
        if self.v_offset is None and len(letture) == 12 and all(
                l["mode"] == MODO_STOP and l["voltage"] is not None for l in letture.values()):
            for m in IDS:
                if letture[m].get("completa", True):
                    self.v_campioni[m].append(letture[m]["voltage"])
            if min(len(c) for c in self.v_campioni.values()) >= V_TARATURA_CICLI // 12:
                medie = {m: sum(c) / len(c) for m, c in self.v_campioni.items()}
                media = sum(medie.values()) / 12
                self.v_offset = {m: medie[m] - media for m in IDS}
        if self.v_offset is not None:
            fermi = [m for m in IDS if self.muto[m] == 0 and self.ultimo[m]["mode"] == MODO_STOP
                     and self.ultimo[m]["voltage"] is not None]
            if len(fermi) >= 2:
                netti = [self.ultimo[m]["voltage"] - self.v_offset[m] for m in fermi]
                self.v_spread = max(netti) - min(netti)
            else:
                self.v_spread = None
            if self.v_spread is not None and self.v_spread > V_SPREAD_MAX:
                self.t_v_ko = self.t_v_ko or ora
            else:
                self.t_v_ko = None

    def _soglie(self):
        fault = [c.get("servo.fault_temperature") for c in self.cfg.values() if c]
        margin = [c.get("servo.temperature_margin") for c in self.cfg.values() if c]
        fault = min([f for f in fault if f is not None], default=75.0)
        margin = max([m for m in margin if m is not None], default=25.0)
        return fault, margin

    def tmax(self):
        t = [self.ultimo[m]["temp"] for m in IDS if m in self.ultimo and self.ultimo[m]["temp"] is not None]
        return max(t) if t else None

    # ---- anomalie di un singolo moteus (reazione A)
    def anomalia(self, mid):
        if self.e_muto(mid):
            return "muto"
        if mid in self.enc_anomalo:
            return "encoder: " + self.enc_motivo.get(mid, "lettura non valida")
        u = self.ultimo.get(mid)
        if u and u["mode"] == MODO_FAULT:
            return f"fault {u['fault']}"
        if u and u["mode"] == MODO_TIMEOUT:
            return "timeout"
        return ""

    # ---- problemi generali (reazione B)
    def problema_generale(self):
        ora = time.monotonic()
        if ora - self.t_heartbeat > HEARTBEAT_MAX_S:
            return "la GUI non risponde"
        t = self.tmax()
        if t is not None and t >= T_ACCUCCIA:
            return f"temperatura {t:.0f} °C"
        for mid, da in self.t_limite_temp.items():
            if ora - da > LIMITE_TEMP_S:
                return f"coppia tagliata per temperatura sul {mid}"
        for nome, stato, dettaglio in self.controlli():
            if stato == "fail" and nome in ("Tensione batteria", "Tensioni coerenti",
                                           "Risposte perse (10 s)", "Posizioni dentro i limiti"):
                return f"{nome}: {dettaglio}"
        return ""

    # ---- controlli mostrati nella GUI
    def ciclo_fermo_s(self):
        return time.monotonic() - self.t_ciclo

    def controlli(self):
        fault_t, margin = self._soglie()
        c = []
        fermo = self.ciclo_fermo_s()
        rit = len(self.ritardi)
        c.append(("Ciclo di controllo", "fail" if fermo >= CICLO_FERMO_S else "warn" if rit > RITARDI_AVVISO else "ok",
                  f"fermo da {fermo:.1f} s: riavvia il server" if fermo >= CICLO_FERMO_S
                  else (f"{rit} giri in ritardo (10 s)" if rit else "")))
        tp = (getattr(self, "sys_cache", None) or {}).get("pi_temp")
        if tp is not None:
            c.append(("Temperatura Pi", "fail" if tp >= PI_TEMP_FAIL else "warn" if tp >= PI_TEMP_AVVISO else "ok",
                      f"{tp:.0f} °C" + (" (rallenta da 80 °C)" if tp >= PI_TEMP_AVVISO else "")))
        mancanti = [str(m) for m in IDS if self.e_muto(m)]
        c.append(("Comunicazione 12/12", "ok" if not mancanti else "fail",
                  "" if not mancanti else "non rispondono: " + ", ".join(mancanti)))

        cicli = max(1, len(self.cicli_t) * FINESTRA_PERSE_S / 2.0)
        frac = len(self.perse) / (cicli * 12)
        c.append(("Risposte perse (10 s)", "ok" if not self.perse else ("fail" if frac > 0.01 else "warn"),
                  f"{len(self.perse)} perse" if self.perse else ""))

        diversi = {m: d for m, d in self.cfg_diff.items() if d}
        c.append(("Configurazione", "ok" if not diversi else "fail",
                  "; ".join(f"{m}: {d[0]}" for m, d in diversi.items())))

        volt = {m: self.ultimo[m]["voltage"] for m in IDS
                if m in self.ultimo and self.ultimo[m]["voltage"] is not None}
        if volt:
            media = sum(volt.values()) / len(volt)
            fuori_s = time.monotonic() - self.t_v_fuori if self.t_v_fuori is not None else 0.0
            if V_MIN <= media <= V_MAX and self.t_v_fuori is None:
                st_v = "ok"
            elif self.t_v_fuori is not None and fuori_s >= V_FUORI_S:
                st_v = "fail"
            else:
                st_v = "warn"                           # fuori da meno di V_FUORI_S: un calo all'impatto
            c.append(("Tensione batteria", st_v, f"{media:.1f} V" + (f" (fuori da {fuori_s:.1f} s)" if st_v != "ok" else "")))
            if self.v_offset is None:
                c.append(("Tensioni coerenti", "pending", "taratura a motori fermi in corso"))
            elif self.v_spread is None:
                c.append(("Tensioni coerenti", "ok", "meno di 2 moteus fermi"))
            else:
                ko = self.t_v_ko is not None and time.monotonic() - self.t_v_ko >= V_SPREAD_DURATA_S
                c.append(("Tensioni coerenti", "fail" if ko else "ok",
                          f"differenza {self.v_spread:.2f} V (moteus fermi)"))
        else:
            c.append(("Tensione batteria", "fail", "nessuna lettura"))
            c.append(("Tensioni coerenti", "fail", "nessuna lettura"))

        in_fault = [f"{m} (codice {self.ultimo[m]['fault']})" for m in IDS
                    if m in self.ultimo and self.ultimo[m]["mode"] == MODO_FAULT]
        c.append(("Nessun fault", "ok" if not in_fault else "fail", ", ".join(in_fault)))

        enc = sorted(self.enc_anomalo)
        if self.enc_errori:
            c.append(("Encoder plausibili", "fail", "; ".join(f"{m}: {t}" for m, t in sorted(self.enc_errori.items()))
                      + ". Controlla il cavo, poi spegni e riaccendi i moteus"))
        else:
            c.append(("Encoder plausibili", "ok" if not enc else "fail",
                      "" if not enc else "salti o letture non valide: " + ", ".join(map(str, enc))))

        t = self.tmax()
        if t is None:
            c.append(("Temperature", "fail", "nessuna lettura"))
        else:
            stato = "ok" if t < T_ARM_AVVISO else ("warn" if t < T_ACCUCCIA else "fail")
            c.append(("Temperature", stato, f"max {t:.0f} °C"))

        fuori, fuori_lungo = [], False
        for m in IDS:
            lo, hi = LIMITI[m]
            p = self.ultimo.get(m, {}).get("pos")
            if p is not None and not math.isnan(lo) and not (lo <= p <= hi):
                fuori.append(f"{m} ({p * 360:+.0f}°)")
                da = self.t_pos_fuori.get(m)
                fuori_lungo |= da is not None and time.monotonic() - da >= POS_FUORI_S
        c.append(("Posizioni dentro i limiti", "ok" if not fuori else ("fail" if fuori_lungo else "warn"),
                  ", ".join(fuori)))

        if self.micro:
            c.append(("Encoder vivi (micro-movimento)", "pending",
                      f"in corso ({len(self.micro['fatti'])}/12)"))
        elif self.micro_esito is None:
            c.append(("Encoder vivi (micro-movimento)", "pending", "si esegue da solo all'ARM"))
        else:
            ok, dettaglio, quando = self.micro_esito
            c.append(("Encoder vivi (micro-movimento)", "ok" if ok else "fail",
                      dettaglio + time.strftime(" (alle %H:%M)", time.localtime(quando))))
        c.append(self.controllo_accensione())
        if self.home:
            c.append(("Homing a zero", "pending", "in corso"))
        elif self.home_esito is None:
            c.append(("Homing a zero", "pending", "si esegue da solo dopo l'ARM e il controllo encoder"
                      if self.cal else "serve la calibrazione (prova del verso e zeri)"))
        else:
            ok, dettaglio, quando = self.home_esito
            c.append(("Homing a zero", "ok" if ok else "fail",
                      dettaglio + time.strftime(" (alle %H:%M)", time.localtime(quando))))
        return c

    def controllo_accensione(self):
        nome = "Posa di accensione"
        mancano = [m for m in IDS if m not in self.pos_accensione]
        if mancano:
            return (nome, "pending", "in attesa della prima lettura di " + ", ".join(map(str, mancano)))
        scarti = {m: (self.pos_accensione[m] - RIPOSO[m]) * 360.0 for m in IDS}
        fuori = {m: d for m, d in scarti.items() if abs(d) > ACCENSIONE_TOLL}
        if fuori:
            return (nome, "fail", ", ".join(f"{m} a {d:+.0f}° dal riposo" for m, d in sorted(fuori.items()))
                    + ": spegni i moteus e riaccendili con le gambe a riposo")
        m = max(scarti, key=lambda k: abs(scarti[k]))
        return (nome, "ok", f"12/12 entro {ACCENSIONE_TOLL:g}° dal riposo (max {m}: {scarti[m]:+.1f}°)")

    # ---- armamento
    def blocco_arm(self):
        """Motivo che impedisce di armare (non scavalcabile), oppure stringa vuota."""
        falliti = [c[0] for c in self.controlli()
                   if c[1] == "fail" and not c[0].startswith(("Encoder vivi", "Homing"))]   # si riprovano a ogni ARM
        if self.conf_coda:
            return "config di prova in scrittura, aspetta qualche secondo"
        if self.conf_rileggi:
            return ("config da riscrivere sui moteus " + ", ".join(map(str, sorted(self.conf_rileggi)))
                    + " (spariti: forse spenti e riaccesi), aspetta qualche secondo")
        return ("controlli falliti: " + ", ".join(falliti)) if falliti else ""

    def avviso_arm(self):
        """Avviso scavalcabile con la conferma esplicita, oppure stringa vuota."""
        t = self.tmax()
        if t is not None and T_ARM_AVVISO <= t < T_ACCUCCIA:
            return f"temperatura {t:.0f} °C (sopra {T_ARM_AVVISO:.0f} °C)"
        return ""

    def arma(self, chi, forza):
        if self.fase != LETTURA:
            return
        if self.ciclo_fermo_s() >= CICLO_FERMO_S:
            return self.dici("Arm rifiutato: ciclo di controllo fermo (i dati sono vecchi)")
        motivo = self.blocco_arm()
        if motivo:
            return self.dici("Arm rifiutato: " + motivo)
        avviso = self.avviso_arm()
        if avviso and not forza:
            return self.dici("Arm rifiutato: " + avviso + ", serve la conferma")
        self.fase, self.proprietario, self.t_heartbeat = ARMATO, chi, time.monotonic()
        self.esclusi, self.accuccianti = {}, set()
        self.dici("ARMATO" + (" (override: " + avviso + ")" if avviso else ""))
        if BB_RUN_ARM:
            self.bb.avvia_run(self.nome_file("run"), self.meta("run"), self.cfg)
        if MICRO_DOPO_ARM:
            self.avvia_micro()

    # ---- micro-movimento (controllo "encoder vivi", un giunto per gamba alla volta)
    def avvia_micro(self):
        if self.fase != ARMATO or self.micro:
            return
        if self.attivi():
            return self.dici("Controllo encoder non avviato: ci sono giunti attivi")
        self.micro = {"gruppi": [list(g) for g in MICRO_GRUPPI], "fatti": {}, "giunti": {},
                      "pausa_fino": None}
        self._micro_gruppo()
        self.dici("Controllo encoder in corso (micro-movimento)")

    def _micro_gruppo(self):
        mc = self.micro
        if not mc["gruppi"]:
            return self._micro_fine()
        ora = time.monotonic()
        mc["giunti"] = {m: {"fase": "andata", "t0": ora, "t_avanza": ora, "p0": self.ultimo[m]["pos"],
                            "rif": self.ultimo[m]["pos"], "verso": MICRO_VERSO.get(m, 1), "max_spost": 0.0,
                            "delta": MICRO_DELTA_GIUNTO.get(m, MICRO_DELTA)}
                        for m in mc["gruppi"].pop(0)}
        mc["pausa_fino"] = None

    def _micro_fine(self):
        fatti = self.micro["fatti"]
        self.micro = None
        falliti = {m: d for m, (ok, d) in fatti.items() if not ok}
        if falliti:
            dett = ", ".join(f"{m} ({d})" for m, d in sorted(falliti.items()))
            self.micro_esito = (False, "falliti: " + dett, time.time())
            self._allarme("controllo encoder", "controllo encoder fallito: " + dett)
            self._fine("Controllo encoder FALLITO, disarmato: " + dett)
        else:
            self.micro_esito = (True, "12/12 ok", time.time())
            self.dici("Controllo encoder ok su 12/12")
            if HOME_DOPO_ARM:
                self.avvia_homing()

    def aggiorna_micro(self):
        mc = self.micro
        if not mc or self.fase != ARMATO:
            return
        ora = time.monotonic()
        if mc["pausa_fino"] is not None:
            if ora >= mc["pausa_fino"]:
                self._micro_gruppo()
            return
        for m, g in mc["giunti"].items():
            if g["fase"] == "fatto":
                continue
            p = self.ultimo[m]["pos"]
            spost = (p - g["p0"]) * g["verso"]
            g["max_spost"] = max(g["max_spost"], spost)
            if abs(p - g["rif"]) > MICRO_AVANZA:        # il giunto si sta ancora muovendo
                g["rif"], g["t_avanza"] = p, ora
            durata = ora - g["t0"]
            fermo = ora - g["t_avanza"] > MICRO_FERMO_S
            if g["fase"] == "andata":
                arrivato = spost >= 0.9 * g["delta"]
                if arrivato or durata > MICRO_FASE_MAX_S or (durata > MICRO_FASE_MIN_S and fermo):
                    g.update(fase="ritorno", t0=ora, t_avanza=ora, rif=p)
            elif g["fase"] == "ritorno":
                tornato = abs(p - g["p0"]) <= MICRO_TORNATO
                vicino = abs(p - g["p0"]) <= 0.1 * g["delta"]
                if vicino or durata > MICRO_FASE_MAX_S or (durata > MICRO_FASE_MIN_S and fermo):
                    ok = g["max_spost"] >= MICRO_MIN and tornato
                    mc["fatti"][m] = (ok, f"mosso {g['max_spost'] * 360:.2f}°"
                                          + ("" if tornato else f", fermo a {abs(p - g['p0']) * 360:.2f}° dal via"))
                    g["fase"] = "fatto"
                    self.stop_una_volta.add(m)
        if all(g["fase"] == "fatto" for g in mc["giunti"].values()):
            mc["pausa_fino"] = ora + MICRO_PAUSA_S

    # ---- prova del verso (temporanea)
    def avvia_verso(self):
        if self.fase != ARMATO or self.micro or self.verso:
            return self.dici("Prova del verso non avviata: serve ARMATO, a controllo encoder finito")
        if self.attivi():
            return self.dici("Prova del verso non avviata: ci sono giunti attivi")
        self.verso = {"coda": list(IDS)}
        self.verso_risultati = {}
        self.dici("Prova del verso avviata (12 giunti, uno alla volta)")
        self._verso_prossimo()

    def _verso_prossimo(self):
        vs = self.verso
        if not vs["coda"]:
            self.verso = None
            return self.dici("Prova del verso finita: " + self.tabella_versi_testo())
        m = vs["coda"].pop(0)
        d = VERSO_DELTA * MICRO_VERSO.get(m, 1)     # joint 2 sinistri: dentro la corsa, in negativo
        vs.update(m=m, p0=self.ultimo[m]["pos"], d=d, fase="andata", t0=time.monotonic(), ripeti=False)

    def domanda_verso(self):
        vs = self.verso
        if not vs:
            return None
        m = vs["m"]
        vista, positivo = VERSO_ATTESO[m]
        if vs["d"] < 0:
            positivo = "orario" if positivo == "antiorario" else "antiorario"
        return {"id": m, "gamba": m // 10, "joint": m % 10, "nome_gamba": NOMI_GAMBE[m // 10],
                "gradi": vs["d"] * 360, "vista": vista, "atteso": positivo, "fase": vs["fase"],
                "fatti": len(self.verso_risultati)}

    def risposta_verso(self, r):
        vs = self.verso
        if not vs or vs["fase"] not in ("andata", "attesa") or r not in ("si", "no", "ripeti"):
            return
        m = vs["m"]
        if r == "ripeti":
            vs.update(fase="ritorno", t0=time.monotonic(), ripeti=True)
            return
        vista, positivo = VERSO_ATTESO[m]
        if r == "no":
            positivo = "orario" if positivo == "antiorario" else "antiorario"
        self.verso_risultati[m] = {"vista": vista, "positivo": positivo,
                                   "come_10_novembre": r == "si"}
        self.dici(f"Verso {m}: positivo = {positivo} visto {vista}" + ("" if r == "si" else " (DIVERSO dal 10 novembre)"),
                  "verso")
        vs.update(fase="ritorno", t0=time.monotonic(), ripeti=False)

    def aggiorna_verso(self):
        vs = self.verso
        if not vs or self.fase != ARMATO:
            return
        ora, m = time.monotonic(), vs["m"]
        p = self.ultimo[m]["pos"]
        if vs["fase"] == "andata":
            if abs(p - vs["p0"]) >= 0.8 * abs(vs["d"]) or ora - vs["t0"] > 3.0:
                vs.update(fase="attesa", t0=ora)
        elif vs["fase"] == "attesa":
            if ora - vs["t0"] > VERSO_ATTESA_MAX_S:
                vs.update(fase="ritorno", t0=ora, ripeti=False)
                vs["coda"] = []
                self.dici("Prova del verso interrotta: nessuna risposta")
        elif vs["fase"] == "ritorno":
            if abs(p - vs["p0"]) <= MICRO_TORNATO or ora - vs["t0"] > 3.0:
                self.stop_una_volta.add(m)
                if vs["ripeti"]:
                    vs.update(fase="pausa_ripeti", t0=ora)
                else:
                    vs.update(fase="pausa", t0=ora)
        elif vs["fase"] == "pausa_ripeti":
            if ora - vs["t0"] > 0.4:
                vs.update(fase="andata", t0=ora, ripeti=False)
        elif vs["fase"] == "pausa":
            if ora - vs["t0"] > 0.3:
                self._verso_prossimo()

    def tabella_versi_testo(self):
        diversi = [str(m) for m, r in sorted(self.verso_risultati.items()) if not r["come_10_novembre"]]
        return (f"{len(self.verso_risultati)}/12 risposte, diversi dal 10 novembre: "
                + (", ".join(diversi) if diversi else "nessuno"))

    # ---- controllo dei giunti con gli slider (solo con la calibrazione dei due test)
    def carica_calibrazione(self, msg):
        """Controlla e memorizza zeri e versi mandati dalla GUI. Ritorna il motivo del rifiuto o ''."""
        if self.giunti:                       # resta quella di prima
            self.dici("Calibrazione nuova ignorata: prima rilascia i giunti tenuti")
            return "giunti tenuti"
        try:
            zeri = {int(k): float(v) for k, v in (msg.get("zeri") or {}).items()}
            versi = {int(k): int(v) for k, v in (msg.get("versi") or {}).items()}
        except (TypeError, ValueError):
            return self._cal_no("formato non valido")
        mancano = [m for m in IDS if m not in zeri or m not in versi]
        if mancano:
            return self._cal_no("mancano " + ", ".join(map(str, mancano)))
        if any(v not in (1, -1) for v in versi.values()):
            return self._cal_no("versi diversi da +1/-1")
        fuori = []
        for m in IDS:
            lo, hi = LIMITI[m]
            z = zeri[m] / 360.0
            if not math.isfinite(z) or (not math.isnan(lo) and not lo <= z <= hi):
                fuori.append(str(m))
        if fuori:
            return self._cal_no("zero fuori dai limiti dei moteus su " + ", ".join(fuori))
        self.cal = {"zeri": zeri, "versi": versi, "data": str(msg.get("data", ""))[:40]}
        self.cal_info = "caricata" + (f" (test del {self.cal['data']})" if self.cal["data"] else "") \
            + (" dalla copia sul Pi" if msg.get("_dal_pi") else "")
        self.dici("Calibrazione dei giunti caricata" + (" (copia sul Pi)" if msg.get("_dal_pi") else ""))
        if not msg.get("_dal_pi"):
            try:
                with open(CAL_FILE + ".tmp", "w") as f:
                    json.dump({"zeri": {str(m): v for m, v in zeri.items()}, "versi": {str(m): v for m, v in versi.items()},
                               "data": self.cal["data"]}, f, indent=1)
                os.replace(CAL_FILE + ".tmp", CAL_FILE)
            except OSError as e:
                print(f"Copia della calibrazione non salvata: {e}", flush=True)
        return ""

    def _cal_no(self, motivo):
        self.cal = None
        self.cal_info = "rifiutata: " + motivo
        self.dici("Calibrazione rifiutata: " + motivo)
        return motivo

    def gradi(self, m, pos):
        """Posizione in giri -> gradi del giunto (con zero e verso)."""
        c = self.cal
        return c["versi"][m] * (pos * 360.0 - c["zeri"][m])

    def giri(self, m, gradi):
        c = self.cal
        return (c["zeri"][m] + c["versi"][m] * gradi) / 360.0

    def corsa(self, m):
        """Intervallo ammesso in gradi del giunto (limiti dei moteus meno il margine)."""
        lo, hi = LIMITI[m]
        if math.isnan(lo):
            a, b = (IK_SEGNO[m] * x for x in GIUNTO_CORSA_J3)
            return min(a, b), max(a, b)
        a, b = sorted((self.gradi(m, lo), self.gradi(m, hi)))
        return a + GIUNTO_MARGINE, b - GIUNTO_MARGINE

    def _giunto_no(self, motivo):
        self.dici("Comando al giunto rifiutato: " + motivo)
        return motivo

    def comando_giunto(self, azione, m, gradi=None, vel=None, salto_max=GIUNTO_SALTO_MAX):
        """azione: 'tieni' (resta dove e'), 'vai' (nuovo bersaglio), 'rilascia' (coppia zero)."""
        if azione == "rilascia":
            self.ik_esci("giunto rilasciato")
            for mid in (IDS if m == "tutti" else [m]):
                if self.giunti.pop(mid, None) is not None:
                    self.stop_una_volta.add(mid)
            return ""
        if self.fase != ARMATO:
            return self._giunto_no("serve ARMATO")
        if self.micro or self.verso:
            return self._giunto_no("aspetta la fine del controllo encoder / prova del verso")
        if not self.cal:
            return self._giunto_no("calibrazione " + self.cal_info)
        if m not in IDS or m in self.esclusi or m not in self.ultimo:
            return self._giunto_no(f"giunto {m} non disponibile")
        pos = self.ultimo[m]["pos"]
        if azione == "tieni":
            g = self.giunti.get(m)
            self.giunti[m] = {"giri": pos if g is None else g["giri"],
                              "vel": g["vel"] if g else GIUNTO_VEL_DEFAULT, "t_blocco": None,
                              "coppia": g.get("coppia", GIUNTO_COPPIA_NM) if g else GIUNTO_COPPIA_NM}
            return ""
        if azione != "vai":
            return ""
        if m not in self.giunti:
            return self._giunto_no(f"giunto {m}: prima Tieni")
        try:
            gradi = float(gradi)
        except (TypeError, ValueError):
            return self._giunto_no("bersaglio non valido")
        if not math.isfinite(gradi):
            return self._giunto_no("bersaglio non valido")
        lo, hi = self.corsa(m)
        gradi = max(lo, min(hi, gradi))
        if abs(gradi - self.gradi(m, pos)) > salto_max:
            return self._giunto_no(f"giunto {m}: bersaglio a piu' di {salto_max:.0f} gradi")
        g = self.giunti[m]
        g["giri"], g["t_blocco"] = self.giri(m, gradi), None
        if vel in GIUNTO_VEL:
            g["vel"] = vel
        return ""

    def home_giunti(self, vel=None):
        """Tiene tutti i giunti disponibili e li porta a 0 gradi (zero dell'allineamento)."""
        for m in IDS:
            if m in self.esclusi or m not in self.ultimo:
                continue
            if self.comando_giunto("tieni", m):
                return
            # anche oltre 90 gradi (es. ginocchio a 90 dopo la prova della gamba): e' un ritorno
            # lento e conosciuto, il limite dei 90 gradi serve contro i bersagli sbagliati dalla GUI
            self.comando_giunto("vai", m, 0.0, vel, salto_max=180.0)
        self.dici("Giunti verso 0 gradi (home)")

    def avvia_homing(self):
        if self.fase != ARMATO:
            return
        if not self.cal:
            self.home_esito = (False, "non fatto: manca la calibrazione", time.time())
            return self.dici("Homing non fatto: manca la calibrazione dei giunti")
        self.home_giunti(HOME_VEL)
        if self.giunti:
            self.home = {"t0": time.monotonic()}
            self.dici("Homing a zero in corso")

    def aggiorna_homing(self):
        if not self.home or self.fase != ARMATO:
            return
        lontani = {}
        for m in IDS:
            u = self.ultimo.get(m)
            if m in self.esclusi or not u or u["pos"] is None:
                continue
            d = self.gradi(m, u["pos"])
            if abs(d) > HOME_TOLL:
                lontani[m] = d
        if not lontani:
            self.home = None
            self.home_esito = (True, f"12/12 entro {HOME_TOLL:g}°", time.time())
            return self.dici("Homing a zero ok")
        if time.monotonic() - self.home["t0"] > HOME_TIMEOUT_S:
            self.home = None
            dett = ", ".join(f"{m} a {d:+.1f}°" for m, d in sorted(lontani.items()))
            self.home_esito = (False, "lontani da 0: " + dett, time.time())
            self.bb_auto("homing fallito")
            self.dici("Homing a zero FALLITO (i giunti restano tenuti dove sono): " + dett)

    def aggiorna_giunti(self):
        """Se un giunto non riesce ad arrivare (coppia al limite, fermo), smette di spingere:
        il bersaglio diventa la posizione attuale. Non durante alzata, seduta e modalita' corpo:
        li' i giunti lavorano insieme (un giunto che molla da solo sbilancia il robot) e
        l'alzata ha la sua pausa quando un giunto resta indietro."""
        if self.ik and self.ik.get("modo") in ("alzati", "corpo"):
            return
        ora = time.monotonic()
        for m, g in list(self.giunti.items()):
            if m in self.esclusi:
                self.giunti.pop(m)
                continue
            if self.pj3 and m in self.pj3["ids"]:
                continue                              # lo comanda la prova del joint 3
            u = self.ultimo.get(m)
            if not u or u["pos"] is None:
                continue
            err = abs(u["pos"] - g["giri"]) * 360.0
            fermo = abs(u["vel"] or 0.0) * 360.0 < 1.0
            spinge = abs(u["torque"] or 0.0) >= 0.9 * g.get("coppia", GIUNTO_COPPIA_NM)
            if err > GIUNTO_BLOCCO_ERR and fermo and spinge:
                if g["t_blocco"] is None:
                    g["t_blocco"] = ora
                elif ora - g["t_blocco"] > GIUNTO_BLOCCO_S:
                    g["giri"], g["t_blocco"] = u["pos"], None
                    self.dici(f"Giunto {m} bloccato a {err:.1f} gradi dal bersaglio: resta dove e'")
            else:
                g["t_blocco"] = None

    # ---- prova del joint 3 (gioco della cinghia)
    def pj3_avvia(self, tipo, gamba, msg=None):
        if self.fase != ARMATO or not self.cal:
            return self.dici("Prova joint 3 rifiutata: serve ARMATO con la calibrazione caricata")
        if self.ik or self.home or self.micro or self.verso or self.pj3:
            return self.dici("Prova joint 3 rifiutata: c'e' gia' qualcos'altro in corso")
        gambe = (int(gamba),)
        ids = [10 * g + 3 for g in gambe]
        for m in ids:
            u = self.ultimo.get(m)
            if not u or u["pos"] is None:
                return self.dici(f"Prova joint 3 rifiutata: il {m} non risponde")
            if m not in self.giunti and self.comando_giunto("tieni", m):
                return self.dici(f"Prova joint 3 rifiutata: giunto {m}")
        ora = time.monotonic()
        if tipo == "gioco":
            m = ids[0]
            self.pj3 = {"tipo": "gioco", "ids": ids, "t0": ora, "p0": self.ultimo[m]["pos"], "dati": [],
                        "tot": PJ3_GIOCO_T * PJ3_GIOCO_CICLI}
            self.dici(f"Prova del gioco sul {m}: tieni ferma la tibia, ±{PJ3_GIOCO_NM:g} Nm per "
                      f"{PJ3_GIOCO_T * PJ3_GIOCO_CICLI:.0f} s")
        else:
            return self._pj3_nuova(tipo, gambe[0], msg or {})

    def kn(self, m):
        """Angolo del ginocchio (0 = tibia ripiegata) letto ora."""
        return IK_SEGNO[m] * self.gradi(m, self.ultimo[m]["pos"])

    def pj3_ferma(self, motivo="richiesta dalla GUI"):
        pj = self.pj3
        if not pj:
            return
        self.pj3 = None
        for m in pj["ids"]:
            g = self.giunti.get(m)
            u = self.ultimo.get(m)
            if g:
                g["coppia"] = GIUNTO_COPPIA_NM
                if u and u["pos"] is not None:
                    g["giri"] = u["pos"]          # resta dov'e'
        self.dici(f"Prova joint 3 fermata ({motivo}): il ginocchio resta dov'e'")

    def aggiorna_pj3(self):
        pj = self.pj3
        if not pj or self.fase != ARMATO:
            self.pj3 = None if self.fase != ARMATO else self.pj3
            return
        ora = time.monotonic()
        t = ora - pj["t0"]
        if pj["tipo"] in ("kd", "kd_mov", "cv"):
            try:
                return self._aggiorna_pj3_nuova(pj, ora)
            except Exception as e:
                self.pj3_ferma(f"errore {type(e).__name__}: {e}")
                return
        if pj["tipo"] == "gioco":
            m = pj["ids"][0]
            u = self.ultimo.get(m)
            if u and u["pos"] is not None:
                fuga = abs(u["pos"] - pj["p0"]) * 360.0
                if fuga > PJ3_GIOCO_FUGA:
                    return self.pj3_ferma(f"il ginocchio si e' spostato di {fuga:.0f}°: la tibia non era tenuta")
                pj["dati"].append((t, self.pj3_coppia(t), self.gradi(m, u["pos"]), u["torque"]))
            if t >= pj["tot"]:
                self.pj3 = None
                self.giunti[m]["giri"] = self.ultimo[m]["pos"]
                self.pj3_ris = {"tipo": "gioco", "m": m, "testo": self._pj3_gioco(m, pj["dati"])}
                self.dici("Prova del gioco: " + self.pj3_ris["testo"], "prova_j3")
            return

    def pj3_coppia(self, t):
        """Coppia della prova del gioco: triangolo 0 -> +A -> -A -> 0 per ogni ciclo."""
        f = (t / PJ3_GIOCO_T) % 1.0
        tri = 4 * f if f < 0.25 else 2 - 4 * f if f < 0.75 else 4 * f - 4
        return PJ3_GIOCO_NM * tri

    def _pj3_gioco(self, m, dati):
        def media(sel):
            v = [d[2] for d in dati if sel(d[1])]
            return sum(v) / len(v) if v else None
        A = PJ3_GIOCO_NM
        p_alto, p_basso = media(lambda c: c >= 0.85 * A), media(lambda c: c <= -0.85 * A)
        p1, m1 = media(lambda c: 0.8 <= c <= 1.2), media(lambda c: -1.2 <= c <= -0.8)
        if None in (p_alto, p_basso, p1, m1):
            return f"giunto {m}: dati insufficienti"
        tot, gioco = abs(p_alto - p_basso), abs(p1 - m1)
        cedevole = (tot - gioco) / (2 * (A - 1.0))
        return (f"giunto {m}: gioco ≈ {gioco:.2f}° (tra ±1 Nm), corsa totale {tot:.2f}° a ±{A:g} Nm, "
                f"cedevolezza ≈ {cedevole:.2f}°/Nm (compresa la mano)")

    # ---- 25 nov: controllo dei salti dell'encoder e IMU
    def _vel_enc(self, mid):
        """giri/s oltre cui una lettura e' un salto impossibile. Piu' largo dove i giunti vanno davvero veloci."""
        pj = self.pj3
        if (self.dinamica or self.caduta or self.fase == ACCUCCIA      # 25 nov: anche nella seduta (gambe che
                or (pj and pj["tipo"] in ("cv", "kd_mov") and mid in pj["ids"])):   # cedono davvero in fretta)
            return VEL_MAX_ENCODER_DIN
        return VEL_MAX_ENCODER

    def kd_cfg(self, m):
        return (self.cfg.get(m) or {}).get("servo.pid_position.kd") or KD_RIF

    def kd_effettivo(self, m, kp, kd):
        """kd che il moteus applica davvero: kd_scale <= kp_scale -> kd <= kp * kd_config / kp_config."""
        return min(kd, kp / KP_RIF * self.kd_cfg(m))

    # ---- 25 nov: config di prova (scritta dal Pi, solo in sola lettura)
    def conf_chiedi(self, azione, gamba=2):
        if self.fase != LETTURA:
            return self.dici("Config di prova rifiutata: si scrive solo in sola lettura (prima STOP)")
        if self.conf_coda:
            return self.dici("Config di prova rifiutata: sto gia' scrivendo")
        try:
            g = max(1, min(4, int(gamba)))
        except (TypeError, ValueError):
            g = 2
        kd, pot = "servo.pid_position.kd", "servo.max_power_W"
        if azione == "kd_gamba":
            voci = [(10 * g + j, kd, KD_PROVA_CFG) for j in (1, 2, 3)]
        elif azione == "kd_tutti":
            voci = [(m, kd, KD_PROVA_CFG) for m in IDS]
        elif azione == "potenza_j3":
            voci = [(10 * g + 3, pot, POT_PROVA_W)]
        elif azione == "ripristina":
            return self.conf_ripristina("richiesto dalla GUI")
        else:
            return self.dici("Config di prova: azione sconosciuta")
        self.conf_coda = voci
        self.conf_esito = f"scrivo {len(voci)} valori..."
        self.dici(f"Config di prova: {azione} ({len(voci)} moteus), scrivo dalla sola lettura")

    @staticmethod
    def conf_voluta(m):
        """Valori di config che un moteus deve avere fuori dalle prove (CONF_AUTO: config atterraggio)."""
        if CONF_AUTO:
            return {"servo.pid_position.kd": KD_PROVA_CFG,
                    "servo.max_power_W": POT_PROVA_W if m % 10 == 3 else float(CONFIG_COMUNE["servo.max_power_W"])}
        return {nome: float(CONFIG_COMUNE[nome]) for nome in CONF_PROVA_NOMI}

    def conf_ripristina(self, motivo):
        voci = []
        for m in IDS:
            for nome, v in self.conf_voluta(m).items():
                attuale = (self.cfg.get(m) or {}).get(nome)
                if attuale is None or not uguali(attuale, v):
                    voci.append((m, nome, v))
        if self.dinamica:
            self.dinamica = False
            self.dici("Modalita' dinamica spenta (" + motivo + ")")
        if voci:
            self.conf_coda = voci
            self.conf_esito = f"rimetto {len(voci)} valori come sempre ({motivo})"
            self.dici(f"Config di prova: rimetto i valori di sempre ({motivo})"
                      + (" - config atterraggio: kd 240, J3 900 W" if CONF_AUTO else ""))

    def conf_fatto(self, esito):
        errori = []
        for (mid, nome), (ok, letto) in esito.items():
            if not ok:
                errori.append(f"{mid} {nome.split('.')[-1]}: {letto}")
                continue
            self.cfg.setdefault(mid, {})[nome] = letto
            rif = float(CONFIG_COMUNE[nome])
            d = self.conf_prova.setdefault(mid, {})
            if uguali(letto, rif):
                d.pop(nome, None)
            else:
                d[nome] = letto
            # la differenza dal riferimento ora e' voluta (o sparita): non e' un errore di configurazione
            self.cfg_diff[mid] = [x for x in self.cfg_diff.get(mid, []) if not x.startswith(nome + " ")]
        self.conf_prova = {m: d for m, d in self.conf_prova.items() if d}
        attivi = sorted({f"{nome.split('.')[-1]} {v:g}" for d in self.conf_prova.values() for nome, v in d.items()})
        self.conf_esito = ("ERRORE: " + "; ".join(errori)) if errori else (
            "di prova: " + ", ".join(attivi) + f" su {len(self.conf_prova)} moteus" if attivi else "come sempre")
        self.bb.evento(_t(time.time()), _t(self.ora_mac()), "config_prova",
                       json.dumps({"esito": {f"{m}:{n}": [o, l] for (m, n), (o, l) in esito.items()}}))
        self.dici("Config: " + self.conf_esito)

    # ---- 25 nov: modalita' dinamica (bloccata finche' DINAMICA_ABILITATA e' False)
    def dinamica_imposta(self, on):
        if on:
            if not DINAMICA_ABILITATA:
                return self.dici("Modalita' dinamica bloccata nel server (DINAMICA_ABILITATA = False)")
            if self.fase != LETTURA:
                return self.dici("Modalita' dinamica: si accende da disarmato (scrive la potenza nei moteus)")
            if self.conf_coda:
                return self.dici("Modalita' dinamica: aspetta, sto scrivendo la config")
            self.conf_coda = [(m, "servo.max_power_W", POT_PROVA_W) for m in IDS]
            self.dinamica = True
            return self.dici(f"Modalita' dinamica ACCESA: potenza {POT_PROVA_W:.0f} W, coppia piena, controlli del volo "
                             f"larghi (fino a {0.8 * DIN_TROTTO_VEL * 360:.0f}°/s), passo fino a {DIN_X_MAX:.0f} mm, "
                             "IMU veloce. Temperature, STOP e controlli restano. Torna normale allo STOP")
        if self.trotto:
            return self.dici("Modalita' dinamica: prima ferma il trotto")
        if self.dinamica:
            self.dinamica = False
            self.dici("Modalita' dinamica spenta" + (": la potenza torna a 500 W allo STOP" if self.fase != LETTURA
                                                     else ""))
            if self.fase == LETTURA:
                self.conf_ripristina("dinamica spenta")

    # ---- 25 nov: prove sul J3 di una gamba (profili kd, movimenti, coppia-velocita')
    def _pj3_nuova(self, tipo, gamba, msg):
        m = 10 * gamba + 3
        ora = time.monotonic()
        p0 = self.ultimo[m]["pos"]
        if tipo == "kd":
            profili = [p for p in (msg.get("profili") or list(PROFILI_PROVA_KD)) if p in PROFILI_ATTERRA]
            if not profili:
                return self.dici("Prova kd rifiutata: nessun profilo")
            note = []
            for p in profili:
                kp, kd = PROFILI_ATTERRA[p]
                ke = self.kd_effettivo(m, kp, kd)
                if ke < kd - 0.5:
                    note.append(f"{p}: kd vero {ke:.0f} invece di {kd:.0f} (serve kd di config >= "
                                f"{kd * KP_RIF / kp:.0f}: 'kd di prova' da disarmato)")
            self.pj3 = {"tipo": "kd", "ids": [m], "t0": ora, "p0": p0, "profili": profili, "i": 0, "t_i": ora,
                        "dati": [], "righe": [], "tot": PJ3_KD_TENUTA_S * len(profili), "fase": "tenuta"}
            self.dici(f"Prova kd sul {m}: tenuta {PJ3_KD_TENUTA_S:g} s per profilo ({', '.join(profili)}), "
                      "misuro se ronza" + ("; " + "; ".join(note) if note else ""), "prova_j3")
        elif tipo == "kd_mov":
            ris = self.pj3_ris if (self.pj3_ris or {}).get("tipo") == "kd" else None
            buoni = [r["profilo"] for r in (ris or {}).get("righe", []) if r.get("ok")]
            if not buoni:
                return self.dici("Movimenti rifiutati: prima la prova kd (tenuta) senza ronzio")
            verso = -1.0 if float(msg.get("verso", 1)) < 0 else 1.0
            seq = []
            for p in buoni:
                seq += [(p, 0.0, 0.6), (p, verso * PJ3_KD_PASSO, 1.2), (p, 0.0, 1.2)]
            self.pj3 = {"tipo": "kd_mov", "ids": [m], "t0": ora, "p0": p0, "seq": seq, "i": 0, "t_i": ora,
                        "dati": [], "righe": [], "tot": sum(x[2] for x in seq), "fase": "movimenti"}
            self.dici(f"Movimenti sul {m}: scalini di {PJ3_KD_PASSO:g}° avanti e indietro per {', '.join(buoni)}",
                      "prova_j3")
        elif tipo == "cv":
            verso = -1.0 if float(msg.get("verso", 1)) < 0 else 1.0
            try:
                arco = max(30.0, min(180.0, float(msg.get("arco", PJ3_CV_ARCO))))
            except (TypeError, ValueError):
                arco = PJ3_CV_ARCO
            pot = (self.cfg.get(m) or {}).get("servo.max_power_W")
            self.pj3 = {"tipo": "cv", "ids": [m], "t0": ora, "p0": p0, "verso": verso, "arco": arco, "i": -1,
                        "t_i": ora, "fase": "anteprima_andata", "dati": [], "righe": [], "tot": 0.0,
                        "potenza": pot}
            testo_pot = f"{pot:g} W" if pot else "non letta"
            self.dici(f"Coppia-velocita' sul {m}: prima un giro lento di {arco:.0f}° "
                      f"({'+' if verso > 0 else '-'}), guarda che sia libero. Potenza nel moteus: {testo_pot}"
                      + ("" if pot and pot >= POT_PROVA_W - 1 else " (per sbloccarla: 'potenza J3' da disarmato)"),
                      "prova_j3")
        else:
            return self.dici("Prova joint 3 rifiutata: tipo sconosciuto")

    def pj3_continua(self):
        pj = self.pj3
        if pj and pj["tipo"] == "cv" and pj["fase"] == "attesa_ok":
            pj["fase"], pj["i"], pj["t_i"] = "corsa", 0, time.monotonic()
            pj["dati"] = []
            self.dici(f"Coppia-velocita': parto con {PJ3_CV_VEL[0]:g} rad/s", "prova_j3")

    def _pj3_cmd_pos(self, m, giri, kp_s=1.0, kd_s=1.0, coppia=IK_COPPIA_NM, vlim=None, alim=None):
        return ("pos", giri, dict(velocity=0.0, maximum_torque=coppia, kp_scale=kp_s, kd_scale=kd_s,
                                  velocity_limit=GIUNTO_VEL["lento"] if vlim is None else vlim,
                                  accel_limit=GIUNTO_ACCEL if alim is None else alim))

    def _aggiorna_pj3_nuova(self, pj, ora):
        m = pj["ids"][0]
        u = self.ultimo.get(m)
        if not u or u["pos"] is None:
            return
        t_i = ora - pj["t_i"]
        if (u.get("temp") or 0.0) >= PJ3_CV_T_MAX:
            return self.pj3_ferma(f"il {m} e' a {u['temp']:.0f} °C")
        if pj["tipo"] == "kd":
            p = pj["profili"][pj["i"]]
            kp, kd = PROFILI_ATTERRA[p]
            pj["cmd"] = self._pj3_cmd_pos(m, pj["p0"], kp / KP_RIF, kd / KD_RIF, 10.0)
            if t_i > 0.5:
                pj["dati"].append((u["vel"] * 360.0, u["torque"] or 0.0))
            if len(pj["dati"]) > 30:
                n = len(pj["dati"])
                mv = sum(d[0] for d in pj["dati"]) / n
                mt = sum(d[1] for d in pj["dati"]) / n
                sv = math.sqrt(sum((d[0] - mv) ** 2 for d in pj["dati"]) / n)
                stq = math.sqrt(sum((d[1] - mt) ** 2 for d in pj["dati"]) / n)
                if sv > PJ3_KD_RONZIO[0] or stq > PJ3_KD_RONZIO[1]:
                    pj["righe"].append({"profilo": p, "kp": kp, "kd": round(self.kd_effettivo(m, kp, kd), 1),
                                        "vel_rms": round(sv, 1), "coppia_rms": round(stq, 2), "ok": False})
                    self.pj3_ris = {"tipo": "kd", "m": m, "righe": pj["righe"],
                                    "testo": f"profilo {p} ronza ({sv:.0f}°/s, {stq:.1f} Nm): prova fermata"}
                    return self.pj3_ferma(f"il profilo {p} ronza")
            if t_i >= PJ3_KD_TENUTA_S:
                n = max(1, len(pj["dati"]))
                mv = sum(d[0] for d in pj["dati"]) / n
                mt = sum(d[1] for d in pj["dati"]) / n
                sv = math.sqrt(sum((d[0] - mv) ** 2 for d in pj["dati"]) / n)
                stq = math.sqrt(sum((d[1] - mt) ** 2 for d in pj["dati"]) / n)
                pj["righe"].append({"profilo": p, "kp": kp, "kd": round(self.kd_effettivo(m, kp, kd), 1),
                                    "vel_rms": round(sv, 2), "coppia_rms": round(stq, 3), "ok": True})
                pj["i"], pj["t_i"], pj["dati"] = pj["i"] + 1, ora, []
                if pj["i"] >= len(pj["profili"]):
                    self.pj3_ris = {"tipo": "kd", "m": m, "righe": pj["righe"],
                                    "testo": "; ".join(f"{r['profilo']} (kp {r['kp']:.0f}, kd {r['kd']:g}): "
                                                       f"{r['vel_rms']:.1f}°/s, {r['coppia_rms']:.2f} Nm"
                                                       for r in pj["righe"]) + ". Nessun ronzio."}
                    self._pj3_chiudi(pj, "Prova kd finita: " + self.pj3_ris["testo"])
        elif pj["tipo"] == "kd_mov":
            p, d, dur = pj["seq"][pj["i"]]
            kp, kd = PROFILI_ATTERRA[p]
            bers = self.giri(m, self.gradi(m, pj["p0"]) + d)
            pj["cmd"] = self._pj3_cmd_pos(m, bers, kp / KP_RIF, kd / KD_RIF, IK_COPPIA_NM, -1.0, -1.0)
            pj["dati"].append((t_i, self.gradi(m, u["pos"]) - self.gradi(m, pj["p0"])))
            if t_i >= dur:
                if pj["i"] % 3 in (1, 2):                    # scalino andata o ritorno: risposta
                    d_prec = pj["seq"][pj["i"] - 1][1]
                    pj["righe"].append(dict(self._risposta_scalino(pj["dati"], d_prec, d), profilo=p))
                pj["i"], pj["t_i"], pj["dati"] = pj["i"] + 1, ora, []
                if pj["i"] >= len(pj["seq"]):
                    tab = collections.defaultdict(list)
                    for r in pj["righe"]:
                        tab[r["profilo"]].append(r)
                    testo = "; ".join(
                        f"{p} (kp {PROFILI_ATTERRA[p][0]:.0f}, kd {self.kd_effettivo(m, *PROFILI_ATTERRA[p]):.0f}): "
                        f"sovraelongazione {max(r['sovra'] for r in rr):.0f}%, assestamento "
                        f"{max(r['assesta'] for r in rr):.2f} s, oscillazioni {max(r['osc'] for r in rr)}"
                        for p, rr in tab.items())
                    prec = (self.pj3_ris or {}).get("righe") if (self.pj3_ris or {}).get("tipo") == "kd" else []
                    self.pj3_ris = {"tipo": "kd", "m": m, "righe": prec, "mov": pj["righe"], "testo": testo}
                    self._pj3_chiudi(pj, "Movimenti finiti: " + testo)
        elif pj["tipo"] == "cv":
            fine = self.giri(m, self.gradi(m, pj["p0"]) + pj["verso"] * pj["arco"])
            if pj["fase"] in ("anteprima_andata", "anteprima_ritorno", "ritorno"):
                andata = pj["fase"] == "anteprima_andata"
                bers = fine if andata else pj["p0"]
                vlim = PJ3_CV_ANTEPRIMA if pj["fase"] != "ritorno" else 60.0 / 360.0
                pj["cmd"] = self._pj3_cmd_pos(m, bers, vlim=vlim, alim=1.0)
                if abs(u["pos"] - bers) * 360.0 < 1.0 and abs(u["vel"] or 0.0) < 0.01 and t_i > 0.3:
                    if andata:
                        pj["fase"], pj["t_i"] = "anteprima_ritorno", ora
                    elif pj["fase"] == "anteprima_ritorno":
                        pj["fase"] = "attesa_ok"
                        self.dici("Coppia-velocita': arco libero? Premi Continua per le corse veloci", "prova_j3")
                    else:
                        pj["i"] += 1
                        if pj["i"] >= len(PJ3_CV_VEL):
                            return self._pj3_cv_fine(pj, "serie completa")
                        pj["fase"], pj["t_i"], pj["dati"] = "corsa", ora, []
                elif t_i > 20.0:
                    return self.pj3_ferma("il ginocchio non arriva in fondo all'arco")
            elif pj["fase"] == "attesa_ok":
                pj["cmd"] = self._pj3_cmd_pos(m, pj["p0"])
            elif pj["fase"] == "corsa":
                v = PJ3_CV_VEL[pj["i"]] / (2 * math.pi)                     # giri/s
                meta = pj["arco"] / 2.0 / 360.0                             # giri
                pj["cmd"] = self._pj3_cmd_pos(m, fine, 1.0, 1.0, NAN, v, v * v / (2 * meta))
                pj["dati"].append((abs(u["vel"] or 0.0) * 2 * math.pi, abs(u["torque"] or 0.0),
                                   abs(u.get("power") or 0.0), abs(u.get("q_A") or 0.0), u.get("voltage")))
                oltre = (u["pos"] - fine) * pj["verso"] * 360.0
                if oltre > 20.0:
                    self._pj3_cv_riga(pj)
                    return self.pj3_ferma(f"il ginocchio e' andato {oltre:.0f}° oltre la fine dell'arco")
                if (abs(u["pos"] - fine) * 360.0 < 1.5 and abs(u["vel"] or 0.0) < 0.02 and t_i > 0.2) or t_i > 3.0:
                    r = self._pj3_cv_riga(pj)
                    if r["v_max"] < 0.8 * r["v_cmd"]:
                        return self._pj3_cv_fine(pj, f"a {r['v_cmd']:g} rad/s arriva solo a {r['v_max']:.1f}: "
                                                     "limite trovato")
                    pj["fase"], pj["t_i"] = "ritorno", ora

    def _pj3_cv_riga(self, pj):
        d = pj["dati"] or [(0.0, 0.0, 0.0, 0.0, None)]
        tens = [x[4] for x in d if x[4]]
        r = {"v_cmd": PJ3_CV_VEL[pj["i"]], "v_max": round(max(x[0] for x in d), 2),
             "coppia_max": round(max(x[1] for x in d), 1), "potenza_max": round(max(x[2] for x in d), 0),
             "corrente_max": round(max(x[3] for x in d), 1), "tensione_min": round(min(tens), 2) if tens else None}
        # coppia alla velocita' piu' alta raggiunta: dove morde il limite di potenza
        alti = [x for x in d if x[0] >= 0.9 * r["v_max"]]
        r["coppia_a_vmax"] = round(max(x[1] for x in alti), 1) if alti else None
        pj["righe"].append(r)
        return r

    def _pj3_cv_fine(self, pj, motivo):
        m = pj["ids"][0]
        testo = "; ".join(f"{r['v_cmd']:g}->{r['v_max']:.1f} rad/s, {r['coppia_max']:.0f} Nm, {r['potenza_max']:.0f} W"
                          for r in pj["righe"])
        self.pj3_ris = {"tipo": "cv", "m": m, "righe": pj["righe"], "potenza": pj.get("potenza"),
                        "testo": motivo + ". " + testo}
        self.bb.evento(_t(time.time()), _t(self.ora_mac()), "coppia_velocita", json.dumps(self.pj3_ris))
        # il ginocchio torna piano all'inizio dell'arco: lo tiene la normale tenuta del giunto
        pj["cmd"] = None
        self.pj3 = None
        g = self.giunti.get(m)
        if g:
            g["giri"], g["vel"] = pj["p0"], "lento"
        self.dici("Coppia-velocita' finita (" + motivo + "): il ginocchio torna all'inizio", "prova_j3")

    def _pj3_chiudi(self, pj, testo):
        m = pj["ids"][0]
        self.pj3 = None
        g = self.giunti.get(m)
        if g:
            g["giri"] = pj["p0"]
        self.bb.evento(_t(time.time()), _t(self.ora_mac()), "prova_j3", json.dumps(self.pj3_ris))
        self.dici(testo, "prova_j3")

    @staticmethod
    def _risposta_scalino(dati, da, a):
        """Sovraelongazione (%), tempo di assestamento entro 0,5 gradi, oscillazioni attorno al bersaglio."""
        passo = a - da
        if not dati or abs(passo) < 0.1:
            return {"sovra": 0.0, "assesta": 0.0, "osc": 0}
        err = [(t, (x - a) * (1 if passo > 0 else -1)) for t, x in dati]    # > 0 = oltre il bersaglio
        sovra = max(0.0, max(e for _, e in err)) / abs(passo) * 100.0
        assesta = 0.0
        for t, e in err:
            if abs(e) > 0.5:
                assesta = t
        segni, osc = 0, 0
        for _, e in err:
            if abs(e) > 0.3:
                s_ = 1 if e > 0 else -1
                if segni and s_ != segni:
                    osc += 1
                segni = s_
        return {"sovra": round(sovra, 1), "assesta": round(assesta, 2), "osc": osc}

    # ---- 25 nov: test di caduta (profili di atterraggio)
    def _angoli_da_pos(self, pos):
        """Posizioni dei 12 motori (giri) -> angoli canonici {gamba: (j1, j2, kn)} (inverso di ik_gradi)."""
        zero = {1: 0.0, 2: 0.0, 3: IK_GINOCCHIO_A_ZERO}
        return {g: tuple(IK_SEGNO[10 * g + j] * self.gradi(10 * g + j, pos[10 * g + j]) + zero[j] for j in (1, 2, 3))
                for g in (1, 2, 3, 4)}

    def caduta_avvia(self, msg=None):
        """25 nov: serie guidata di SERIE_CADUTA cadute (profilo e altezza a ogni passo), Start e Ferma.
        demo: atterraggio dimostrativo, sempre CADUTA_MIGLIORE, quante volte si vuole, finche' non si ripreme."""
        salto = bool((msg or {}).get("salto"))
        demo = bool((msg or {}).get("demo")) or salto
        if self.caduta:
            return self.dici("Serie di cadute gia' in corso (Ferma per finirla)")
        motivo = self._in_piedi_libero("Atterraggio" if demo else "Serie di cadute")
        if motivo:
            return self.dici(motivo)
        t = self.tmax()
        if t is not None and t >= CADUTA_T_MAX:
            return self.dici(f"{'Atterraggio' if demo else 'Serie di cadute'} rifiutato: giunto a {t:.0f} °C, serve sotto "
                             f"{CADUTA_T_MAX:.0f} °C (sopra il moteus toglie corrente). Siediti e aspetta")
        seq = [(CADUTA_MIGLIORE, 0)] if demo else list(SERIE_CADUTA)
        serve = max(kd * KP_RIF / kp for kp, kd in (PROFILI_ATTERRA[p] for p, _ in seq))
        corti = [m for m in IDS if self.kd_cfg(m) < serve - 0.5]
        if corti:
            return self.dici(f"{'Atterraggio' if demo else 'Serie di cadute'} rifiutato: serve il kd di config >= "
                             f"{serve:.0f} su tutti i moteus (config atterraggio: si scrive da sola in sola lettura)")
        ik = self.ik
        postura = (msg or {}).get("postura") if (msg or {}).get("postura") in POSTURE_DINAMICA else None
        marcia = dict(astra_ik.NEUTRA, **dict(POSA_MARCIA, h=CADUTA_H_PARTENZA))
        if postura:                                   # 30 nov: postura scelta nella scheda Dinamica
            marcia["tx"] = POSTURE_DINAMICA[postura]
        a_, prob_ = astra_ik.valuta(marcia)
        if a_ is None or prob_:
            return self.dici(f"Serie di cadute rifiutata: la posa a {CADUTA_H_PARTENZA:.0f} mm esce dai limiti")
        for h_ in (SALTO_H_BASSO, SALTO_H_STACCO, CADUTA_G_H_MIN):   # 30 nov: anche le pose di salto e frenata
            a_, prob_ = astra_ik.valuta(dict(marcia, h=h_))
            if a_ is None or prob_:
                return self.dici(f"Rifiutato: con questa postura a {h_:.0f} mm la posa esce dai limiti")
        prima = dict(ik["set"])
        ik["target"] = marcia
        self.caduta = {"seq": seq, "i": 0, "fase": "posa", "t": time.monotonic(), "n": 0, "buf": [],
                       "guadagni": None, "visti": len(self.caduta_ris), "base": marcia, "saltati": [],
                       "ris": [], "n0": len(self.caduta_ris), "demo": demo, "prima": prima, "salto": salto,
                       "postura": postura}
        if salto:
            self.dici(f"Salto: vado a {CADUTA_H_PARTENZA:.0f} mm, poi scegli l'altezza e premi Salta. Prima volta "
                      f"{SALTO_PRIMO_CM} cm, poi al massimo +{SALTO_PASSO_CM} cm oltre l'ultimo riuscito "
                      f"(fino a {SALTO_MAX_CM}). Ripremi Salto per tornare in piedi normale", "caduta")
        elif demo:
            self.dici(f"Atterraggio ({CADUTA_MIGLIORE}): vado a {CADUTA_H_PARTENZA:.0f} mm, poi sollevami e lasciami "
                      "quante volte vuoi, al massimo ~20 cm dai piedi. Ripremi per tornare in piedi normale", "caduta")
        else:
            self.dici(f"Serie di cadute: {len(seq)} cadute. Vado a {CADUTA_H_PARTENZA:.0f} mm "
                      f"(avanti {POSA_MARCIA['tx']:.0f}), poi segui le istruzioni", "caduta")

    def caduta_passo(self, azione):
        """Ripeti l'ultima caduta o salta quella da fare (solo a robot a terra, in attesa)."""
        cd = self.caduta
        if not cd or cd["fase"] not in ("attesa", "posa"):
            return self.dici("Comando rifiutato: aspetta che il robot sia a terra")
        if azione == "ripeti" and cd["i"] > 0:
            cd["i"] -= 1
        elif azione == "salta":
            cd["i"] += 1
            if cd["i"] >= len(cd["seq"]):
                return self.caduta_fine("serie finita")
        self.dici("Serie di cadute: " + self._caduta_istruzione(), "caduta")

    def _caduta_istruzione(self):
        cd = self.caduta
        p, h = cd["seq"][cd["i"]]
        if cd.get("salto"):
            return f"salto pronto ({cd['n']} fatti): scegli l'altezza (fino a {self.salto_max_cm()} cm) e premi Salta"
        if cd.get("demo"):
            return f"atterraggio {p} pronto ({cd['n']} fatti): sollevami e lasciami"
        return (f"caduta {cd['i'] + 1} di {len(cd['seq'])}: profilo {p} ({PROFILI_NOMI[p]}), piedi a ~{h} cm "
                "da terra. Sollevami e lasciami")

    def caduta_fine(self, motivo):
        cd = self.caduta
        if not cd:
            return
        self.caduta = None
        for g in self.giunti.values():                     # niente coppia o velocita' in avanti rimaste (G)
            g["ff"], g["vff"] = 0.0, 0.0
        if self.ik and cd.get("demo") and cd.get("prima"):
            self.ik["target"] = dict(cd["prima"])         # demo: torna in piedi dov'era (posa normale)
            if cd.get("salto"):
                return self.dici(f"Salto finito ({motivo}): {cd['n']} salti, torno in piedi normale", "caduta")
            return self.dici(f"Atterraggio finito ({motivo}): {cd['n']} atterraggi, torno in piedi normale", "caduta")
        if self.ik and cd.get("base"):
            self.ik["target"] = dict(cd["base"])          # se stava ancora risalendo dopo un atterraggio attivo
        self.dici(f"Serie di cadute finita ({motivo}): {cd['n']} cadute, resto in piedi",
                  "caduta")

    def stato_caduta(self):
        cd = self.caduta
        if not cd:
            return None
        i = min(cd["i"], len(cd["seq"]) - 1)
        p, h = cd["seq"][i]
        return {"profilo": p, "nome": PROFILI_NOMI[p], "altezza_cm": h, "fase": cd["fase"], "n": cd["n"],
                "i": cd["i"], "tot": len(cd["seq"]), "seq": [list(x) for x in cd["seq"]], "saltati": cd["saltati"],
                "attivo_mm": CADUTA_ATTIVO.get(p, 0), "n0": cd["n0"], "demo": bool(cd.get("demo")),
                "avviso": cd.get("avviso"), "salto": bool(cd.get("salto")), "salto_max_cm": self.salto_max_cm(),
                "salto_cm": cd.get("salto_cm"), "salto_ok_cm": self.salto_ok_cm,
                "ris_attesa": bool(cd.get("ris_attesa")), "postura": cd.get("postura"),
                "tx": round(cd["base"].get("tx", 0.0))}

    def caduta_postura(self, msg):
        """30 nov: cambia la postura (provata / bilanciata) di salto o atterraggio, solo da fermo in attesa."""
        cd = self.caduta
        p = msg.get("postura")
        if p not in POSTURE_DINAMICA:
            return self.dici("Postura sconosciuta")
        if not cd or not cd.get("demo") or cd["fase"] not in ("posa", "attesa") or cd.get("ris_attesa"):
            return self.dici("Postura: si cambia solo con il robot fermo in attesa (non durante salto o atterraggio)")
        nuova = dict(cd["base"], tx=POSTURE_DINAMICA[p])
        for h in (nuova["h"], SALTO_H_BASSO, SALTO_H_STACCO, CADUTA_G_H_MIN):   # anche le pose di salto e frenata
            a_, pr_ = astra_ik.valuta(dict(nuova, h=h))
            if a_ is None or pr_:
                return self.dici(f"Postura {p} rifiutata: a {h:.0f} mm la posa esce dai limiti")
        cd["base"] = nuova
        cd["postura"] = p
        self.ik["target"] = dict(cd["base"])
        self.dici(f"Postura {p}: corpo avanti {POSTURE_DINAMICA[p]:.0f} mm", "caduta")

    def corri_parametri(self, livello):
        x, tv = CORRI_LIVELLI[livello]
        return dict(CORRI_BASE, x=x, tv=tv)

    def corri(self, msg):
        """30 nov: Corri (scheda Dinamica). Parte o, se sta gia' correndo, cambia livello (con i controlli di sempre)."""
        try:
            lv = int(msg.get("livello", 1))
        except (TypeError, ValueError):
            return self.dici("Corri rifiutato: livello non valido")
        if lv not in CORRI_LIVELLI:
            return self.dici("Corri rifiutato: livello non valido")
        if not self.dinamica:
            return self.dici("Corri rifiutato: serve la modalita' dinamica accesa")
        if self.ik and self.ik.get("guida") and not (self.trotto or {}).get("corri"):
            return self.dici("Corri rifiutato: prima spegni la Guida")
        mx = min(max(CORRI_LIVELLI), self.corri_ok + 1)
        if lv > mx:
            return self.dici(f"Corri rifiutato: ora al massimo il livello {mx} (a salire)")
        self.corri_tieni_t = time.monotonic()
        par = self.corri_parametri(lv)
        tr = self.trotto
        if tr and tr.get("corri"):
            if lv != tr["corri"] and not tr["stop"]:
                self.trotto_param(par)                 # controlla pose e velocita' dei giunti, vale dal prossimo blocco
                if abs(tr["par"]["x"] - par["x"]) < 0.01 and abs(tr["par"]["tv"] - par["tv"]) < 0.001:
                    tr["corri"] = lv
                    tr["corri_max"] = max(tr.get("corri_max", lv), lv)
                    self.dici(f"Corri: livello {lv} ({par['x']:.0f} mm, volo {par['tv']:.2f} s)", "trotto")
            return
        if tr or (self.ik and self.ik.get("poi_trotto")):
            return                                     # sta gia' partendo o c'e' un altro movimento
        self.trotto_avvia(dict(par, verso="avanti", sul_posto=False, _corri=lv))

    def corri_controlla(self):
        """Dal ciclo: senza "corri_tieni" per CORRI_TIENI_S si ferma (pulsante lasciato o GUI ferma)."""
        if self.corri_tieni_t is None:
            return
        tr, ik = self.trotto, self.ik or {}
        attesa = ik.get("poi_trotto") if isinstance(ik.get("poi_trotto"), dict) else {}
        attivo = (tr and tr.get("corri") and not tr["stop"]) or bool(attesa.get("_corri"))
        if not attivo:
            if not tr:
                self.corri_tieni_t = None
            return
        if time.monotonic() - self.corri_tieni_t > CORRI_TIENI_S:
            self.corri_tieni_t = None
            self.trotto_ferma()

    def salto_max_cm(self):
        return min(SALTO_MAX_CM, max(SALTO_PRIMO_CM, self.salto_ok_cm + SALTO_PASSO_CM))

    def salto_via(self, msg):
        """27 nov: un salto (sessione Salto in attesa, robot fermo a 440 mm)."""
        cd = self.caduta
        if not cd or not cd.get("salto") or cd["fase"] != "attesa":
            return self.dici("Salto rifiutato: prima premi Salto e aspetta che sia pronto")
        if cd.get("ris_attesa"):
            return self.dici("Salto rifiutato: aspetto il risultato del salto prima (un attimo)")
        try:
            cm = int(round(float(msg.get("cm"))))
        except (TypeError, ValueError):
            return self.dici("Salto rifiutato: altezza non valida")
        if not 1 <= cm <= self.salto_max_cm():
            return self.dici(f"Salto rifiutato: ora al massimo {self.salto_max_cm()} cm (a salire, +{SALTO_PASSO_CM} cm "
                             "oltre l'ultimo riuscito)")
        t = self.tmax()
        if t is not None and t >= CADUTA_T_MAX:
            return self.dici(f"Salto rifiutato: giunto a {t:.0f} °C, serve sotto {CADUTA_T_MAX:.0f} °C")
        if not all(abs(self.ik["set"][k] - self.ik["target"][k]) < 0.5 for k in self.ik["set"]):
            return self.dici("Salto rifiutato: il corpo si sta ancora muovendo")
        base = dict(cd["base"])
        basso, stacco = dict(base, h=SALTO_H_BASSO), dict(base, h=SALTO_H_STACCO)
        v1 = math.sqrt(2 * 9810.0 * cm * 10.0)                       # mm/s allo stacco
        a_b, pr_b = astra_ik.valuta(basso)
        a_s, pr_s = astra_ik.valuta(stacco)
        a_d, _ = astra_ik.valuta(dict(stacco, h=SALTO_H_STACCO + v1 * 0.005))
        if a_b is None or pr_b or a_s is None or pr_s or a_d is None:
            return self.dici("Salto rifiutato: le pose della spinta escono dai limiti")
        w_max = max(abs(a_d[g][j] - a_s[g][j]) / 0.005 for g in a_s for j in range(3))   # gradi/s allo stacco
        if math.radians(w_max) > SALTO_GIUNTO_MAX:
            return self.dici(f"Salto rifiutato: allo stacco un giunto dovrebbe girare a {math.radians(w_max):.0f} rad/s "
                             f"(massimo {SALTO_GIUNTO_MAX:.0f})")
        s_mm = SALTO_H_STACCO - SALTO_H_BASSO
        cd.update(fase="abbassa", t=time.monotonic(), salto_cm=cm, avviso=None,
                  spinta={"v1": v1, "a": v1 * v1 / (2 * s_mm), "base": basso})
        self.ik["target"] = basso
        self.dici(f"Salto da {cm} cm: mi abbasso a {SALTO_H_BASSO:.0f} mm, poi spinta (stacco a {v1 / 1000:.2f} m/s, "
                  f"{v1 * v1 / (2 * s_mm) / 9810:.1f} g)", "caduta")

    def _salto_spinta(self, cd, ora):
        """Spinta: corpo da SALTO_H_BASSO a SALTO_H_STACCO a accelerazione costante (come _caduta_attivo, in su).
        Ritorna True allo stacco."""
        sp = cd["spinta"]
        t = ora - sp["t0"]
        T = sp["v1"] / sp["a"]
        if t >= T:
            return True
        d = 0.5 * sp["a"] * t * t
        v = sp["a"] * t
        posa = dict(sp["base"], h=sp["base"]["h"] + d)
        angoli, prob = astra_ik.valuta(posa)
        if angoli is None or prob:
            return True                                               # fuori dai limiti: stacca qui
        dopo, _ = astra_ik.valuta(dict(posa, h=posa["h"] + v * 0.01))
        ik = self.ik
        ik["set"], ik["target"], ik["angoli"], ik["problemi"] = posa, dict(posa), angoli, []
        g_ora, g_dopo = self.ik_gradi(angoli), self.ik_gradi(dopo or angoli)
        for m, gr in g_ora.items():
            g = self.giunti.get(m)
            if g:
                lo, hi = self.corsa(m)
                g["giri"], g["vel"], g["t_blocco"] = self.giri(m, max(lo, min(hi, gr))), "ik", None
                g["vff"] = self.cal["versi"][m] * (g_dopo[m] - gr) / 0.01 / 360.0
        fattore = (9.81 + sp["a"] / 1000.0) / 9.81
        for m, tau in self._peso_tau({"angoli": angoli}, (1, 2, 3, 4), fattore, SALTO_FF_MAX).items():
            if m in self.giunti:
                self.giunti[m]["ff"] = tau
        return False

    def _salto_volo(self, cd, ora):
        """Stacco: gambe subito alla posa di atterraggio (440 mm) con i guadagni di H, niente coppia in avanti."""
        posa = dict(cd["base"])
        angoli, prob = astra_ik.valuta(posa)
        ik = self.ik
        if angoli is not None and not prob:
            ik["set"], ik["target"], ik["angoli"], ik["problemi"] = posa, dict(posa), angoli, []
            for m, gr in self.ik_gradi(angoli).items():
                g = self.giunti.get(m)
                if g:
                    lo, hi = self.corsa(m)
                    g["giri"], g["vel"], g["t_blocco"] = self.giri(m, max(lo, min(hi, gr))), "ik", None
        for g in self.giunti.values():
            g["ff"], g["vff"] = 0.0, 0.0
        kp, kd = PROFILI_ATTERRA[CADUTA_MIGLIORE]
        cd.update(fase="cade", t=ora, guadagni=(kp / KP_RIF, kd / KD_RIF, NAN), v_stacco=cd["spinta"]["v1"])
        if self.simulato:                                              # simulatore: volo finto, poi contatto
            # il simulatore conta solo la discesa (t = sqrt(2h/g)): volo intero = 2 volte -> h x 4
            SIM_CADUTA.update(attivo=True, stato="cade", t=time.monotonic(), h=4.0 * cd.get("salto_cm", 5) / 100.0)

    def _caduta_attivo(self, cd, ora):
        """Atterraggio attivo: dal contatto il corpo scende di s mm frenando a decelerazione costante, partendo
        dalla velocita' d'impatto (tempo di caduta libera dall'IMU): a = v0^2 / 2s. Poi resta giu'; al ritorno sale
        piano (IK_VEL). Pose calcolate qui (una cinematica per ciclo, ~0,6 ms)."""
        at = cd["attivo"]
        t = ora - at["t0"]
        T = at["v0"] / at["a"]
        tt = min(t, T)
        d = at["v0"] * tt - 0.5 * at["a"] * tt * tt                  # mm scesi
        v = max(0.0, at["v0"] - at["a"] * tt)                         # mm/s
        posa = dict(at["base"], h=at["base"]["h"] - d)
        angoli, prob = astra_ik.valuta(posa)
        if angoli is None or prob:
            return
        posa_dopo = dict(posa, h=posa["h"] - v * 0.01)                # per la velocita' dei giunti (10 ms avanti)
        dopo, _ = astra_ik.valuta(posa_dopo)
        ik = self.ik
        ik["set"], ik["target"], ik["angoli"], ik["problemi"] = posa, dict(posa), angoli, []
        g_ora, g_dopo = self.ik_gradi(angoli), self.ik_gradi(dopo or angoli)
        for m, gr in g_ora.items():
            g = self.giunti.get(m)
            if g:
                lo, hi = self.corsa(m)
                g["giri"], g["vel"], g["t_blocco"] = self.giri(m, max(lo, min(hi, gr))), "ik", None
                g["vff"] = self.cal["versi"][m] * (g_dopo[m] - gr) / 0.01 / 360.0 if t < T else 0.0
                g["ff"] = 0.0
        if at.get("ff"):                                               # G: peso x (g + a) / g mentre frena
            fattore = (9.81 + at["a"] / 1000.0) / 9.81 if t < T else 1.0
            for m, tau in self._peso_tau({"angoli": angoli}, (1, 2, 3, 4), fattore, CADUTA_G_FF_MAX).items():
                if m in self.giunti:
                    self.giunti[m]["ff"] = tau

    def aggiorna_caduta(self):
        cd = self.caduta
        if not cd or self.fase != ARMATO:
            return
        if not self.ik or self.trotto:
            return self.caduta_fine("modalita' corpo uscita")
        ora = time.monotonic()
        if cd["i"] >= len(cd["seq"]) and not cd.get("ris_attesa"):    # (aspetta il risultato dell'ultima: se era
            return self.caduta_fine("serie finita")                    # troppo bassa si rifa')
        p_cor = cd["seq"][min(cd["i"], len(cd["seq"]) - 1)][0]
        kp, kd = PROFILI_ATTERRA[p_cor]
        profilo = (kp / KP_RIF, kd / KD_RIF, NAN)
        j3 = [abs((self.ultimo.get(10 * g + 3) or {}).get("torque") or 0.0) for g in (1, 2, 3, 4)]
        imu = self.imu or {}
        a = math.sqrt(sum((imu.get(k) or 0.0) ** 2 for k in ("ax", "ay", "az"))) if imu else 0.0
        if cd["fase"] in ("sospeso", "spinta", "cade", "impatto", "ritorno"):
            pos = {m: (self.ultimo.get(m) or {}).get("pos") for m in IDS}
            if all(v is not None for v in pos.values()):
                cd["buf"].append((ora, pos, {m: (self.ultimo.get(m) or {}).get("torque") or 0.0 for m in IDS},
                                  a, imu.get("roll"), imu.get("pitch")))
        # risultato nuovo dal thread di calcolo: se e' andata male, le altezze piu' alte di quel profilo si saltano
        if len(self.caduta_ris) > cd["visti"]:
            nuovi = self.caduta_ris[cd["visti"]:]
            cd["visti"] = len(self.caduta_ris)
            for r in nuovi:
                cd["ris"].append(r)
                cd["ris_attesa"] = False
                vol, alt = r.get("voluta_cm"), r.get("altezza_mm")
                if not cd.get("demo") and vol and alt and alt < CADUTA_BASSA * vol * 10.0:
                    if cd["fase"] in ("attesa", "posa") and cd["i"] == cd.get("ultimo_passo", -9) + 1:
                        cd["i"] -= 1
                        cd["avviso"] = (f"Caduta {r['n']} troppo bassa: {alt / 10:.0f} cm invece di {vol} cm. Rifalla: "
                                        f"porta i piedi a {vol} cm da terra")
                    else:
                        cd["avviso"] = f"Caduta {r['n']} troppo bassa ({alt / 10:.0f} cm invece di {vol}): conta lo stesso"
                    self.dici("Serie di cadute: " + cd["avviso"], "caduta")
                male = (r.get("esito") in ("fondo corsa", "vibra") or (r.get("j3_max") or 0) > CADUTA_J3_STOP
                        or (r.get("j1_max") or 0) > CADUTA_J1_STOP
                        or (r.get("g_max") or 0) > CADUTA_G_STOP)
                if cd.get("salto"):
                    vol = r.get("voluta_cm") or 0
                    if not male and r.get("esito") == "ok" and vol:
                        self.salto_ok_cm = max(self.salto_ok_cm, vol)
                    if male:
                        cd["avviso"] = (f"Salto da {vol} cm al limite ({r.get('esito')}, J3 {r.get('j3_max')} Nm, J1 "
                                        f"{r.get('j1_max')} Nm, {r.get('g_max')} g): non salire oltre")
                        self.salto_ok_cm = min(self.salto_ok_cm, max(0, vol - SALTO_PASSO_CM))
                        self.dici("Salto: " + cd["avviso"], "caduta")
                    male = False
                elif cd.get("demo") and (male or (r.get("altezza_mm") or 0) > CADUTA_DEMO_MAX_MM):
                    cd["avviso"] = (f"Atterraggio da {(r.get('altezza_mm') or 0) / 10:.0f} cm (J3 {r.get('j3_max')} Nm, "
                                    f"J1 {r.get('j1_max')} Nm): oltre il limite di {CADUTA_DEMO_MAX_MM / 10:.0f} cm, "
                                    "lascialo da piu' in basso")
                    self.dici("Atterraggio: " + cd["avviso"], "caduta")
                    male = False
                if male:
                    prima = len(cd["seq"])
                    resto = [x for x in cd["seq"][cd["i"]:] if x[0] != r["profilo"]]
                    cd["saltati"] += [x for x in cd["seq"][cd["i"]:] if x[0] == r["profilo"]]
                    cd["seq"] = cd["seq"][:cd["i"]] + resto
                    if len(cd["seq"]) < prima:
                        self.dici(f"Serie di cadute: profilo {r['profilo']} al limite ({r.get('esito')}, J3 "
                                  f"{r.get('j3_max')} Nm, J1 {r.get('j1_max')} Nm, {r.get('g_max')} g): salto le altezze "
                                  "piu' alte", "caduta")
            if cd["i"] >= len(cd["seq"]):
                return self.caduta_fine("serie finita")
        f = cd["fase"]
        if f == "posa":
            if all(abs(self.ik["set"][k] - self.ik["target"][k]) < 0.5 for k in self.ik["set"]):
                cd["fase"], cd["t"] = "attesa", ora
                self.dici(("Salto: " if cd.get("salto") else "Atterraggio: " if cd.get("demo") else "Serie di cadute: pronto. ")
                          + self._caduta_istruzione(), "caduta")
        elif f == "attesa" and cd.get("salto"):
            cd["guadagni"] = None
            cd.pop("libero", None)
        elif f == "abbassa":
            if all(abs(self.ik["set"][k] - self.ik["target"][k]) < 0.5 for k in self.ik["set"]):
                cd.setdefault("t_giu", ora)
                if ora - cd["t_giu"] >= SALTO_PAUSA_S:
                    cd.pop("t_giu", None)
                    t_ = self.tmax()
                    if t_ is not None and t_ >= CADUTA_T_MAX:
                        cd["fase"], cd["avviso"] = "attesa", f"Troppo caldo ({t_:.0f} °C): salto annullato"
                        self.ik["target"] = dict(cd["base"])
                        return self.dici("Salto: " + cd["avviso"], "caduta")
                    cd["spinta"]["t0"] = ora
                    cd.update(fase="spinta", t=ora, buf=[], libero=True, guadagni=(1.0, 1.0, NAN))
        elif f == "spinta":
            if self._salto_spinta(cd, ora):
                self._salto_volo(cd, ora)
        elif f == "attesa":
            cd["guadagni"] = None
            fermo = all(abs(self.ik["set"][k] - self.ik["target"][k]) < 0.5 for k in self.ik["set"])
            t_ = self.tmax()
            caldo = t_ is not None and t_ >= CADUTA_T_MAX
            if caldo and not cd.get("caldo"):
                cd["avviso"] = (f"Troppo caldo ({t_:.0f} °C, serve sotto {CADUTA_T_MAX:.0f}): non sollevarlo, resta rigido. "
                                "Ferma e siediti per raffreddare")
                self.dici("Cadute: " + cd["avviso"], "caduta")
            elif not caldo and cd.get("caldo"):
                cd["avviso"] = None
                self.dici("Cadute: temperatura di nuovo ok. " + self._caduta_istruzione(), "caduta")
            cd["caldo"] = caldo
            if max(j3) < CADUTA_SOSPESO_NM and fermo and not caldo:
                cd.setdefault("t_su", ora)
                if ora - cd["t_su"] > CADUTA_SOSPESO_S:
                    cd["fase"], cd["t"], cd["buf"] = "sospeso", ora, []
                    cd["guadagni"] = profilo
                    cd.pop("t_su", None)
                    self.dici(f"Sospeso: profilo {p_cor}, lasciami" + ("" if cd.get("demo") else
                              f" da ~{cd['seq'][cd['i']][1]} cm"), "caduta")
            else:
                cd.pop("t_su", None)
        elif f == "sospeso":
            cd["guadagni"] = profilo
            cd["buf"] = [b for b in cd["buf"] if ora - b[0] < 0.3]         # tiene solo gli ultimi 0,3 s
            if a > CADUTA_LIBERA:
                cd.setdefault("t_libera", ora)
                if ora - cd["t_libera"] >= CADUTA_LIBERA_S:
                    cd["fase"], cd["t"] = "cade", cd["t_libera"]
            else:
                cd.pop("t_libera", None)
                if max(j3) > CADUTA_IMPATTO_NM:                          # rimesso giu' piano, senza cadere
                    cd.setdefault("t_giu", ora)
                    if ora - cd["t_giu"] > 0.3:
                        cd["fase"], cd["t"] = "ritorno", ora
                        cd["senza"] = True
                else:
                    cd.pop("t_giu", None)
        elif f == "cade":
            if cd.get("salto") and ora - cd["t"] < SALTO_VOLO_IGNORA_S:
                pass                                                     # appena staccato: gambe che si scaricano
            elif max(j3) > CADUTA_IMPATTO_NM or a > 20.0:
                cd["fase"], cd["t_imp"] = "impatto", ora
                s_mm = CADUTA_ATTIVO.get(p_cor)
                if s_mm or p_cor in CADUTA_ATTIVI_MORBIDI:
                    t_ff = ora - cd["t"]
                    if cd.get("salto"):                                  # volo: su a v_stacco e giu' (t = tempo di volo)
                        v0 = max(300.0, min(CADUTA_V_MAX, 9810.0 * t_ff - cd.get("v_stacco", 0.0)))
                        cd["t_libera"] = ora - t_ff / 2.0                # per l'analisi: altezza = g t^2 / 8
                    else:
                        v0 = max(300.0, min(CADUTA_V_MAX, 9810.0 * t_ff)) if 0.03 < t_ff < 0.4 else CADUTA_V_DEFAULT
                    if p_cor in CADUTA_ATTIVI_MORBIDI:
                        s_max = min(CADUTA_G_CORSA[1], self.ik["set"]["h"] - CADUTA_G_H_MIN)
                        s_mm = max(10.0, min(s_max, max(CADUTA_G_CORSA[0], v0 * v0 / (2000.0 * CADUTA_G_DECEL))))
                    cd["attivo"] = {"t0": ora, "v0": v0, "a": v0 * v0 / (2 * s_mm), "s": round(s_mm),
                                    "base": dict(self.ik["set"]), "ff": p_cor in CADUTA_ATTIVI_MORBIDI}
            elif ora - cd["t"] > 1.0:
                cd["fase"], cd["t"], cd["senza"] = "ritorno", ora, True
                cd.pop("libero", None)
                self.dici("Nessun contatto in 1 s: torno normale (la caduta non conta)", "caduta")
        elif f == "impatto":
            if cd.get("attivo"):
                self._caduta_attivo(cd, ora)
            if ora - cd["t_imp"] >= CADUTA_REGISTRA_S:
                cd["fase"], cd["t"] = "ritorno", ora
                if cd.get("attivo"):
                    for g in self.giunti.values():
                        g["vff"] = 0.0
                    if cd["attivo"].get("ff"):
                        self.ik["target"] = dict(self.ik["set"])       # G: resta giu' (con il peso) finche' i
                    else:                                              # guadagni non sono tornati normali
                        self.ik["target"] = dict(cd["attivo"]["base"])     # risale piano (IK_VEL) alla posa
        elif f == "ritorno":
            cd.pop("libero", None)
            w = min(1.0, (ora - cd["t"]) / CADUTA_RITORNO_S)
            cd["guadagni"] = (profilo[0] + (1.0 - profilo[0]) * w, profilo[1] + (1.0 - profilo[1]) * w,
                              IK_COPPIA_NM if w >= 1.0 else NAN)
            if w >= 1.0:
                buf, senza = cd["buf"], cd.pop("senza", False)
                t_lib, t_imp = cd.pop("t_libera", None), cd.pop("t_imp", None)
                att = cd.pop("attivo", None)
                if att and att.get("ff"):                              # G: via la coppia in avanti, poi risale
                    for g in self.giunti.values():
                        g["ff"], g["vff"] = 0.0, 0.0
                    self.ik["target"] = dict(att["base"])
                cd.update(fase="attesa", buf=[], guadagni=None)
                tl = cd.pop("enc_tollerati", None)
                if tl:                                                 # 1 dic: salti veri all'impatto, annotati
                    testo = ", ".join(f"{m} {g} gradi" for m, g in sorted(tl.items()))
                    self.bb_auto("salti encoder in frenata (movimento vero, giunti tenuti): " + testo)
                    self.dici(f"Nota: all'impatto letture veloci su {testo}, coerenti con la velocita': giunti tenuti",
                              "caduta")
                if not senza and t_imp:
                    cd["n"] += 1
                    h_cm = (cd.get("salto_cm") if cd.get("salto") else cd["seq"][cd["i"]][1]) or None
                    cd["ultimo_passo"], cd["ris_attesa"], cd["avviso"] = cd["i"], True, None
                    if not cd.get("demo"):
                        cd["i"] += 1
                    threading.Thread(target=self._caduta_analisi, daemon=True,
                                     args=(buf, t_lib, t_imp, p_cor, cd["n"], h_cm,
                                           att["s"] if att else 0, att["v0"] if att else None,
                                           "salto" if cd.get("salto") else "atterraggio" if cd.get("demo") else "serie",
                                           cd["base"].get("tx"))).start()
                    if cd.get("salto"):
                        self.dici("Atterrato. " + self._caduta_istruzione(), "caduta")
                    elif cd.get("demo"):
                        self.dici("Atterrato. " + self._caduta_istruzione(), "caduta")
                    elif cd["i"] < len(cd["seq"]):
                        self.dici("Fatta. Prossima: " + self._caduta_istruzione(), "caduta")

    def _altezza(self, pos):
        """Altezza media del corpo (mm) dagli angoli: anca -> piede in verticale, media delle 4 gambe."""
        ang = self._angoli_da_pos(pos)
        return sum(astra_ik.punti_gamba(*ang[g])[-1][2] for g in ang) / 4.0

    def _caduta_analisi(self, buf, t_lib, t_imp, profilo, n, h_voluta=None, attivo_mm=0, v0_attivo=None, tipo=None,
                        tx=None):
        """Nel thread: dai dati registrati i numeri della caduta. Niente calcolo nel ciclo."""
        try:
            prima = [b for b in buf if b[0] < t_imp]
            dopo = [b for b in buf if t_imp <= b[0] <= t_imp + CADUTA_REGISTRA_S]   # senza la rampa di ritorno
            h = [(b[0] - t_imp, self._altezza(b[1])) for b in dopo]
            h0 = (sum(self._altezza(b[1]) for b in prima[-5:]) / len(prima[-5:])) if prima else (h[0][1] if h else 0)
            i_min = min(range(len(h)), key=lambda i: h[i][1]) if h else 0
            h_min = h[i_min][1] if h else h0
            coda = [x for _, x in h if _ > h[-1][0] - 0.2] if h else [h0]
            h_fin = sum(coda) / len(coda)
            rimbalzo = max([x for _, x in h[i_min:]] or [h_min]) - h_fin
            assesta = 0.0
            for t, x in h:
                if abs(x - h_fin) > 2.0:
                    assesta = t
            stacco = 0.0
            corsa = 0.0
            for b in dopo:
                if max(abs(b[2][10 * g + 3]) for g in (1, 2, 3, 4)) < 3.0:
                    corsa += 1.0
                    stacco = max(stacco, corsa)
                else:
                    corsa = 0.0
            stacco_s = stacco / 150.0
            j3 = max([abs(b[2][10 * g + 3]) for b in dopo for g in (1, 2, 3, 4)] or [0.0])
            j2 = max([abs(b[2][10 * g + 2]) for b in dopo for g in (1, 2, 3, 4)] or [0.0])
            j1 = max([abs(b[2][10 * g + 1]) for b in dopo for g in (1, 2, 3, 4)] or [0.0])
            sopra25 = sum(1 for b in dopo if max(abs(b[2][10 * g + 3]) for g in (1, 2, 3, 4)) > 25.0) / 150.0
            g_max = max([b[3] for b in dopo] or [0.0]) / 9.81
            rp0 = [(b[4], b[5]) for b in prima if b[4] is not None]
            rp1 = [(b[4], b[5]) for b in dopo[:30] if b[4] is not None]

            def dang(x, y):
                return abs((x - y + 180.0) % 360.0 - 180.0)
            storta = max([max(dang(r[0], rp0[0][0]), dang(r[1], rp0[0][1])) for r in rp1] or [0.0]) if rp0 else 0.0
            t_ff = (t_imp - t_lib) if t_lib else None
            alt = 0.5 * 9.81 * t_ff ** 2 * 1000.0 if t_ff else None
            # 25 nov: tremolio dopo l'atterraggio (kd basso): scarto dei J3 da 0,3 s alla fine, gradi
            # 27 nov: da dopo la discesa attiva (con una velocita' d'impatto bassa dura fino a ~0,6 s: prima contava
            # la discesa stessa come tremolio)
            t_disc = 2.0 * attivo_mm / v0_attivo if attivo_mm and v0_attivo else 0.0
            coda_j3 = [b for b in dopo if b[0] - t_imp >= max(0.3, t_disc + 0.15)]
            tremolio = 0.0
            if len(coda_j3) > 10:
                for g in (1, 2, 3, 4):
                    v = [b[1][10 * g + 3] * 360.0 for b in coda_j3]
                    mv = sum(v) / len(v)
                    tremolio = max(tremolio, math.sqrt(sum((x - mv) ** 2 for x in v) / len(v)))
            esito = ("fondo corsa" if h_min < CADUTA_FONDO_MM else "vibra" if tremolio > CADUTA_TREMOLIO_DEG
                     else "rimbalza" if (rimbalzo > 10.0 or stacco_s > 0.05)
                     else "storta" if storta > 8.0 else "ok")
            r = {"n": n, "profilo": profilo, "kp": PROFILI_ATTERRA[profilo][0], "kd": PROFILI_ATTERRA[profilo][1],
                 "altezza_mm": round(alt) if alt else None, "caduta_s": round(t_ff, 3) if t_ff else None,
                 "h0": round(h0), "h_min": round(h_min), "schiacciamento_mm": round(h0 - h_min, 1),
                 "rimbalzo_mm": round(rimbalzo, 1), "stacco_s": round(stacco_s, 3), "g_max": round(g_max, 1),
                 "j3_max": round(j3, 1), "j2_max": round(j2, 1), "j1_max": round(j1, 1), "j3_sopra25_s": round(sopra25, 3),
                 "assesta_s": round(assesta, 2), "storta_deg": round(storta, 1), "esito": esito,
                 "tremolio_deg": round(tremolio, 2),
                 "voluta_cm": h_voluta, "attivo_mm": attivo_mm,
                 "v_impatto": round(v0_attivo) if v0_attivo else (round(9810.0 * t_ff) if t_ff else None),
                 "ora": time.strftime("%H:%M:%S", time.localtime(self.ora_mac() or time.time()))}
        except Exception as e:
            r = {"n": n, "profilo": profilo, "esito": f"analisi non riuscita: {type(e).__name__}: {e}"}
        r["tipo"], r["tx"] = tipo, tx                   # 30 nov: salto / atterraggio / serie, postura (tx)
        self.caduta_ris.append(r)
        self._tarature_salva("cadute", self.caduta_ris)
        self.bb.evento(_t(time.time()), _t(self.ora_mac()), "caduta", json.dumps(r))
        self.dici(f"Caduta {n} (profilo {profilo}): " + (
            f"{r.get('altezza_mm') or '?'} mm, schiacciamento {r.get('schiacciamento_mm')} mm, rimbalzo "
            f"{r.get('rimbalzo_mm')} mm, {r.get('g_max')} g, J3 {r.get('j3_max')} Nm, J1 {r.get('j1_max')} Nm -> {r['esito']}"
            if "h_min" in r else r["esito"]), "caduta")

    def _tarature_salva(self, chiave, valore):
        try:
            try:
                with open(TARATURE_FILE) as f:
                    d = json.load(f) or {}
            except Exception:
                d = {}
            d[chiave] = valore
            with open(TARATURE_FILE + ".tmp", "w") as f:
                json.dump(d, f, indent=1)
            os.replace(TARATURE_FILE + ".tmp", TARATURE_FILE)
        except Exception as e:
            print(f"Tarature non salvate: {e}", flush=True)

    # ---- 25 nov: taratura del peso per zampa (forze ai piedi dalle coppie, corpo che scorre)
    def peso_avvia(self):
        motivo = self._in_piedi_libero("Taratura del peso")
        if motivo:
            return self.dici(motivo)
        base = dict(self.ik["set"])
        if any(abs(base[k]) > 1.0 for k in ("roll", "pitch", "yaw", "ty")):
            return self.dici("Taratura del peso rifiutata: prima roll, pitch, yaw e laterale a 0")
        seq = [(tx, "avanti") for tx in PESO_TX] + [(tx, "indietro") for tx in reversed(PESO_TX[:-1])]
        for tx, _ in seq:
            a, prob = astra_ik.valuta(dict(base, tx=tx))
            if a is None or prob:
                return self.dici(f"Taratura del peso rifiutata: con il corpo a {tx:+.0f} mm la posa esce dai limiti")
        self.peso = {"base": base, "seq": seq, "i": 0, "fase": "muovi", "t": time.monotonic(), "dati": [],
                     "acc": None}
        self.ik["target"] = dict(base, tx=seq[0][0])
        self.dici(f"Taratura del peso: il corpo scorre da {PESO_TX[0]:+.0f} a {PESO_TX[-1]:+.0f} mm e torna, "
                  f"{len(seq)} punti (~{len(seq) * 3:.0f} s). Non toccarlo", "peso")

    def peso_fine(self, motivo):
        ps = self.peso
        if not ps:
            return
        self.peso = None
        if self.ik:
            self.ik["target"] = self.ik_campo(ps["base"], dict(self.ik["set"]))
        self.dici(f"Taratura del peso fermata ({motivo}): il corpo torna dov'era", "peso")

    def aggiorna_peso(self):
        ps = self.peso
        if not ps or self.fase != ARMATO:
            return
        if not self.ik or self.trotto or self.caduta:
            self.peso = None
            return
        ora = time.monotonic()
        if ps["fase"] == "muovi":
            if all(abs(self.ik["set"][k] - self.ik["target"][k]) < 0.5 for k in self.ik["set"]):
                ps["fase"], ps["t"] = "assesta", ora
        elif ps["fase"] == "assesta" and ora - ps["t"] >= PESO_ASSESTA_S:
            ps["fase"], ps["t"], ps["acc"] = "media", ora, {"n": 0, "tau": collections.Counter(),
                                                             "pos": collections.Counter()}
        elif ps["fase"] == "media":
            acc = ps["acc"]
            letti = {m: self.ultimo.get(m) or {} for m in IDS}
            if all(letti[m].get("pos") is not None and letti[m].get("torque") is not None for m in IDS):
                acc["n"] += 1
                for m in IDS:
                    acc["tau"][m] += letti[m]["torque"]
                    acc["pos"][m] += letti[m]["pos"]
            if ora - ps["t"] >= PESO_MEDIA_S and acc["n"] > 10:
                n = acc["n"]
                tx, verso = ps["seq"][ps["i"]]
                ps["dati"].append({"tx": tx, "verso": verso, "tau": {m: acc["tau"][m] / n for m in IDS},
                                   "pos": {m: acc["pos"][m] / n for m in IDS}})
                ps["i"] += 1
                if ps["i"] >= len(ps["seq"]):
                    dati, base = ps["dati"], ps["base"]
                    self.peso = None
                    self.ik["target"] = self.ik_campo(base, dict(self.ik["set"]))
                    self.dici("Taratura del peso: misure finite, calcolo (il corpo torna dov'era)", "peso")
                    threading.Thread(target=self._peso_analisi, args=(dati, base), daemon=True).start()
                    return
                ps["fase"] = "muovi"
                self.ik["target"] = dict(ps["base"], tx=ps["seq"][ps["i"]][0])

    def _forze_piedi(self, tau, pos):
        """Forze dei piedi a terra (N, corpo: x avanti, y sinistra, z su; z < 0 = il piede spinge giu')
        dalle coppie misurate: tau_m = s_m * (J colonna j) . f, con J Jacobiano numerico (m/rad)."""
        ang = self._angoli_da_pos(pos)
        out = {}
        for g in (1, 2, 3, 4):
            q = list(ang[g])
            sy = astra_ik.GAMBE[g][1]
            A = []
            for j in range(3):
                d = 0.05
                qp, qm = list(q), list(q)
                qp[j] += d
                qm[j] -= d
                wp = astra_ik.punti_gamba(*qp)[-1]
                wm = astra_ik.punti_gamba(*qm)[-1]
                den = 1000.0 * 2 * math.radians(d)
                col = (-(wp[0] - wm[0]) / den, sy * (wp[1] - wm[1]) / den, -(wp[2] - wm[2]) / den)
                m = 10 * g + j + 1
                s_ = self.cal["versi"][m] * IK_SEGNO[m]
                A.append([s_ * c for c in col])
            b = [tau[10 * g + j + 1] for j in range(3)]

            def det(M):
                return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
            D_ = det(A)
            if abs(D_) < 1e-9:
                out[g] = None
                continue
            f = []
            for k in range(3):
                Mk = [[(b[r] if c == k else A[r][c]) for c in range(3)] for r in range(3)]
                f.append(det(Mk) / D_)
            w = astra_ik.punti_gamba(*q)[-1]
            an = astra_ik.anca(g)
            # 27 nov: x del piede = anca - w_x (punti_gamba arriva gia' al piede, L1 compreso). Prima anca + L1 - w_x:
            # piedi e baricentro risultavano 166,5 mm (L1) piu' avanti del vero
            piede = (an[0] - w[0], an[1] + sy * w[1], -w[2])
            out[g] = {"f": f, "piede": piede}
        return out

    def _peso_analisi(self, dati, base):
        try:
            per_tx = collections.defaultdict(list)
            for d in dati:
                per_tx[d["tx"]].append(d)
            righe = []
            for tx in sorted(per_tx):
                ds = per_tx[tx]
                tau = {m: sum(d["tau"][m] for d in ds) / len(ds) for m in IDS}   # andata e ritorno: l'attrito si
                pos = {m: sum(d["pos"][m] for d in ds) / len(ds) for m in IDS}   # compensa
                fp = self._forze_piedi(tau, pos)
                if any(v is None for v in fp.values()):
                    continue
                W = {g: -fp[g]["f"][2] for g in fp}                              # N sul piede (giu' = peso)
                tot = sum(W.values())
                if tot <= 1.0:
                    continue
                cx = sum(W[g] * fp[g]["piede"][0] for g in W) / tot
                cy = sum(W[g] * fp[g]["piede"][1] for g in W) / tot
                piedi_cx = sum(fp[g]["piede"][0] for g in fp) / 4.0
                righe.append({"tx": tx, "kg": round(tot / 9.81, 2),
                              "zampe_N": {str(g): round(W[g], 1) for g in W},
                              "davanti": round((W[1] + W[2]) / tot, 3), "sinistra": round((W[2] + W[3]) / tot, 3),
                              "cdm_x": round(cx, 1), "cdm_y": round(cy, 1), "cdm_dai_piedi_x": round(cx - piedi_cx, 1),
                              "orizzontali_N": {str(g): [round(fp[g]["f"][0], 1), round(fp[g]["f"][1], 1)] for g in fp},
                              "andata_ritorno_Nm": round(max(abs(per_tx[tx][0]["tau"][m] - per_tx[tx][-1]["tau"][m])
                                                             for m in IDS), 2)})
            if not righe:
                raise ValueError("nessun punto valido")
            kg = sum(r["kg"] for r in righe) / len(righe)
            tx_centro = None
            for a, b in zip(righe, righe[1:]):                                   # davanti = 50%
                if (a["davanti"] - 0.5) * (b["davanti"] - 0.5) <= 0 and a["davanti"] != b["davanti"]:
                    tx_centro = a["tx"] + (0.5 - a["davanti"]) * (b["tx"] - a["tx"]) / (b["davanti"] - a["davanti"])
            cdm_x = sum(r["cdm_x"] for r in righe) / len(righe)
            cdm_y = sum(r["cdm_y"] for r in righe) / len(righe)
            ris = {"data": time.strftime("%Y-%m-%d %H:%M", time.localtime(self.ora_mac() or time.time())),
                   "h": base["h"], "kg": round(kg, 2), "cdm_x": round(cdm_x, 1), "cdm_y": round(cdm_y, 1),
                   "tx_centrato": round(tx_centro, 1) if tx_centro is not None else None, "righe": righe,
                   "note": "coppie misurate (attrito compensato andata/ritorno), forze dal Jacobiano"}
            ris["testo"] = (f"massa stimata {kg:.1f} kg, baricentro x {cdm_x:+.0f} mm y {cdm_y:+.0f} mm dal centro del "
                            f"corpo; peso davanti/dietro uguale con il corpo a tx "
                            + (f"{tx_centro:+.0f} mm" if tx_centro is not None else "fuori dal campo provato"))
            self.peso_ris = ris
            self._tarature_salva("peso", ris)
            self.bb.evento(_t(time.time()), _t(self.ora_mac()), "peso_zampe", json.dumps(ris))
            self.dici("Taratura del peso: " + ris["testo"], "peso")
        except Exception as e:
            self.dici(f"Taratura del peso: calcolo non riuscito ({type(e).__name__}: {e})", "peso")

    # ---- modalita' corpo (cinematica inversa)
    def ik_blocco(self, gamba=False):
        if IK_GINOCCHIO_A_ZERO is None:
            return "manca l'angolo del ginocchio a zero"
        if not gamba and not IK_MAPPA_CONFERMATA:
            return "prima conferma le 4 gambe con la prova di una gamba"
        if not self.cal:
            return "manca la calibrazione dei giunti"
        if self.fase != ARMATO:
            return "serve ARMATO"
        if self.micro or self.verso or self.home:
            return "aspetta la fine di controllo encoder / homing"
        if not (self.home_esito and self.home_esito[0]):
            return "serve l'homing a zero riuscito"
        return ""

    def ik_gradi(self, angoli):
        """Angoli canonici {gamba: (j1, j2, kn)} -> gradi dei 12 giunti."""
        zero = {1: 0.0, 2: 0.0, 3: IK_GINOCCHIO_A_ZERO}
        return {10 * g + j: IK_SEGNO[10 * g + j] * (angoli[g][j - 1] - zero[j])
                for g in angoli for j in (1, 2, 3)}

    def ik_avvia(self, posa):
        motivo = "prima Esci dalla modalita' in corso" if self.ik else self.ik_blocco()
        if motivo:
            return self.dici("Modalita' corpo rifiutata: " + motivo)
        posa = self.ik_campo(posa, dict(astra_ik.NEUTRA))
        angoli, problemi = astra_ik.valuta(posa)
        if angoli is None or problemi:
            return self.dici("Posa rifiutata: " + "; ".join(problemi))
        for m, gr in self.ik_gradi(angoli).items():
            if self.comando_giunto("tieni", m) or self.comando_giunto("vai", m, gr, "lento", salto_max=180.0):
                return self.dici(f"Modalita' corpo rifiutata: giunto {m}")
            self.giunti[m]["coppia"] = IK_COPPIA_NM
        self.ik = {"fase": "transizione", "t0": time.monotonic(), "t_calc": 0.0,
                   "target": posa, "set": dict(posa), "angoli": angoli, "problemi": []}
        self.dici("Modalita' corpo: vado alla posa a 10 gradi/s")

    def ik_gamba_avvia(self, g, piede):
        """Prova di una gamba: il piede della gamba g va al punto (x, y, z) nelle coordinate di
        ik control.py (x = 166,5 sotto l'anca, y verso l'esterno, z verso il basso). Gli altri
        giunti restano tenuti dove sono."""
        motivo = "prima Esci dalla modalita' in corso" if self.ik else self.ik_blocco(gamba=True)
        if motivo:
            return self.dici("Prova della gamba rifiutata: " + motivo)
        if g not in (1, 2, 3, 4):
            return self.dici("Prova della gamba rifiutata: gamba non valida")
        p = self.ik_piede_campo(piede, {"x": 166.5, "y": 151.0, "z": 300.0})
        a = astra_ik.ik_gamba(p["x"], p["y"], p["z"])
        prob = self.ik_problemi_gamba(a)
        if prob:
            return self.dici("Punto rifiutato: " + prob)
        for m in IDS:                          # tutti tenuti: gli altri restano dove sono
            if m not in self.giunti and self.comando_giunto("tieni", m):
                return self.dici(f"Prova della gamba rifiutata: giunto {m}")
        for m, gr in self.ik_gradi({g: a}).items():
            if self.comando_giunto("vai", m, gr, "lento", salto_max=180.0):
                return self.dici(f"Prova della gamba rifiutata: giunto {m}")
            self.giunti[m]["coppia"] = IK_COPPIA_NM
        self.ik = {"modo": "gamba", "gamba": g, "fase": "transizione", "t0": time.monotonic(),
                   "t_calc": 0.0, "target": p, "set": dict(p), "angoli": {g: a}, "problemi": []}
        self.dici(f"Prova della gamba {g}: vado al punto a 10 gradi/s")

    def ik_piede_campo(self, nuova, base):
        out = dict(base)
        for k, (lo, hi) in IK_GAMBA_CAMPO.items():
            try:
                v = float(nuova.get(k, out[k]))
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                out[k] = max(lo, min(hi, v))
        return out

    def ik_problemi_gamba(self, a):
        if a is None:
            return "piede non raggiungibile"
        fuori = [f"{n} {v:.1f}°" for n, v in zip(("j1", "j2", "kn"), a)
                 if not astra_ik.LIMITI[n][0] <= v <= astra_ik.LIMITI[n][1]]
        return ", ".join(fuori)

    def ik_campo(self, nuova, base):
        out = dict(base)
        for k, (lo, hi) in IK_CAMPO.items():
            try:
                v = float(nuova.get(k, out[k]))
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                out[k] = max(lo, min(hi, v))
        return out

    def ik_posa(self, msg):
        if (not self.ik or self.ik.get("show") or self.ik.get("assesta") or self.ik.get("riassesta")
                or self.trotto or self.ik.get("attrito") or self.ik.get("poi_trotto") or self.caduta or self.peso):
            # show, discesa finale, riassesta, trotto o taratura: i cursori non contano
            return
        if self.ik.get("modo") == "gamba":
            self.ik["target"] = self.ik_piede_campo(msg, self.ik["target"])
        else:
            self.ik["target"] = self.ik_campo(msg, self.ik["target"])

    def ik_esci(self, motivo="richiesto dalla GUI"):
        if self.trotto or (self.ik and self.ik.get("attrito")):
            return self.dici("Esci rifiutato: prima Ferma il trotto o la taratura")
        if self.ik:
            modo = "gamba" if self.ik.get("modo") == "gamba" else "corpo"
            self.ik = None
            self.dici(f"Modalita' {modo} finita ({motivo}): i giunti restano tenuti dove sono")

    def aggiorna_ik(self):
        ik = self.ik
        if not ik or self.fase != ARMATO:
            return
        ora = time.monotonic()
        if ik["fase"] == "transizione":
            arrivati = all(self.ultimo.get(m) and self.ultimo[m]["pos"] is not None
                           and abs(self.gradi(m, self.ultimo[m]["pos"]) - self.gradi(m, g["giri"])) <= IK_TOLL
                           for m, g in self.giunti.items())
            if arrivati and len(self.giunti) == 12:
                ik["fase"], ik["t_calc"] = "attiva", ora
                self.dici(f"Gamba {ik['gamba']}: punto raggiunto, il piede segue i cursori"
                          if ik.get("modo") == "gamba" else "Modalita' corpo attiva: la posa segue i comandi")
            elif ora - ik["t0"] > IK_TRANSIZIONE_S:
                self.ik = None
                self.bb_auto("posa del corpo non raggiunta")
                self.dici("Modalita' corpo: posa non raggiunta in tempo, i giunti restano dove sono")
            return
        dt = ora - ik["t_calc"]
        if dt < 1.0 / IK_HZ:
            return
        ik["t_calc"] = ora
        if self.trotto:
            return self.aggiorna_trotto(ik, ora, min(dt, TROTTO_DT_MAX))
        if ik.get("modo") == "alzati":
            return self.aggiorna_alzati(ik, ora, min(dt, 0.05))
        if ik.get("attrito"):
            self.aggiorna_attrito(ik)
        if ik.get("assesta") and all(abs(ik["set"][k] - v) < 0.5 for k, v in self.posa_in_piedi().items()):
            ik.pop("assesta")
            if ik.pop("poi_show", False):
                ik["show"] = {"t": 0.0, "fase": None, "t_pausa": None}
                self.dici(f"In piedi: parte lo show ({PRONTO['show_durata']:.1f} s, poi seduta)")
            else:
                self.dici(f"In piedi a {IN_PIEDI_H:.0f} mm con il corpo avanti di {IN_PIEDI_TX:.0f} mm "
                          "(arrivato da sopra): seguo i cursori")
        ra = ik.get("riassesta")
        if ra and ora - ra["t0"] > RIASSESTA_MAX_S:
            # non e' arrivato (posa intermedia fuori dai limiti?): si ferma dov'e', cursori di nuovo attivi
            ik.pop("riassesta")
            ik["target"] = dict(ik["set"])
            self.dici(f"Riassesta interrotto: non finito in {RIASSESTA_MAX_S:.0f} s, il corpo resta a "
                      f"{ik['set']['h']:.0f} mm")
            ra = None
        if ra and abs(ik["set"]["h"] - ik["target"]["h"]) < 0.5:
            if ra["fase"] == "su":
                ra["fase"] = "giu"
                ik["target"] = dict(ik["target"], h=ra["h0"])
            else:
                ik.pop("riassesta")
                self.dici(f"Riassestato: di nuovo a {ra['h0']:.0f} mm, arrivato da sopra")
        if ik.get("poi_trotto") and all(abs(ik["set"][k] - ik["target"][k]) < 0.5 for k in ik["set"]):
            return self.trotto_avvia(ik.pop("poi_trotto"))
        if ik.get("show"):
            return self.aggiorna_show(ik, ora, min(dt, 0.05))
        if ik.get("poi_siedi") and all(abs(ik["set"][k] - v) < 0.5 for k, v in self.posa_in_piedi().items()):
            return self.siediti()
        nuova = dict(ik["set"])
        if ik.get("modo") == "gamba":
            for k in nuova:
                passo = IK_GAMBA_VEL * min(dt, 0.05)
                nuova[k] += max(-passo, min(passo, ik["target"][k] - nuova[k]))
            if nuova == ik["set"]:
                return
            a = astra_ik.ik_gamba(nuova["x"], nuova["y"], nuova["z"])
            prob = self.ik_problemi_gamba(a)
            if prob:
                ik["problemi"] = [prob]
                return
            ik["problemi"], ik["set"], ik["angoli"] = [], nuova, {ik["gamba"]: a}
            for m, gr in self.ik_gradi({ik["gamba"]: a}).items():
                g = self.giunti.get(m)
                if g:
                    lo, hi = self.corsa(m)
                    g["giri"], g["vel"], g["t_blocco"] = self.giri(m, max(lo, min(hi, gr))), "ik", None
            return
        for k, v in IK_VEL.items():
            if k == "h" and (ik.get("assesta") or ik.get("riassesta")):
                v = ALZATA_DISCESA_MM_S
            if k == "h" and ik.get("attrito"):
                v = ATTRITO_VEL
            passo = v * min(dt, 0.05)
            d = ik["target"][k] - nuova[k]
            nuova[k] += max(-passo, min(passo, d))
        if nuova == ik["set"]:
            return
        angoli, problemi = astra_ik.valuta(nuova)
        if angoli is None or problemi:
            ik["problemi"] = problemi            # la posa si ferma all'ultima valida
            return
        vecchi = self.ik_gradi(ik["angoli"])
        at = ik.get("attrito")
        comp = at["comp"] if at and at["fase"] == "con" else {}
        ik["problemi"], ik["set"], ik["angoli"] = [], nuova, angoli
        for m, gr in self.ik_gradi(angoli).items():
            g = self.giunti.get(m)
            if g:
                lo, hi = self.corsa(m)
                g["giri"], g["vel"], g["t_blocco"], g["vff"] = self.giri(m, max(lo, min(hi, gr))), "ik", None, 0.0
                v = self.cal["versi"][m] * (gr - vecchi.get(m, gr)) / min(dt, 0.05) / 360.0
                g["ff"] = comp[m] * math.tanh(v / COMP_V0) if m in comp else 0.0

    # ---- alzarsi e sedersi
    def alzati_angoli(self, s, h_top=None):
        """Angoli canonici lungo il percorso di alzata, s da 0 (seduto) a 1 (in piedi a h_top,
        di base IN_PIEDI_H, con il corpo avanti di IN_PIEDI_TX)."""
        h_top = IN_PIEDI_H if h_top is None else h_top
        if s <= S_PERCORSO_BASSO:
            # tratto basso: piede sotto l'anca, altezza anca = 500 sin(j2) fino a H_PERCORSO_BASSO
            j2_fine = math.degrees(math.asin(H_PERCORSO_BASSO / 500.0))
            j2 = j2_fine * s / S_PERCORSO_BASSO
            return {g: (0.0, j2, 2.0 * j2) for g in (1, 2, 3, 4)}
        u = (s - S_PERCORSO_BASSO) / (1.0 - S_PERCORSO_BASSO)
        h = H_PERCORSO_BASSO + (h_top - H_PERCORSO_BASSO) * u
        tx = IN_PIEDI_TX * max(0.0, min(1.0, (h - H_PERCORSO_BASSO) / (H_PERCORSO_TX - H_PERCORSO_BASSO)))
        angoli, _ = astra_ik.valuta(dict(astra_ik.NEUTRA, h=h, tx=tx))
        return angoli

    def altezza_percorso(self, s, h_top=None):
        h_top = IN_PIEDI_H if h_top is None else h_top
        if s <= S_PERCORSO_BASSO:
            return H_PERCORSO_BASSO * s / S_PERCORSO_BASSO
        return H_PERCORSO_BASSO + (h_top - H_PERCORSO_BASSO) * (s - S_PERCORSO_BASSO) / (1 - S_PERCORSO_BASSO)

    def posa_in_piedi(self):
        return dict(astra_ik.NEUTRA, h=IN_PIEDI_H, tx=IN_PIEDI_TX)

    def alzati_avvia(self):
        if self.ik and self.ik.get("modo") == "alzati":
            self.ik["verso"], self.ik["t_pausa"] = 1, None
            return self.dici("Alzata: riprendo")
        motivo = "prima Esci dalla modalita' in corso" if self.ik else self.ik_blocco()
        if motivo:
            return self.dici("Alzata rifiutata: " + motivo)
        lontani = [m for m in IDS if self.ultimo.get(m) and abs(self.gradi(m, self.ultimo[m]["pos"])) > 5.0]
        if lontani:
            return self.dici("Alzata rifiutata: giunti lontani da 0° (" + ", ".join(map(str, lontani))
                             + "): prima Tutti a 0°")
        for m in IDS:
            if m not in self.giunti and self.comando_giunto("tieni", m):
                return self.dici(f"Alzata rifiutata: giunto {m}")
            self.giunti[m]["coppia"] = IK_COPPIA_NM
        h_top = IN_PIEDI_H + (ALZATA_SOPRA_MM if PRONTO["alzata_sopra_ok"] else 0.0)
        imu = self.imu or {}
        r0, p0 = imu.get("roll"), imu.get("pitch")
        imu0 = (r0, p0) if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (r0, p0)) else None
        self.ik = {"modo": "alzati", "fase": "attiva", "s": 0.0, "verso": 1, "t_calc": time.monotonic(),
                   "t_pausa": None, "angoli": self.alzati_angoli(0.0, h_top), "problemi": [], "h_top": h_top,
                   "imu0": imu0}
        self.dici(f"Alzata: le gambe si estendono ({ALZATI_S:g} s fino a {h_top:.0f} mm, poi giu' piano a "
                  f"{IN_PIEDI_H:.0f})")

    def siediti(self):
        ik = self.ik
        if not ik or ik.get("modo") not in ("alzati", "corpo"):
            return self.dici("Seduta rifiutata: il robot non e' in piedi (modalita' corpo o alzata)")
        if self.trotto:
            return self.trotto_ferma(poi_siedi=True)
        if self.caduta:                                # 30 nov: salto o atterraggio in corso
            if self.caduta.get("fase") in ("abbassa", "spinta", "cade", "impatto"):
                return self.dici("Seduta rifiutata: salto o atterraggio in corso, aspetta (STOP resta immediato)")
            self.caduta_fine("seduta")
            ik = self.ik
        if self.peso:
            self.peso_fine("seduta")
        ik.pop("poi_trotto", None)
        ik.pop("guida", None)
        if ik.get("attrito"):
            self.attrito_ferma("seduta")
        if ik["modo"] == "corpo":
            ik.pop("riassesta", None)
            if ik.pop("show", None):
                for g in self.giunti.values():
                    g["vff"] = 0.0
                ik["target"] = dict(ik["set"])
                self.dici("Show interrotto (seduta)")
            p = self.posa_in_piedi()
            if not all(abs(ik["set"][k] - p[k]) < 0.5 for k in p):
                ik["target"], ik["poi_siedi"] = p, True
                return self.dici("Seduta: prima torno alla posa in piedi")
            self.ik = {"modo": "alzati", "fase": "attiva", "s": 1.0, "verso": -1, "t_calc": time.monotonic(),
                       "t_pausa": None, "angoli": self.alzati_angoli(1.0), "problemi": []}
            for g in self.giunti.values():
                g["vff"] = 0.0
        else:
            ik["verso"], ik["t_pausa"] = -1, None
        self.dici(f"Seduta: le gambe si ripiegano ({PRONTO['durata_seduta']:.1f} s fino a seduto, piano all'atterraggio)")

    def alzati_pausa(self):
        if self.ik and self.ik.get("modo") == "alzati":
            self.ik["verso"] = 0
            self.dici("Alzata in pausa: i giunti restano dove sono")

    def _inclinazione(self, imu0):
        """1 dic: (gradi, roll, pitch) di cambio rispetto a imu0; None senza IMU. Roll e' attorno a +-180 (IMU
        capovolta): differenza presa sul giro."""
        imu = self.imu or {}
        r, p = imu.get("roll"), imu.get("pitch")
        if not imu0 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (r, p)):
            return None
        dr = abs((r - imu0[0] + 180.0) % 360.0 - 180.0)
        dpt = abs((p - imu0[1] + 180.0) % 360.0 - 180.0)
        return max(dr, dpt), dr, dpt

    def aggiorna_alzati(self, ik, ora, dt):
        if ik["verso"] > 0 and ik.get("imu0"):                 # 1 dic: corpo che si inclina -> alzata ferma
            incl = self._inclinazione(ik["imu0"])
            if incl is not None and incl[0] > ALZATA_INCL_MAX:
                ik.setdefault("t_incl", ora)
                if ora - ik["t_incl"] >= ALZATA_INCL_S:
                    ik["verso"], ik["t_pausa"] = 0, None
                    ik.pop("t_incl", None)
                    for g in self.giunti.values():
                        g["vff"] = 0.0
                    ik["problemi"] = [f"corpo inclinato (roll {incl[1]:.1f}°, pitch {incl[2]:.1f}°)"]
                    self.bb_auto("alzata ferma: corpo inclinato")
                    self.dici(f"Alzata FERMA: il corpo si e' inclinato (roll {incl[1]:.1f}°, pitch {incl[2]:.1f}° "
                              f"dall'inizio, limite {ALZATA_INCL_MAX:g}°). Controlla le gambe, poi Siediti o STOP")
                    return
            else:
                ik.pop("t_incl", None)
        comandati = self.ik_gradi(ik["angoli"])
        err = {m: abs(self.gradi(m, self.ultimo[m]["pos"]) - comandati[m])
               for m in comandati if self.ultimo.get(m) and self.ultimo[m]["pos"] is not None
               and m not in self.esclusi}
        peggiore = max(err, key=err.get) if err else None
        if ik["verso"] and peggiore is not None and err[peggiore] > ALZATI_ERR:
            for g in self.giunti.values():
                g["vff"] = 0.0
            if ik["t_pausa"] is None:
                ik["t_pausa"] = ora
            ik["problemi"] = ([f"giunto {peggiore} indietro di {err[peggiore]:.1f}°"]
                              if ora - ik["t_pausa"] > ALZATI_AVVISO_S else [])
            if ora - ik["t_pausa"] > ALZATI_PAUSA_MAX_S:
                ik["verso"] = 0
                self.bb_auto("alzata ferma")
                self.dici(f"Alzata FERMA: il giunto {peggiore} non segue ({err[peggiore]:.1f}°). "
                          "Scegli Siediti o STOP")
            return
        ik["t_pausa"] = None
        if not ik["verso"]:
            for g in self.giunti.values():
                g["vff"] = 0.0
            return
        ik["problemi"] = []
        if ik["verso"] > 0:
            tau = ik.setdefault("tau", profilo_inverso(ik["s"]))
            ik["tau"] = tau = min(1.0, tau + dt / ALZATI_S)
            ik["s"] = profilo(tau)
            dsdt = profilo_d(tau) / ALZATI_S
        else:                                   # seduta: veloce, poi piano dove il corpo tocca terra
            ik.pop("tau", None)
            dsdt = -v_seduta(ik["s"])
            ik["s"] = max(0.0, ik["s"] + dsdt * dt)
        ht = ik.get("h_top")
        ik["angoli"] = self.alzati_angoli(ik["s"], ht)
        finito = ik["s"] in (0.0, 1.0)
        # velocita' del bersaglio: derivata numerica lungo il percorso (gradi per unita' di s)
        ds = 0.01
        a_su = self.ik_gradi(self.alzati_angoli(min(1.0, ik["s"] + ds), ht))
        a_giu = self.ik_gradi(self.alzati_angoli(max(0.0, ik["s"] - ds), ht))
        passo_s = min(1.0, ik["s"] + ds) - max(0.0, ik["s"] - ds)
        for m, gr in self.ik_gradi(ik["angoli"]).items():
            g = self.giunti.get(m)
            if g:
                lo, hi = self.corsa(m)
                g["giri"], g["vel"], g["t_blocco"] = self.giri(m, max(lo, min(hi, gr))), "ik", None
                gps = (a_su[m] - a_giu[m]) / passo_s * dsdt  # gradi/s
                g["vff"] = 0.0 if finito else self.cal["versi"][m] * gps / 360.0
        if ik["s"] >= 1.0 and ik["verso"] > 0:
            n = self.posa_in_piedi()
            cima = dict(n, h=ht if ht is not None else IN_PIEDI_H)
            for g in self.giunti.values():
                g["vff"] = 0.0
            # in cima: modalita' corpo che scende piano alla posa in piedi (arrivo da sopra)
            self.ik = {"modo": "corpo", "fase": "attiva", "t0": ora, "t_calc": ora,
                       "target": dict(n), "set": cima, "angoli": ik["angoli"], "problemi": [],
                       "assesta": True, "poi_show": bool(ik.get("poi_show"))}
            if cima["h"] > n["h"] + 0.5:
                self.dici(f"In cima a {cima['h']:.0f} mm: scendo piano a {n['h']:.0f}")
        elif ik["s"] <= 0.0 and ik["verso"] < 0:
            self.ik = None
            self.dici("Seduto: giunti a 0°, tenuti")

    # ---- riassesta: su e giu' di ALZATA_SOPRA_MM per arrivare di nuovo da sopra
    def riassesta(self):
        ik = self.ik
        if not ik or ik.get("modo", "corpo") != "corpo" or ik.get("fase") != "attiva":
            return self.dici("Riassesta rifiutato: serve il robot in piedi")
        if (ik.get("show") or ik.get("assesta") or ik.get("riassesta") or ik.get("poi_siedi")
                or self.trotto or ik.get("attrito") or ik.get("poi_trotto") or self.caduta or self.peso):
            return self.dici("Riassesta rifiutato: c'e' gia' un movimento in corso")
        if any(abs(ik["set"][k] - ik["target"][k]) > 0.5 for k in ik["set"]):
            return self.dici("Riassesta rifiutato: il corpo si sta ancora muovendo")
        h0 = ik["set"]["h"]
        su = dict(ik["set"], h=h0 + ALZATA_SOPRA_MM)
        a, prob = astra_ik.valuta(su)
        if a is None or prob:
            return self.dici("Riassesta rifiutato: 15 mm piu' in alto esce dai limiti ("
                             + "; ".join(prob or ["piede non raggiungibile"]) + ")")
        ik["riassesta"] = {"fase": "su", "h0": h0, "t0": time.monotonic()}
        ik["target"] = su
        self.dici(f"Riassesta: su di {ALZATA_SOPRA_MM:.0f} mm e di nuovo giu' a {h0:.0f} mm")

    # ---- sequenza show
    # ---- trotto e passo sul posto (19 novembre)
    def _in_piedi_libero(self, cosa):
        """Il robot e' in piedi in modalita' corpo e fermo, senza altri movimenti in corso? Ritorna il
        motivo del rifiuto oppure None."""
        ik = self.ik
        if self.fase != ARMATO or not ik or ik.get("modo", "corpo") != "corpo" or ik.get("fase") != "attiva":
            return f"{cosa} rifiutato: serve il robot in piedi"
        if (ik.get("show") or ik.get("assesta") or ik.get("riassesta") or ik.get("poi_siedi")
                or self.trotto or ik.get("attrito") or ik.get("poi_trotto")):
            return f"{cosa} rifiutato: c'e' gia' un movimento in corso"
        if self.caduta or self.peso:                   # 30 nov: salto, atterraggio o taratura del peso in corso
            return f"{cosa} rifiutato: prima chiudi salto, atterraggio o taratura del peso"
        if any(abs(ik["set"][k] - ik["target"][k]) > 0.5 for k in ik["set"]):
            return f"{cosa} rifiutato: il corpo si sta ancora muovendo"
        return None

    def _trotto_parametri(self, msg, base=None):
        """Parametri dal messaggio, limitati ai campi permessi. Valori non numerici -> quelli di prima."""
        par = dict(base or self.trotto_par)
        for k, (lo, hi) in TROTTO_LIMITI.items():
            if k == "x" and self.dinamica:
                hi = DIN_X_MAX
            try:
                v = float(msg.get(k, par[k]))
                if math.isfinite(v):
                    par[k] = max(lo, min(hi, v))
            except (TypeError, ValueError):
                pass
        par["comp"] = bool(msg.get("comp", par.get("comp", False))) and bool(self.attrito_ris)
        par["peso"] = bool(msg.get("peso", par.get("peso", True)))
        par["impara"] = bool(msg.get("impara", par.get("impara", True)))
        par["imu"] = bool(msg.get("imu", par.get("imu", False)))
        return par

    def _trotto_controlla(self, base, par, sul_posto, verso="avanti", k=None, curva=None):
        """Come _trotto_controlla_calcola, con memoria: stessi dati -> stesso risultato (il calcolo e' puro:
        dipende solo da questi argomenti e dalla modalita' dinamica). 27 nov: per non rifare in curva 21 cinematiche
        (~22 ms) nel ciclo."""
        def r(v):
            return round(v, 4) if isinstance(v, float) else v
        chiave = (tuple(sorted((a, r(v)) for a, v in base.items())), tuple(sorted((a, r(v)) for a, v in par.items())),
                  bool(sul_posto), verso, r(k), None if curva is None else round(curva, 9), bool(self.dinamica))
        memo = self.controlli_memo
        if chiave in memo:
            return memo[chiave]
        prob = self._trotto_controlla_calcola(base, par, sul_posto, verso, k, curva)
        if len(memo) > 500:
            memo.clear()
        memo[chiave] = prob
        return prob

    def trotto_comando(self, msg):
        """27 nov: trotto in curva. Il controllo delle pose (tutta curva a sinistra, a destra e dritto: 21
        cinematiche, ~22 ms sul Pi) si fa in un thread; finito, il ciclo chiama trotto_avvia, che rifa' tutti i
        controlli di sempre e trova le pose gia' controllate in memoria. Gli altri versi partono subito come prima."""
        verso = str(msg.get("verso") or "avanti")
        if self.trotto_attesa:                         # sta gia' partendo (qualche decina di ms): ignora il doppio
            return
        if (msg.get("sul_posto") or verso not in CURVA_VERSI or not self.ik or self.trotto
                or self.fase != ARMATO):
            return self.trotto_avvia(msg)
        par = self._trotto_parametri(msg)
        basi = [dict(self.ik["set"])]
        if msg.get("marcia", True) and not msg.get("_in_marcia") and not self.ik.get("guida"):
            basi.append(dict(astra_ik.NEUTRA, **posa_marcia(verso)))

        def prepara():
            for b in basi:
                try:
                    self._trotto_controlla(b, par, False, verso)
                except Exception as e:             # trotto_avvia lo rifara' nel ciclo e dira' l'errore
                    print(f"Controllo pose in curva (thread): {type(e).__name__}: {e}", flush=True)

        th = threading.Thread(target=prepara, daemon=True)
        self.trotto_attesa = {"msg": msg, "th": th, "t": time.monotonic()}
        th.start()

    def trotto_attesa_pronto(self):
        """Dal ciclo: se il controllo in curva e' finito, parte il trotto (con tutti i controlli di trotto_avvia)."""
        att = self.trotto_attesa
        if not att or att["th"].is_alive():
            return
        self.trotto_attesa = None
        if self.fase != ARMATO:                        # STOP o seduta nel frattempo: niente
            return
        if time.monotonic() - att["t"] > 2.0:          # troppo tardi (non dovrebbe succedere): non parte da solo
            return self.dici("Trotto in curva annullato: il controllo delle pose ci ha messo troppo, riprova")
        self.trotto_avvia(att["msg"])

    def _trotto_controlla_calcola(self, base, par, sul_posto, verso="avanti", k=None, curva=None):
        """Controlla le pose estreme di un ciclo (7 pose, ~7 ms sul Pi) e stima velocita' e
        accelerazione di picco dei giunti nel volo (cicloide). Ritorna un problema o None.
        In curva senza curvatura data: controlla tutta curva a sinistra e a destra (14 pose)."""
        if verso in CURVA_VERSI and curva is None and not sul_posto:
            for cv in (1.0 / CURVA_R_MIN, -1.0 / CURVA_R_MIN, 0.0):     # tutta curva (passo ridotto) e dritto
                prob = self._trotto_controlla(base, par, sul_posto, verso, k, cv)
                if prob:
                    return prob + (" (in curva stretta)" if cv else " (dritto)")
            return None
        curva = curva or 0.0
        ex, ey = verso_vettore(verso) or (0.0, 0.0)
        if not sul_posto and verso in TROTTO_ROTAZIONI and par["x"] > TROTTO_ROT_MAX + 0.01:
            return f"girando il passo massimo per ora e' {TROTTO_ROT_MAX:.0f}° (il passo x e' in gradi)"
        if not sul_posto and ey and par["x"] * abs(ey) > TROTTO_X_LATERALE + 0.01:
            return (f"di lato il passo massimo per ora e' {TROTTO_X_LATERALE:.0f} mm"
                    + ("" if abs(ey) > 0.99 else f" (in diagonale {TROTTO_X_LATERALE / abs(ey):.0f} mm)"))
        if k is None:
            k = abs(par.get("dir", 0.0)) if verso == "avanti" else 0.0
        x = 0.0 if sul_posto else par["x"] * (1.0 + k) * curva_rid(verso, curva)   # passo piu' lungo da un lato
        pose = {}
        for a, b in (("A", "B"), ("B", "A")):
            for rel_a, z_a in ((x, 0.0), (0.0, par["h"]), (-x, 0.0)):
                if (rel_a, z_a) in pose and x == 0.0:
                    continue
                piedi = {}
                for g in TROTTO_COPPIE[a]:
                    piedi[g] = (*spostamento_piede(verso, g, rel_a, base, curva), z_a)
                for g in TROTTO_COPPIE[b]:
                    piedi[g] = (*spostamento_piede(verso, g, -x, base, curva),
                                -(par["s"] + (par["sp"] if g in (3, 4) else 0.0)) if z_a > 0 else 0.0)
                ang, prob = astra_ik.valuta(base, piedi)
                if ang is None or prob:
                    return (prob[0] if prob else "piede non raggiungibile")
                pose[(rel_a, z_a)] = ang       # le gambe della coppia a hanno questi angoli
        ang0, prob = astra_ik.valuta(base)
        if ang0 is None or prob:
            return prob[0] if prob else "posa di base non valida"
        # cicloide di durata T: avanti di s -> v max 2s/T, a max 2*pi*s/T^2; su di H -> v max pi*H/T, a max 2*pi^2*H/T^2
        T, vmax, amax = par["tv"], 0.0, 0.0
        for g in (1, 2, 3, 4):
            for j in range(3):
                dx = abs(pose[(x, 0.0)][g][j] - pose[(-x, 0.0)][g][j])
                dz = abs(pose[(0.0, par["h"])][g][j] - ang0[g][j])
                vmax = max(vmax, 2 * dx / T + math.pi * dz / T)
                amax = max(amax, 2 * math.pi * dx / T ** 2 + 2 * math.pi ** 2 * dz / T ** 2)
        lv, la = (DIN_TROTTO_VEL, DIN_TROTTO_ACCEL) if self.dinamica else (TROTTO_VEL, TROTTO_ACCEL)
        if vmax > 0.8 * lv * 360 or amax > 0.8 * la * 360:
            return (f"volo troppo veloce: giunti a {vmax:.0f}°/s e {amax:.0f}°/s² (massimo "
                    f"{0.8 * lv * 360:.0f} e {0.8 * la * 360:.0f}): allunga il tempo di volo")
        return None

    def trotto_avvia(self, msg):
        sul_posto = bool(msg.get("sul_posto"))
        cosa = "Passo sul posto" if sul_posto else "Trotto"
        motivo = self._in_piedi_libero(cosa)
        if motivo:
            return self.dici(motivo)
        caldi = [m for m in IDS if (self.ultimo.get(m, {}).get("temp") or 0) >= TROTTO_T_PARTENZA]
        if caldi:
            return self.dici(f"{cosa} rifiutato: giunti caldi ({', '.join(map(str, caldi))}), "
                             f"serve sotto {TROTTO_T_PARTENZA:.0f} °C")
        if len(self.giunti) != 12 or self.esclusi:
            return self.dici(f"{cosa} rifiutato: servono tutti e 12 i giunti tenuti e sani")
        par = self._trotto_parametri(msg)
        verso = "avanti" if sul_posto else str(msg.get("verso") or "avanti")
        if not verso_valido(verso):
            return self.dici(f"{cosa} rifiutato: verso '{verso}' sconosciuto")
        base = dict(self.ik["set"])
        vivo = bool(msg.get("vivo")) and not sul_posto and verso_gira(verso)
        if vivo and verso in TROTTO_ROTAZIONI:
            par["x"] = max(1.0, min(TROTTO_ROT_MAX, par["x"]))
        par_ctrl = dict(par, x=TROTTO_ROT_MAX) if vivo and verso in TROTTO_ROTAZIONI else par   # Guida: x cambia in corsa
        if msg.get("marcia", True) and not msg.get("_in_marcia") and not self.ik.get("guida"):
            pm = posa_marcia(verso)
            marcia = dict(astra_ik.NEUTRA, **pm)
            if any(abs(base[k] - marcia[k]) > 0.5 for k in marcia):
                a, prob = astra_ik.valuta(marcia)
                if a is None or prob:
                    return self.dici(f"{cosa} rifiutato: la posa di marcia esce dai limiti")
                prob = self._trotto_controlla(marcia, par_ctrl, sul_posto, verso)
                if prob:
                    return self.dici(f"{cosa} rifiutato: nella posa di marcia una posa esce dai limiti ({prob})")
                self.ik["target"] = marcia
                self.ik["poi_trotto"] = dict(msg, _in_marcia=True, _ritorno=base)
                return self.dici(f"{cosa}: prima vado nella posa di marcia ({pm['h']:.0f} mm, avanti "
                                 f"{pm['tx']:.0f} mm)", "trotto")
        if any(abs(base[k]) > 1.0 for k in ("roll", "pitch", "yaw")):
            return self.dici(f"{cosa} rifiutato: prima roll, pitch e yaw a 0 (Posa in piedi)")
        prob = self._trotto_controlla(base, par_ctrl, sul_posto, verso)
        if prob:
            return self.dici(f"{cosa} rifiutato: con questi parametri una posa esce dai limiti ({prob})")
        manuale = abs(par.get("dir", 0.0)) if verso == "avanti" else 0.0
        kimu = 0.0
        if par.get("imu") and not sul_posto and not msg.get("prova_metodi") and not verso_gira(verso):
            for kk in (IMU_DIR_MAX, 0.10, 0.05):
                if not self._trotto_controlla(base, par, sul_posto, verso, k=max(kk, manuale)):
                    kimu = kk
                    break
            if not kimu:
                self.dici(f"{cosa}: direzione con l'IMU non possibile con questo passo (pose al limite), parto senza",
                          "trotto")
            elif self.imu is None:
                kimu = 0.0
                self.dici(f"{cosa}: IMU senza dati, parto senza direzione con l'IMU", "trotto")
        self.trotto_par = par
        self.trotto = {"sul_posto": sul_posto, "verso": verso, "par": dict(par), "base": base, "coppia": "A",
                       "u": {g: 0.0 for g in (1, 2, 3, 4)}, "z": {g: 0.0 for g in (1, 2, 3, 4)}, "b": 0.0, "v": 0.0,
                       "coda": [], "fase": None, "t": 0.0, "stop": False, "poi_siedi": False, "chiusura": False,
                       "passi": 0, "t_err": None, "max": {"j3": 0.0, "j1": 0.0, "temp": 0.0, "err": 0.0},
                       "angoli": dict(self.ik["angoli"]), "t0": time.monotonic(), "emergenza": None,
                       "metodo": msg.get("metodo") if msg.get("metodo") in METODI else METODO_TROTTO, "prova": None,
                       "ritorno": msg.get("_ritorno"), "impara": {"A": {}, "B": {}}, "ff_impara": {},
                       "pesi": trotto_pesi_giro(verso), "imu_on": kimu > 0, "imu_kmax": kimu, "imu_nota": "",
                       "kmax_pose": max(kimu, manuale), "yaw_ult": None, "yaw_t": time.monotonic(),
                       "yaw_rel": 0.0, "yaw_int": 0.0, "yaw_k": 0.0, "imu_sat_t": 0.0,
                       "gira_di": self._gira_di(msg) if verso in TROTTO_ROTAZIONI else 0.0,
                       "giro0": SIM_YAW["giro"], "vivo": vivo, "curva": 0.0, "curva_voluta": 0.0,
                       "corri": msg.get("_corri"), "corri_max": msg.get("_corri")}
        if verso in CURVA_VERSI:
            self.trotto["curva_voluta"] = self._curva_da(msg)
        if self.ik.get("guida"):
            self.trotto["ritorno"] = None              # nella Guida resta nella posa di marcia
        for g in self.giunti.values():
            g.pop("salto_rif", None)
        if msg.get("prova_metodi"):
            ordine = list(METODI)
            self.trotto["metodo"] = ordine[0]
            self.trotto["prova"] = {"ordine": ordine, "i": 0, "voli": 0,
                                    "stat": {m: {"dv2": 0.0, "nv": 0, "err": 0.0, "ne": 0, "err_max": 0.0,
                                                 "j3_volo": 0.0, "j3_terra": 0.0} for m in ordine}}
            cosa = "Prova del metodo di comando"
        self.bb_auto(cosa.lower())
        self.dici(f"{cosa}{'' if sul_posto or verso == 'avanti' else ' ' + verso_testo(verso)}: "
                  + (f"{par['x']:.0f}° per passo" + (f", gira di {self.trotto['gira_di']:.0f}°" if self.trotto["gira_di"]
                                                     else ", finche' non premi Ferma") + ", "
                     if verso in TROTTO_ROTAZIONI and not sul_posto else
                     f"passo {0 if sul_posto else par['x']:.0f} mm, ")
                  + f"volo {par['tv']:.2f} s, "
                  f"pausa {par['tp']:.2f} s, altezza {par['h']:.0f} mm, spinta {par['s']:.0f} mm"
                  + (f" (+{par['sp']:.0f} dietro)" if par.get("sp") else "")
                  + (f", avanzamento nel volo {100 * par['av']:.0f}%" if par.get("av") else "")
                  + (f", direzione con l'IMU (correzione max {100 * kimu:.0f}%)" if kimu else
                     f", direzione {100 * par['dir']:+.0f}%" if par.get("dir") and verso == "avanti" else "")
                  + (", coppia di peso" if par.get("peso") else "") + (", coppia imparata" if par.get("impara") else "")
                  + (", compensazione J3 attiva" if par["comp"] else ""), "trotto")

    def trotto_param(self, msg):
        par = self._trotto_parametri(msg)
        tr = self.trotto
        if tr:
            prob = self._trotto_controlla(tr["base"], par, tr["sul_posto"], tr["verso"],
                                          k=max(tr.get("kmax_pose", 0.0), abs(par.get("dir", 0.0)) if tr["verso"] == "avanti" else 0.0))
            if prob:
                return self.dici(f"Parametri del trotto rifiutati: una posa esce dai limiti ({prob})")
            tr["par"] = dict(par)                      # valgono dal prossimo blocco di passi
        self.trotto_par = par

    @staticmethod
    def _curva_da(msg):
        """Curvatura (1/mm) da "curva" del messaggio: -1..1 della pallina (+ = a sinistra)."""
        try:
            c = float(msg.get("curva") or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return max(-1.0, min(1.0, c)) / CURVA_R_MIN if math.isfinite(c) else 0.0

    def trotto_vivo(self, msg):
        """Guida (24 nov sera): passo della rotazione o curvatura cambiati in corsa. Valgono solo dentro quello
        che il Pi ha controllato alla partenza, quindi niente nuovo controllo delle pose (comando leggero)."""
        tr = self.trotto
        if not tr or not tr.get("vivo") or tr["stop"]:
            return
        if tr["verso"] in TROTTO_ROTAZIONI and "x" in msg:
            try:
                x = float(msg["x"])
            except (TypeError, ValueError):
                return
            if math.isfinite(x):
                tr["par"]["x"] = max(1.0, min(TROTTO_ROT_MAX, x))   # dal prossimo blocco
        elif tr["verso"] in CURVA_VERSI and "curva" in msg:
            tr["curva_voluta"] = self._curva_da(msg)               # ci arriva piano (CURVA_VEL)

    def guida(self, msg):
        """Guida (24 nov sera): accesa, il corpo va nella posa di marcia e ci resta tra un movimento e l'altro;
        spenta, torna dov'era prima (la posa in piedi)."""
        ik = self.ik
        if msg.get("on"):
            if ik and ik.get("guida"):
                return
            motivo = self._in_piedi_libero("Guida")
            if motivo:
                return self.dici(motivo)
            base = dict(ik["set"])
            if any(abs(base[k]) > 1.0 for k in ("roll", "pitch", "yaw")):
                return self.dici("Guida rifiutata: prima roll, pitch e yaw a 0 (Posa in piedi)")
            marcia = dict(astra_ik.NEUTRA, **POSA_MARCIA)
            a, prob = astra_ik.valuta(marcia)
            if a is None or prob:
                return self.dici("Guida rifiutata: la posa di marcia esce dai limiti")
            ik["target"], ik["guida"] = marcia, {"ritorno": base}
            return self.dici(f"Guida accesa: posa di marcia ({POSA_MARCIA['h']:.0f} mm, avanti "
                             f"{POSA_MARCIA['tx']:.0f} mm), ci resta fino a Guida spenta", "trotto")
        if not ik or not ik.get("guida"):
            return
        ritorno = ik.pop("guida")["ritorno"]
        if self.trotto:
            self.trotto["ritorno"] = ritorno
            self.trotto_ferma()
        elif ik.get("poi_trotto"):
            ik.pop("poi_trotto", None)
            ik["target"] = self.ik_campo(ritorno, dict(ik["set"]))
        elif ik.get("fase") == "attiva" and ik.get("modo", "corpo") == "corpo":
            ik["target"] = self.ik_campo(ritorno, dict(ik["set"]))
        self.dici("Guida spenta: torno nella posa in piedi", "trotto")

    def trotto_ferma(self, poi_siedi=False):
        self.trotto_attesa = None                      # 27 nov: un trotto in curva in partenza non parte piu'
        tr = self.trotto
        if not tr:
            if self.ik and self.ik.pop("poi_trotto", None):
                self.ik["target"] = dict(self.ik["set"])
                self.dici("Trotto annullato prima di partire: il corpo resta dov'e'", "trotto")
            return
        if not tr["stop"]:
            self.dici("Trotto: chiudo il passo e mi fermo in piedi" + (", poi mi siedo" if poi_siedi else ""),
                      "trotto")
        tr["stop"] = True
        tr["poi_siedi"] = tr["poi_siedi"] or poi_siedi

    def _trotto_emergenza(self, motivo):
        """Qualcosa non va: i piedi in volo scendono a terra in TROTTO_ATTERRA_S, poi accucciamento."""
        tr = self.trotto
        if not tr or tr["emergenza"]:
            return
        self.bb_auto("trotto: " + motivo)
        self.dici(f"Trotto fermato: {motivo}. Piedi a terra e mi siedo", "trotto")
        tr["emergenza"] = motivo
        tr["coda"] = [{"tipo": "atterra", "dur": TROTTO_ATTERRA_S, "z0": dict(tr["z"]), "v0": tr["v"], "v1": 0.0}]
        tr["v"] = 0.0
        tr["fase"] = None

    def _trotto_riempi(self, tr):
        """Prossimo blocco di fasi. Normale: volo di una coppia fino a +x rispetto al corpo, pausa,
        corpo avanti di x, pausa. Sul posto: volo senza avanzare, pausa. In chiusura: corpo e piedi
        riallineati, poi fine."""
        par, x = tr["par"], (0.0 if tr["sul_posto"] else tr["par"]["x"])
        rel = {g: tr["u"][g] - tr["b"] for g in (1, 2, 3, 4)}
        continuo = x > 0.5 and par.get("av", 0.0) >= 0.999 and not tr["emergenza"]
        if continuo and tr.get("gira_di") and not tr["stop"] and not tr.get("_sim"):
            self._rot_piano(tr)                                # "gira di": fermarsi ora, blocco intero o piu' corto
        if tr["stop"]:
            continuo = continuo and tr["v"] > TROTTO_DV_BLOCCO + 0.5   # rallenta a passi, poi la frenata breve
        if tr["v"] > 0 and not continuo:
            # usciti dal trotto continuo (Ferma o avanzamento sotto 100%): il corpo frena con 4 piedi a terra
            tr["coda"] += [{"tipo": "sposta", "v0": tr["v"], "v1": 0.0, "dur": max(par["tv"], 0.3)}, {"tipo": "pausa"}]
            tr["v"] = 0.0
            return True
        if continuo:
            c = tr["coppia"]
            T = par["tv"] + par["tp"]
            v0 = tr["v"]
            x_eff = x * curva_rid(tr.get("verso"), tr.get("curva", 0.0))  # in curva il passo cala da solo
            V_piano = tr.pop("_V_voluto", None)                            # "gira di": passi calanti
            V_voluta = 0.0 if tr["stop"] else tr.pop("_V_ultimo", V_piano if V_piano is not None else x_eff / T)
            dv_su = TROTTO_DV_BLOCCO if tr.get("corri") else TROTTO_DV_SU    # 30 nov: Corri anche in partenza a rampa
            V = max(v0 - TROTTO_DV_BLOCCO, min(v0 + dv_su, V_voluta))   # partenza secca, fermata a rampa
            R = V * (par["tv"] + 2 * par["tp"]) / 2.0          # piede a terra da +R a -R rispetto al corpo
            b_arrivo = tr["b"] + par["tv"] * (v0 + V) / 2.0    # corpo all'atterraggio (profilo sotto)
            s = b_arrivo + R - min(tr["u"][g] for g in TROTTO_COPPIE[c])
            tr["coda"] += [{"tipo": "volo", "coppia": c, "s": s, "v0": v0, "v1": V},
                           {"tipo": "pausa", "v0": V, "v1": V}]
            tr["v"] = V
            tr["coppia"] = "B" if c == "A" else "A"
            if tr.pop("_ultimo", False):
                tr["stop"] = True                              # era l'ultimo blocco (piu' corto) del "gira di"
            return True
        if tr["stop"] or tr["emergenza"]:
            if tr["chiusura"]:
                return False                                   # chiusura finita
            tr["chiusura"] = True
            d = max(rel.values())
            if d > 0.5:
                tr["coda"] += [{"tipo": "sposta", "d": d}, {"tipo": "pausa"}]
            for c, gs in TROTTO_COPPIE.items():
                dopo = min(rel[g] - max(d, 0.0) for g in gs) if d > 0.5 else min(rel[g] for g in gs)
                if dopo < -0.5:
                    tr["coda"] += [{"tipo": "volo", "coppia": c, "s": -dopo}, {"tipo": "pausa"}]
            return bool(tr["coda"])
        c = tr["coppia"]
        av = max(0.0, min(1.0, par.get("av", 0.0)))
        arrivo = x * (1.0 - av / 2.0)                          # dove atterra il piede, davanti al corpo
        nel_volo = av * x                                      # quanto avanza il corpo durante il volo
        s = arrivo - min(rel[g] for g in TROTTO_COPPIE[c]) + nel_volo
        tr["coda"] += [{"tipo": "volo", "coppia": c, "s": s, "d": nel_volo}, {"tipo": "pausa"}]
        if x - nel_volo > 0.5:
            tr["coda"] += [{"tipo": "sposta", "d": x - nel_volo}, {"tipo": "pausa"}]
        tr["coppia"] = "B" if c == "A" else "A"
        return True

    def _sim_resto(self, tr, V=None):
        """Gradi (o mm) che il corpo fa ancora se ci si ferma adesso (V None) oppure dopo un altro blocco a velocita'
        V: simula le fasi che _trotto_riempi metterebbe in coda (pochi dizionari, nessuna cinematica)."""
        s = {k: tr[k] for k in ("par", "b", "v", "coppia", "sul_posto", "emergenza")}
        s.update(verso=tr.get("verso"), curva=tr.get("curva", 0.0))
        s.update(u=dict(tr["u"]), coda=[], stop=V is None, chiusura=False, _sim=True)
        if V is not None:
            s["_V_ultimo"], s["_ultimo"] = V, True
        par, b0 = s["par"], s["b"]
        for _ in range(12):
            if not self._trotto_riempi(s):
                break
            for f in s["coda"]:
                if f["tipo"] == "volo":
                    for g in TROTTO_COPPIE[f["coppia"]]:
                        s["u"][g] += f["s"]
                    s["b"] += par["tv"] * (f["v0"] + f["v1"]) / 2.0 if "v1" in f else f.get("d", 0.0)
                elif f["tipo"] == "sposta":
                    s["b"] += f["dur"] * (f["v0"] + f["v1"]) / 2.0 if "v1" in f else f["d"]
                elif f["tipo"] == "pausa" and "v1" in f:
                    s["b"] += par["tp"] * (f["v0"] + f["v1"]) / 2.0
            s["coda"] = []
        return s["b"] - b0

    def _rot_piano(self, tr):
        """Rotazione "gira di" nel trotto continuo: a ogni blocco decide come arrivare all'angolo voluto."""
        par = tr["par"]
        resta = tr["gira_di"] - self._girato(tr)
        ora_ferma = self._sim_resto(tr)
        if resta <= ora_ferma:
            tr["stop"] = True
            return self.dici(f"Rotazione: girato {self._girato(tr):.0f}° su {tr['gira_di']:.0f}°, con la fermata "
                             f"altri ~{ora_ferma:.0f}°: chiudo il passo", "trotto")
        x_t = par["x"]
        manca = resta - ora_ferma                              # gradi che restano se mi fermassi adesso
        if manca < ROT_RALLENTA_DEG:                           # 25 nov: ultimi gradi a passi piu' corti
            x_t = max(min(ROT_X_MIN, par["x"]), min(par["x"], par["x"] * manca / ROT_RALLENTA_DEG))
            if not tr.get("_calo_detto"):
                tr["_calo_detto"] = True
                self.dici(f"Rotazione: mancano ~{manca:.0f}°, passi piu' corti per arrivare preciso", "trotto")
        Vmax = x_t / (par["tv"] + par["tp"])
        if self._sim_resto(tr, Vmax) <= resta:
            tr["_V_voluto"] = Vmax
            return                                             # un blocco (eventualmente piu' corto) ci sta
        lo, hi = 0.0, Vmax                                     # ultimo blocco piu' corto: girato + blocco + fermata = voluto
        for _ in range(10):
            mid = (lo + hi) / 2.0
            if self._sim_resto(tr, mid) > resta:
                hi = mid
            else:
                lo = mid
        tr["_V_ultimo"], tr["_ultimo"] = lo, True
        self.dici(f"Rotazione: girato {self._girato(tr):.0f}° su {tr['gira_di']:.0f}°, ultimo passo da "
                  f"{lo * (par['tv'] + par['tp']):.1f}°, poi mi fermo", "trotto")

    def aggiorna_trotto(self, ik, ora, dt):
        tr = self.trotto
        par = tr["par"]
        # --- sorveglianza: giunti che non seguono, temperatura
        comandati = self.ik_gradi(tr["angoli"])
        err = {m: abs(self.gradi(m, self.ultimo[m]["pos"]) - comandati[m])
               for m in comandati if self.ultimo.get(m) and self.ultimo[m]["pos"] is not None}
        peggiore = max(err, key=err.get) if err else None
        if peggiore is not None:
            tr["max"]["err"] = max(tr["max"]["err"], err[peggiore])
            if err[peggiore] > TROTTO_ERR:
                tr["t_err"] = tr["t_err"] or ora
                durata = ora - tr["t_err"]
                if not tr["emergenza"] and ((err[peggiore] > TROTTO_ERR_FORTE and durata > TROTTO_ERR_S)
                                            or durata > TROTTO_ERR_LUNGO):
                    self._trotto_emergenza(f"il giunto {peggiore} e' indietro di {err[peggiore]:.1f}°")
                elif durata > TROTTO_ERR_S and not tr["stop"] and not tr["emergenza"]:
                    tr["stop"] = True
                    self.bb_auto(f"trotto: giunto {peggiore} indietro")
                    self.dici(f"Trotto fermato in piedi: il giunto {peggiore} e' indietro di {err[peggiore]:.1f}°, "
                              "chiudo il passo", "trotto")
            else:
                tr["t_err"] = None
        for m in IDS:
            u = self.ultimo.get(m) or {}
            if u.get("temp") is not None:
                tr["max"]["temp"] = max(tr["max"]["temp"], u["temp"])
            if u.get("torque") is not None and m % 10 in (1, 3):
                k = "j3" if m % 10 == 3 else "j1"
                tr["max"][k] = max(tr["max"][k], abs(u["torque"]))
        pr, fz = tr["prova"], tr["fase"] or {}
        if pr and fz.get("tipo") == "volo" and not tr["stop"] and 0 < pr["voli"]:
            st = pr["stat"][tr["metodo"]]
            volo = TROTTO_COPPIE[fz["coppia"]]
            for gm in (1, 2, 3, 4):
                for j in (2, 3):
                    m = 10 * gm + j
                    u, g = self.ultimo.get(m), self.giunti.get(m)
                    if not u or not g or u.get("vel") is None or u.get("torque") is None:
                        continue
                    if gm in volo:
                        st["dv2"] += ((u["vel"] - g.get("vff", 0.0)) * 360.0) ** 2   # scatti: velocita' vera
                        st["nv"] += 1                                                  # meno quella comandata
                        if m in err:
                            st["err"] += err[m]
                            st["ne"] += 1
                            st["err_max"] = max(st["err_max"], err[m])
                        if j == 3:
                            st["j3_volo"] = max(st["j3_volo"], abs(u["torque"]))
                    elif j == 3:
                        st["j3_terra"] = max(st["j3_terra"], abs(u["torque"]))
        if tr["max"]["temp"] >= TROTTO_T_FERMA and not tr["stop"]:
            self.dici(f"Trotto: giunti a {tr['max']['temp']:.0f} °C, chiudo il passo e mi fermo in piedi", "trotto")
            tr["stop"] = True
        # --- fase corrente
        if tr["fase"] is None:
            if not tr["coda"] and not self._trotto_riempi(tr):
                return self._trotto_fine()
            tr["fase"], tr["t"] = tr["coda"].pop(0), 0.0
            f = tr["fase"]
            f["b0"] = tr["b"]
            if f["tipo"] == "volo":
                f["dur"], f["u0"] = par["tv"], {g: tr["u"][g] for g in TROTTO_COPPIE[f["coppia"]]}
                f["b0"] = tr["b"]
                tr["passi"] += 1
                pr = tr["prova"]
                if pr and not tr["stop"] and not tr["emergenza"]:
                    if pr["voli"] >= METODO_VOLI:
                        pr["i"], pr["voli"] = pr["i"] + 1, 0
                        if pr["i"] >= len(pr["ordine"]):
                            tr["stop"], pr["completa"] = True, True   # finita: chiude il passo
                        else:
                            tr["metodo"] = pr["ordine"][pr["i"]]
                            self.dici(f"Metodo di comando {tr['metodo']}: {METODI_NOMI[tr['metodo']]}", "trotto")
                    pr["voli"] += 1
            elif f["tipo"] == "sposta" and "dur" not in f:
                f["dur"] = max(par["tv"], f["d"] / TROTTO_V_CORPO)
            elif f["tipo"] == "pausa":
                f["dur"] = par["tp"]
        f = tr["fase"]
        tr["ff_peso"], tr["ff_impara"] = {}, {}
        if f["tipo"] == "volo" and "peso_tau" not in f:
            f["peso_tau"] = self._peso_tau(tr, [g for g in (1, 2, 3, 4) if g not in TROTTO_COPPIE[f["coppia"]]])
        tr["t"] += dt
        voluto = self._trotto_dir_voluta(tr, par, dt)
        if tr.get("gira_di") and not tr["stop"] and not tr["emergenza"] and not tr.get("_ultimo"):
            girato = self._girato(tr)
            continuo = par.get("av", 0.0) >= 0.999           # continuo: decide _rot_piano a ogni blocco
            if girato >= tr["gira_di"] - (0.0 if continuo else ROT_ANTICIPO * par["x"]):
                tr["stop"] = True
                self.dici(f"Rotazione: girato {girato:.0f}° su {tr['gira_di']:.0f}°, chiudo il passo", "trotto")
        if self.simulato and tr["verso"] in TROTTO_ROTAZIONI:
            SIM_YAW["giro"] = tr["giro0"] - TROTTO_ROTAZIONI[tr["verso"]] * tr["b"]
        if tr["verso"] in CURVA_VERSI:                        # curvatura voluta, raggiunta piano
            dc = tr["curva_voluta"] - tr["curva"]
            tr["curva"] += max(-CURVA_VEL * dt, min(CURVA_VEL * dt, dc))
        passo_k = (IMU_DIR_VEL if tr.get("imu_on") else TROTTO_DIR_VEL) * dt
        tr["dir"] = tr.get("dir", 0.0) + max(-passo_k, min(passo_k, voluto - tr.get("dir", 0.0)))
        if self.simulato:
            SIM_YAW["k"] = tr["dir"]
        p = min(1.0, tr["t"] / f["dur"]) if f["dur"] > 0 else 1.0
        fi = 2 * math.pi * p
        cic = (fi - math.sin(fi)) / (2 * math.pi)            # 0 -> 1 con velocita' nulla agli estremi
        if "v1" in f:                                        # corpo a velocita' da v0 a v1 (raccordo dolce)
            dv = f["v1"] - f["v0"]
            tr["b"] = f["b0"] + f["dur"] * (f["v0"] * p + dv * (p - math.sin(math.pi * p) / math.pi) / 2.0)
        if f["tipo"] == "volo":
            if f.get("d"):
                tr["b"] = f["b0"] + f["d"] * cic                # il corpo avanza spinto dalle gambe a terra
            for g in TROTTO_COPPIE[f["coppia"]]:
                tr["u"][g] = f["u0"][g] + f["s"] * cic
                tr["z"][g] = par["h"] * (1 - math.cos(fi)) / 2
            w = 1.0                                          # 0 -> 1 -> 0, con raccordi dolci
            if p < TROTTO_SPINTA_SU:
                w = (1 - math.cos(math.pi * p / TROTTO_SPINTA_SU)) / 2
            elif p > 1.0 - TROTTO_SPINTA_GIU:
                w = (1 - math.cos(math.pi * (1.0 - p) / TROTTO_SPINTA_GIU)) / 2
            for g in TROTTO_COPPIE["B" if f["coppia"] == "A" else "A"]:
                tr["z"][g] = -(par["s"] + (par.get("sp", 0.0) if g in (3, 4) else 0.0)) * w   # gambe a terra: giu'
            if par.get("peso") and f.get("peso_tau"):
                tr["ff_peso"] = {m: t * w for m, t in f["peso_tau"].items()}
            terra_c = "B" if f["coppia"] == "A" else "A"
            if par.get("impara"):
                tr["ff_impara"] = {m: t * w for m, t in tr["impara"][f["coppia"]].items()}
                if 0.4 <= p <= 0.75 and not tr["emergenza"]:      # spinta piena: misura l'errore delle gambe a terra
                    acc = f.setdefault("err_terra", {})
                    for g in TROTTO_COPPIE[terra_c]:
                        for j in (1, 2, 3):
                            m = 10 * g + j
                            u, gg = self.ultimo.get(m), self.giunti.get(m)
                            if u and gg and u.get("pos") is not None:
                                a_ = acc.setdefault(m, [0.0, 0])
                                a_[0] += gg["giri"] - u["pos"]           # giri: comando - misura (verso del motore)
                                a_[1] += 1
        elif f["tipo"] == "sposta" and "v1" not in f:
            tr["b"] = f["b0"] + f["d"] * cic
        elif f["tipo"] == "atterra":
            for g in (1, 2, 3, 4):
                tr["z"][g] = f["z0"][g] * (1 - p)
        if p >= 1.0:
            if f["tipo"] == "volo":
                for g in (1, 2, 3, 4):
                    tr["z"][g] = 0.0
                imp = tr["impara"][f["coppia"]]
                for m, (somma, n) in (f.get("err_terra") or {}).items():
                    e = somma / n if n >= 5 else 0.0
                    e = math.copysign(max(0.0, abs(e) - IMPARA_ZONA), e)
                    if n >= 5:
                        nuovo = imp.get(m, 0.0) + IMPARA_GUADAGNO * KP_NM_GIRO * e
                        imp[m] = max(-IMPARA_MAX, min(IMPARA_MAX, nuovo))
                        tr["max"]["impara"] = max(tr["max"].get("impara", 0.0), abs(imp[m]))
            tr["fase"] = None
            if f["tipo"] == "atterra":
                tr["angoli"] = self._trotto_angoli(tr) or tr["angoli"]
                return self.accuccia("trotto: " + tr["emergenza"])
        ang = self._trotto_angoli(tr)
        if ang is None:
            if tr["emergenza"]:
                return self.accuccia("trotto: " + tr["emergenza"])
            return self._trotto_emergenza("posa fuori dai limiti")
        self._trotto_applica(tr, ang, dt)

    def _peso_tau(self, tr, gambe, fattore=1.0, tetto=TROTTO_PESO_MAX):
        """Coppie dei motori (Nm) per il quarto di peso in piu' su ognuna delle gambe date: tau = J^T f con
        f = (0, 0, -m g / 4) al piede, Jacobiano numerico dagli angoli attuali (6 cinematiche dirette per gamba).
        fattore: multiplo del peso (atterraggio G: (g + a) / g)."""
        f_z = -TROTTO_MASSA * 9.81 / 4.0 * fattore
        out = {}
        for g in gambe:
            q = list(tr["angoli"][g])
            for j in range(3):
                d = 0.05
                qp, qm = list(q), list(q)
                qp[j] += d
                qm[j] -= d
                zp = astra_ik.punti_gamba(*qp)[-1]
                zm = astra_ik.punti_gamba(*qm)[-1]
                # z del piede nel corpo = - z della gamba (_ik_a_corpo), in metri; derivata per radiante
                dz = (-(zp[2]) + zm[2]) / 1000.0 / (2 * math.radians(d))
                m = 10 * g + j + 1
                tau = dz * f_z * self.cal["versi"][m] * IK_SEGNO[m]
                out[m] = max(-tetto, min(tetto, tau))
        return out

    @staticmethod
    def _gira_di(msg):
        try:
            v = float(msg.get("gira_di") or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(720.0, v)) if math.isfinite(v) else 0.0

    def _girato(self, tr):
        """Gradi girati nel verso della rotazione: dall'IMU se viva, se no quelli comandati."""
        segno = TROTTO_ROTAZIONI.get(tr["verso"], 1.0)
        if tr.get("yaw_ult") is not None and time.monotonic() - tr.get("yaw_t", 0.0) <= IMU_DIR_FERMA_S:
            return -segno * tr["yaw_rel"]                    # yaw + = a destra
        return tr["b"]

    def _trotto_dir_voluta(self, tr, par, dt):
        """Correzione di direzione: a mano (solo avanti) o con l'IMU (tutti i versi). Segue sempre lo yaw."""
        if tr["sul_posto"]:
            return 0.0
        manuale = par.get("dir", 0.0) if tr["verso"] == "avanti" else 0.0
        if tr.get("prova"):
            return manuale
        ora = time.monotonic()
        yaw = (self.imu or {}).get("yaw")
        if yaw is not None and math.isfinite(yaw):
            if tr["yaw_ult"] is None:
                tr["yaw_ult"], tr["yaw_t"] = yaw, ora
            else:
                dy = (yaw - tr["yaw_ult"] + 180.0) % 360.0 - 180.0
                if dy != 0.0:
                    tr["yaw_t"] = ora                   # cambia: IMU viva
                if abs(dy) < 20.0:                      # salto assurdo tra due letture: ignorato
                    tr["yaw_rel"] += dy
                tr["yaw_ult"] = yaw
        lim = tr.get("kmax_pose", 0.0)
        manuale = max(-lim, min(lim, manuale))
        if not tr["imu_on"]:
            return manuale
        e = tr["yaw_rel"]                               # gradi dalla partenza, + = girato a destra
        if yaw is None or ora - tr["yaw_t"] > IMU_DIR_FERMA_S:
            return self._imu_spegni(tr, "IMU senza dati", manuale)
        if abs(e) > IMU_DIR_SPEGNI_DEG:
            return self._imu_spegni(tr, f"girato di {e:+.0f}° nonostante la correzione", manuale)
        kmax = tr["imu_kmax"]
        k = IMU_DIR_KP * e + tr["yaw_int"]
        if abs(k) < kmax and not tr["stop"]:            # anti-windup: integra solo se non e' al massimo
            tr["yaw_int"] = max(-kmax, min(kmax, tr["yaw_int"] + IMU_DIR_KI * e * dt))
        k = max(-kmax, min(kmax, IMU_DIR_KP * e + tr["yaw_int"]))
        if abs(k) >= kmax - 1e-9 and abs(e) > IMU_DIR_SATURA_DEG:
            tr["imu_sat_t"] += dt
            if tr["imu_sat_t"] > IMU_DIR_SATURA_S:
                return self._imu_spegni(tr, f"correzione al massimo da {IMU_DIR_SATURA_S:.0f} s e ancora {e:+.0f}°",
                                        manuale)
        else:
            tr["imu_sat_t"] = 0.0
        tr["yaw_k"] = k
        return k

    def _imu_spegni(self, tr, motivo, manuale):
        tr["imu_on"], tr["imu_nota"], tr["yaw_k"] = False, motivo, 0.0
        self.dici(f"Direzione con l'IMU spenta: {motivo}. Continuo senza (Ferma per fermarti)", "trotto")
        return manuale

    def _trotto_angoli(self, tr):
        k = tr.get("dir", 0.0)
        pesi = tr.get("pesi") or TROTTO_LATO
        piedi = {}
        for g in (1, 2, 3, 4):
            d = (tr["u"][g] - tr["b"]) * (1.0 + k * pesi[g])
            piedi[g] = (*spostamento_piede(tr["verso"], g, d, tr["base"], tr.get("curva", 0.0)), tr["z"][g])
        ang, prob = astra_ik.valuta(tr["base"], piedi)
        return ang if ang is not None and not prob else None

    def _trotto_applica(self, tr, ang, dt):
        vecchi = self.ik_gradi(tr["angoli"])
        nuovi = self.ik_gradi(ang)
        tr["angoli"] = ang
        self.ik["angoli"] = ang
        comp = (self.attrito_ris or {}).get("comp", {}) if tr["par"]["comp"] else {}
        for m, gr in nuovi.items():
            g = self.giunti.get(m)
            if not g:
                continue
            lo, hi = self.corsa(m)
            vff = self.cal["versi"][m] * ((gr - vecchi[m]) / dt) / 360.0 if dt > 0 else 0.0
            g["giri"], g["vel"], g["t_blocco"], g["vff"] = self.giri(m, max(lo, min(hi, gr))), "ik", None, vff
            g["t_cmd"] = time.monotonic()
            g["ff"] = max(-COMP_MAX, min(COMP_MAX, float(comp.get(str(m), 0.0)))) * math.tanh(vff / COMP_V0) \
                if m % 10 == 3 else 0.0
            g["ff"] += tr.get("ff_peso", {}).get(m, 0.0) + tr.get("ff_impara", {}).get(m, 0.0)

    def _trotto_fine(self):
        tr, self.trotto = self.trotto, None
        SIM_YAW["k"] = 0.0
        for g in self.giunti.values():
            g["vff"], g["ff"] = 0.0, 0.0
        ik = self.ik
        ik["set"], ik["target"], ik["problemi"] = dict(tr["base"]), dict(tr["base"]), []
        a, _ = astra_ik.valuta(tr["base"])
        if a:
            ik["angoli"] = a
        pr = tr["prova"]
        if pr:
            ris = {}
            for m, st in pr["stat"].items():
                if st["nv"] < 20:
                    continue
                ris[m] = {"nome": METODI_NOMI[m], "scatti": round(math.sqrt(st["dv2"] / st["nv"])),
                          "err": round(st["err"] / max(1, st["ne"]), 2), "err_max": round(st["err_max"], 1),
                          "j3_volo": round(st["j3_volo"], 1), "j3_terra": round(st["j3_terra"], 1)}
            self.metodi_ris = {"data": time.strftime("%d/%m %H:%M", time.localtime(self.ora_mac() or time.time())),
                               "par": tr["par"], "righe": ris,
                               "interrotta": tr["emergenza"] or (None if pr.get("completa") else "fermata prima della fine")}
            self.bb.evento(_t(time.time()), _t(self.ora_mac()), "metodi_comando", json.dumps(self.metodi_ris))
            self.dici("Prova del metodo di comando: " + ", ".join(
                f"{m} scatti {r['scatti']}°/s, errore {r['err']}° (max {r['err_max']}°), J3 volo {r['j3_volo']} / "
                f"terra {r['j3_terra']} Nm" for m, r in ris.items()), "trotto")
        mx = tr["max"]
        if tr["impara"]["A"] or tr["impara"]["B"]:
            self.bb.evento(_t(time.time()), _t(self.ora_mac()), "coppia_imparata",
                           json.dumps({c: {str(m): round(v, 2) for m, v in d.items()} for c, d in tr["impara"].items()}))
        self.trotto_ris = {"passi": tr["passi"], "avanzato_mm": round(tr["b"]), "verso": tr["verso"], "durata_s": round(time.monotonic() - tr["t0"], 1),
                           "j3_max": round(mx["j3"], 1), "j1_max": round(mx["j1"], 1), "temp_max": round(mx["temp"]),
                           "err_max": round(mx["err"], 1), "impara_max": round(mx.get("impara", 0.0), 1),
                           "yaw": round(tr.get("yaw_rel", 0.0), 1), "imu": bool(tr.get("imu_kmax")),
                           "rotazione": tr["verso"] in TROTTO_ROTAZIONI,
                           "girato": round(self._girato(tr), 1) if tr["verso"] in TROTTO_ROTAZIONI else None,
                           "imu_nota": tr.get("imu_nota", "")}
        if tr.get("corri"):                            # 30 nov: Corri, sblocco del livello successivo
            ok = (not tr["emergenza"] and tr["passi"] >= CORRI_PASSI_OK and tr["max"]["err"] <= CORRI_ERR_OK
                  and tr["max"]["temp"] < CORRI_T_OK)
            if ok:
                self.corri_ok = max(self.corri_ok, tr.get("corri_max") or tr["corri"])
            self.trotto_ris.update(corri=tr.get("corri_max") or tr["corri"], corri_ok=ok,
                                   v_media=round(tr["b"] / max(0.1, self.trotto_ris["durata_s"])))
        self.dici(f"{'Passo sul posto' if tr['sul_posto'] else 'Trotto'} finito: {tr['passi']} passi, "
                  + (f"girato {tr['b']:.0f}° comandati" + (f" ({self._girato(tr):.0f}° dall'IMU)" if tr.get("yaw_ult") is not None else "")
                     if tr["verso"] in TROTTO_ROTAZIONI else
                     f"{'avanzato' if tr['verso'] == 'avanti' else 'spostato ' + verso_testo(tr['verso'])} {tr['b'] / 10:.0f} cm")
                  + f" in {self.trotto_ris['durata_s']:.0f} s. Max: J3 {mx['j3']:.1f} Nm, "
                  f"J1 {mx['j1']:.1f} Nm, {mx['temp']:.0f} °C, errore {mx['err']:.1f}°"
                  + ("" if tr["sul_posto"] or tr.get("yaw_ult") is None else
                     f", girato {tr['yaw_rel']:+.1f}° ({'+ = a destra'}"
                     + (", con l'IMU" if tr.get("imu_kmax") else "") + ")"), "trotto")
        if tr["poi_siedi"]:
            self.siediti()
        elif tr.get("ritorno"):
            ik["target"] = self.ik_campo(tr["ritorno"], dict(tr["base"]))   # torna alla posa di prima

    def stato_trotto(self):
        tr = self.trotto
        out = {"par": self.trotto_par, "ris": self.trotto_ris, "comp_ok": bool(self.attrito_ris),
               "metodi_ris": self.metodi_ris}
        if tr:
            f = tr["fase"] or {}
            volo = list(TROTTO_COPPIE[f["coppia"]]) if f.get("tipo") == "volo" else (
                [g for g in (1, 2, 3, 4) if tr["z"][g] > 0.5])
            pr = tr["prova"]
            if pr:
                out["prova"] = {"metodo": tr["metodo"], "nome": METODI_NOMI[tr["metodo"]], "i": pr["i"] + 1,
                                "n": len(pr["ordine"]), "voli": pr["voli"], "voli_metodo": METODO_VOLI}
            out.update({"attivo": True, "sul_posto": tr["sul_posto"], "verso": tr["verso"], "fase": f.get("tipo"), "metodo": tr["metodo"],
                        "p": round(min(1.0, tr["t"] / f["dur"]), 2) if f.get("dur") else 0.0,
                        "corso": tr["par"], "chiusura": tr["chiusura"],
                        "coppia": f.get("coppia"), "volo": volo, "passi": tr["passi"],
                        "avanzato_mm": round(tr["b"]), "stop": tr["stop"], "emergenza": tr["emergenza"],
                        "imu": tr.get("imu_on", False), "yaw": round(tr.get("yaw_rel", 0.0), 1),
                        "yaw_k": round(tr.get("yaw_k", 0.0), 3),
                        "rotazione": tr["verso"] in TROTTO_ROTAZIONI, "gira_di": tr.get("gira_di", 0.0),
                        "vivo": tr.get("vivo", False), "x": round(tr["par"]["x"], 1),
                        "curva_r": round(1.0 / tr["curva"]) if abs(tr.get("curva", 0.0)) > 1e-5 else None,
                        "girato": round(self._girato(tr), 1) if tr["verso"] in TROTTO_ROTAZIONI else None,
                        "max": {k: round(v, 1) for k, v in tr["max"].items()},
                        "durata_s": round(time.monotonic() - tr["t0"], 1),
                        "rel": {str(g): round(tr["u"][g] - tr["b"]) for g in (1, 2, 3, 4)}})
        return out

    def stato_attrito(self):
        at = self.ik.get("attrito") if self.ik else None
        out = {"ris": self.attrito_ris}
        if at:
            fatto = (at["giro"] + (0.5 if at["dir"] == "giu" else 0.0)) / ATTRITO_GIRI
            out["attivo"] = {"fase": at["fase"], "giro": at["giro"] + 1, "giri": ATTRITO_GIRI, "dir": at["dir"],
                             "avanz": round((fatto + (1.0 if at["fase"] == "con" else 0.0)) / 2, 3)}
        return out

    # ---- taratura dell'attrito dei joint 3 (in piedi, il corpo sale e scende)
    def attrito_avvia(self):
        motivo = self._in_piedi_libero("Taratura dell'attrito")
        if motivo:
            return self.dici(motivo.replace("rifiutato", "rifiutata"))
        ik = self.ik
        h0 = ik["set"]["h"]
        su = dict(ik["set"], h=h0 + ATTRITO_CORSA)
        a, prob = astra_ik.valuta(su)
        if a is None or prob:
            return self.dici(f"Taratura dell'attrito rifiutata: {ATTRITO_CORSA:.0f} mm piu' in alto esce dai limiti")
        ik["attrito"] = {"fase": "senza", "giro": 0, "dir": "su", "h0": h0, "comp": {},
                         "dati": {}, "t0": time.monotonic()}
        ik["target"] = su
        self.bb_auto("taratura attrito J3")
        self.dici(f"Taratura dell'attrito dei joint 3: su e giu' di {ATTRITO_CORSA:.0f} mm, {ATTRITO_GIRI} volte senza "
                  f"e {ATTRITO_GIRI} con la compensazione (~{4 * ATTRITO_GIRI * ATTRITO_CORSA / ATTRITO_VEL:.0f} s)",
                  "attrito")

    def attrito_ferma(self, motivo="richiesta dalla GUI"):
        ik = self.ik
        if not ik or not ik.get("attrito"):
            return
        at = ik.pop("attrito")
        ik["target"] = dict(ik["set"], h=at["h0"])
        for g in self.giunti.values():
            g["ff"] = 0.0
        self.dici(f"Taratura dell'attrito fermata ({motivo}): il corpo torna a {at['h0']:.0f} mm", "attrito")

    def _attrito_campiona(self, ik, at):
        """Un campione per joint 3 mentre il corpo si muove a velocita' costante (meta' centrale della corsa)."""
        h = ik["set"]["h"] - at["h0"]
        if not 0.2 * ATTRITO_CORSA <= h <= 0.8 * ATTRITO_CORSA:
            return
        comandati = self.ik_gradi(ik["angoli"])
        for m in (13, 23, 33, 43):
            u = self.ultimo.get(m)
            if not u or u["pos"] is None or u.get("torque") is None:
                continue
            d = at["dati"].setdefault(f"{m}_{at['fase']}_{at['dir']}", [])
            d.append((u["torque"], self.gradi(m, u["pos"]) - comandati[m]))

    def _attrito_calcola(self, at, fase):
        out = {}
        for m in (13, 23, 33, 43):
            su, giu = at["dati"].get(f"{m}_{fase}_su", []), at["dati"].get(f"{m}_{fase}_giu", [])
            if len(su) < 10 or len(giu) < 10:
                continue
            tsu, tgiu = sum(x[0] for x in su) / len(su), sum(x[0] for x in giu) / len(giu)
            esu, egiu = sum(x[1] for x in su) / len(su), sum(x[1] for x in giu) / len(giu)
            out[m] = {"attrito": abs(tsu - tgiu) / 2, "errore": abs(esu - egiu) / 2,
                      "isteresi_deg": abs(esu - egiu)}
        return out

    def aggiorna_attrito(self, ik):
        at = ik["attrito"]
        self._attrito_campiona(ik, at)
        if abs(ik["set"]["h"] - ik["target"]["h"]) >= 0.5:
            return
        if at["dir"] == "su":
            at["dir"] = "giu"
            ik["target"] = dict(ik["target"], h=at["h0"])
            return
        at["giro"] += 1
        if at["giro"] < ATTRITO_GIRI:
            at["dir"] = "su"
            ik["target"] = dict(ik["target"], h=at["h0"] + ATTRITO_CORSA)
            return
        if at["fase"] == "senza":
            senza = self._attrito_calcola(at, "senza")
            if len(senza) < 4:
                return self.attrito_ferma("pochi dati: il corpo si e' mosso troppo poco?")
            at["senza"] = senza
            at["comp"] = {m: min(COMP_MAX, ATTRITO_FRAZ * r["attrito"]) for m, r in senza.items()}
            at["fase"], at["giro"], at["dir"] = "con", 0, "su"
            ik["target"] = dict(ik["target"], h=at["h0"] + ATTRITO_CORSA)
            self.dici("Taratura dell'attrito: attrito " + ", ".join(f"{m} {r['attrito']:.1f} Nm" for m, r in senza.items())
                      + ". Ora con la compensazione", "attrito")
            return
        con = self._attrito_calcola(at, "con")
        ik.pop("attrito")
        for g in self.giunti.values():
            g["ff"] = 0.0
        ris = {"data": time.strftime("%d/%m %H:%M", time.localtime(self.ora_mac() or time.time())), "comp": {str(m): round(c, 2) for m, c in at["comp"].items()},
               "righe": {str(m): {"attrito": round(at["senza"][m]["attrito"], 2), "comp": round(at["comp"][m], 2),
                                  "errore_senza": round(at["senza"][m]["errore"], 2),
                                  "errore_con": round(con[m]["errore"], 2) if m in con else None,
                                  "attrito_residuo": round(con[m]["attrito"], 2) if m in con else None}
                         for m in at["senza"]}}
        self.attrito_ris = ris
        try:
            with open(ATTRITO_FILE, "w") as f:
                json.dump(ris, f)
        except Exception as e:
            print(f"Taratura dell'attrito: file non salvato ({e})", flush=True)
        self.bb.evento(_t(time.time()), _t(self.ora_mac()), "attrito_j3", json.dumps(ris))
        self.dici("Taratura dell'attrito finita: " + ", ".join(
            f"{m} {r['attrito']:.1f} Nm, errore {r['errore_senza']:.2f}°→{r['errore_con'] if r['errore_con'] is not None else '—'}°"
            for m, r in ris["righe"].items()), "attrito")

    def show_avvia(self):
        if self.caduta or self.peso or self.trotto:    # 30 nov
            return self.dici("Show rifiutato: prima chiudi salto, atterraggio, trotto o taratura del peso")
        caldi = [m for m in IDS if (self.ultimo.get(m, {}).get("temp") or 0) >= SHOW_T_MAX]
        if caldi:
            return self.dici("Show rifiutato: giunti caldi (" + ", ".join(map(str, caldi))
                             + f"), serve sotto {SHOW_T_MAX:.0f} °C")
        # tutta la traiettoria e' stata controllata all'avvio del server (prepara_calcoli)
        if PRONTO["show_motivo"]:
            return self.dici("Show rifiutato: " + PRONTO["show_motivo"])
        ik = self.ik
        if ik and ik.get("modo", "corpo") == "corpo" and ik.get("fase") == "attiva":
            p = self.posa_in_piedi()
            if ik.get("show") or ik.get("poi_siedi"):
                return
            if ik.get("riassesta") or self.trotto or ik.get("attrito"):
                return self.dici("Show rifiutato: aspetta la fine del movimento in corso")
            if ik.get("assesta"):
                ik["poi_show"] = True
                return self.dici("Show: parte appena il corpo arriva alla posa in piedi")
            if not all(abs(ik["set"][k] - p[k]) < 0.5 for k in p):
                return self.dici("Show rifiutato: prima Posa in piedi (il corpo non e' nella posa di partenza)")
            ik["target"] = dict(p)
            ik["show"] = {"t": 0.0, "fase": None, "t_pausa": None}
            return self.dici(f"Show: parte da in piedi ({PRONTO['show_durata']:.1f} s, poi seduta)")
        if ik:
            return self.dici("Show rifiutato: prima Esci dalla modalita' in corso")
        self.alzati_avvia()
        if self.ik and self.ik.get("modo") == "alzati":
            self.ik["poi_show"] = True
            self.dici(f"Show: alzata, {PRONTO['show_durata']:.1f} s di mosse, seduta")

    def show_ferma(self, motivo="richiesta dalla GUI"):
        ik = self.ik
        if ik and ik.get("modo") in ("alzati", "corpo") and not ik.get("show") and ik.pop("poi_show", None):
            return self.dici("Show annullato: finita l'alzata resto in piedi")
        if ik and ik.get("show"):
            ik.pop("show")
            for g in self.giunti.values():
                g["vff"] = 0.0
            ik["target"] = dict(ik["set"])
            self.dici(f"Show fermato ({motivo}): resto nella posa attuale. Siediti o Posa in piedi")

    def aggiorna_show(self, ik, ora, dt):
        sh = ik["show"]
        comandati = self.ik_gradi(ik["angoli"])
        err = {m: abs(self.gradi(m, self.ultimo[m]["pos"]) - comandati[m])
               for m in comandati if self.ultimo.get(m) and self.ultimo[m]["pos"] is not None
               and m not in self.esclusi}
        peggiore = max(err, key=err.get) if err else None
        if peggiore is not None and err[peggiore] > SHOW_ERR:      # un giunto non segue: il tempo aspetta
            for g in self.giunti.values():
                g["vff"] = 0.0
            if sh["t_pausa"] is None:
                sh["t_pausa"] = ora
            ik["problemi"] = [f"giunto {peggiore} indietro di {err[peggiore]:.1f}°"]
            if ora - sh["t_pausa"] > ALZATI_PAUSA_MAX_S:
                self.bb_auto("show fermo")
                self.show_ferma(f"il giunto {peggiore} non segue ({err[peggiore]:.1f}°)")
            return
        sh["t_pausa"] = None
        sh["t"] += dt
        tab, nomi = PRONTO["show_tab"], PRONTO["show_nomi"]
        x = sh["t"] / SHOW_DT
        i = int(x)
        if sh["t"] >= PRONTO["show_durata"] or i + 1 >= len(tab):  # finito: dritto, poi seduta
            ik.pop("show")
            for g in self.giunti.values():
                g["vff"] = 0.0
            p = self.posa_in_piedi()
            ik["set"], ik["target"], ik["problemi"] = dict(p), dict(p), []
            self.dici("Show: mosse finite")
            return self.siediti()
        if nomi[i] != sh["fase"]:
            sh["fase"] = nomi[i]
            self.dici(f"Show: {nomi[i].lower()}")
        # angoli gia' calcolati e controllati all'avvio: qui solo interpolazione
        fr = x - i
        (posa, a0), (_, a1) = tab[i], tab[i + 1]
        g0, g1 = self.ik_gradi(a0), self.ik_gradi(a1)
        ik["problemi"], ik["set"], ik["target"], ik["angoli"] = [], posa, dict(posa), a0
        for m in g0:
            g = self.giunti.get(m)
            if g:
                lo, hi = self.corsa(m)
                gr = g0[m] + (g1[m] - g0[m]) * fr
                g["giri"], g["vel"], g["t_blocco"] = self.giri(m, max(lo, min(hi, gr))), "ik", None
                g["vff"] = self.cal["versi"][m] * ((g1[m] - g0[m]) / SHOW_DT) / 360.0

    def stato_ik(self):
        ik = self.ik
        out = {"blocco": self.ik_blocco() if not ik else "", "fase": ik["fase"] if ik else None,
               "blocco_gamba": self.ik_blocco(gamba=True) if not ik else "",
               "mappa_confermata": IK_MAPPA_CONFERMATA, "in_piedi_tx": IN_PIEDI_TX,
               "modo": ik.get("modo", "corpo") if ik else None, "gamba": ik.get("gamba") if ik else None,
               "campo_gamba": {k: list(v) for k, v in IK_GAMBA_CAMPO.items()},
               "limiti": {k: list(v) for k, v in astra_ik.LIMITI.items()},
               "campo": {k: list(v) for k, v in IK_CAMPO.items()}, "neutra": astra_ik.NEUTRA}
        out["show_durata"] = round(ALZATI_S + PRONTO["show_durata"] + PRONTO["durata_seduta"], 1)
        if ik and (ik.get("show") or ik.get("poi_show")):
            sh = ik.get("show")
            out["show"] = {"t": round(sh["t"], 2) if sh else 0.0, "tot": round(PRONTO["show_durata"], 2),
                           "fase": (sh["fase"] if sh else None) or "Alzata"}
        if ik and ik.get("modo") == "alzati":
            out.update(s=round(ik["s"], 3), verso=ik["verso"], problemi=ik["problemi"],
                       altezza=round(self.altezza_percorso(ik["s"], ik.get("h_top")), 0),
                       angoli={str(g): [round(x, 1) for x in a] for g, a in ik["angoli"].items()})
        elif ik:
            if ik.get("assesta"):
                out["assesta"] = True
            if ik.get("riassesta"):
                out["riassesta"] = ik["riassesta"]["fase"]
            if ik.get("poi_trotto"):
                out["poi_trotto"] = True
            if ik.get("guida"):
                out["guida"] = True
            out.update(target={k: round(v, 1) for k, v in ik["target"].items()},
                       set={k: round(v, 1) for k, v in ik["set"].items()},
                       problemi=ik["problemi"],
                       angoli={str(g): [round(x, 1) for x in a] for g, a in ik["angoli"].items()})
        return out

    def stato_giunti(self):
        out = {"cal": self.cal is not None, "cal_info": self.cal_info,
               "vel_nomi": {k: round(v * 360, 1) for k, v in GIUNTO_VEL.items()},
               "coppia_max": GIUNTO_COPPIA_NM, "tenuti": {}, "gradi": {}, "corsa": {}}
        if not self.cal:
            return out
        for m in IDS:
            u = self.ultimo.get(m)
            if u and u["pos"] is not None:
                out["gradi"][str(m)] = round(self.gradi(m, u["pos"]), 2)
            out["corsa"][str(m)] = [round(x, 1) for x in self.corsa(m)]
        for m, g in self.giunti.items():
            out["tenuti"][str(m)] = {"bersaglio": round(self.gradi(m, g["giri"]), 2), "vel": g["vel"]}
        return out

    # ---- reazioni
    def policy_attiva(self):
        return bool(self.policy is not None and self.policy.m)

    def angoli_attuali_canonici(self):
        """6 dic: angoli canonici {gamba: (j1, j2, kn)} dalle letture (per sedersi dalla posa della policy)."""
        zero = {1: 0.0, 2: 0.0, 3: IK_GINOCCHIO_A_ZERO}
        out = {}
        for g in (1, 2, 3, 4):
            a = []
            for j in (1, 2, 3):
                m = 10 * g + j
                u = self.ultimo.get(m)
                if not u or u.get("pos") is None:
                    return None
                a.append(IK_SEGNO[m] * self.gradi(m, u["pos"]) + zero[j])
            out[g] = tuple(a)
        return out

    def attivi(self):
        """Moteus che in questo momento stanno dando coppia per un nostro comando."""
        return {m for m in IDS if self.ultimo.get(m, {}).get("mode") not in (None, MODO_STOP, MODO_FAULT)}

    def _allarme(self, tipo, motivo):
        """Reazione automatica (non chiesta dalla GUI): la GUI mostra una finestra rossa con giunti e motivo."""
        giunti = {str(m): a for m, a in sorted(self.esclusi.items())}
        self.allarme = {"id": time.monotonic(), "tipo": tipo, "motivo": motivo, "giunti": giunti,
                        "ora": time.strftime("%H:%M:%S", time.localtime(self.ora_mac() or time.time()))}
        self.bb_auto(f"allarme: {motivo}", subito=True)

    def accuccia(self, motivo):
        """Reazioni A e B: i giunti attivi e sani tornano a riposo, poi stop a tutti."""
        if self.fase == LETTURA:
            return
        if self.fase == ARMATO and self.policy is not None and self.policy.pace_attivo():
            return self.policy.pace_interrompi(motivo)     # 8 Dec: on the box: damping then motors off, never sit
        if self.fase == ARMATO and not motivo.startswith(("STOP dalla GUI", "richiesto dalla GUI")):
            self._allarme("accucciamento", motivo)
        if self.fase == ARMATO:
            self.verso = None
            self.pj3 = None
            self.caduta, self.peso = None, None
            in_piedi = self.ik and self.ik.get("modo") in ("alzati", "corpo") and self.ik.get("angoli")
            trottava, self.trotto = self.trotto, None
            da_policy = self.angoli_attuali_canonici() if self.policy_attiva() else None   # 6 dic
            if self.policy is not None:
                self.policy.annulla()
            if da_policy:  # dalla policy: seduta in linea retta dagli angoli misurati
                self.seduta = {"a0": da_policy, "s0": None, "h_top": None, "t0": time.monotonic(), "tieni_j1": True,
                               "T": SEDUTA_STOP_S * max(0.2, min(1.5, max(a[2] / 108.0 for a in da_policy.values())))}
            elif in_piedi:   # da in piedi: prima una seduta coordinata, poi il riposo
                a0 = trottava["angoli"] if trottava else self.ik["angoli"]
                s0, h_top = None, None   # sul percorso di alzata (o nella posa in piedi): si scende lungo il percorso
                if trottava:
                    pass                  # piedi spostati dal trotto: seduta in linea retta dagli angoli attuali
                elif self.ik.get("modo") == "alzati":
                    s0, h_top = self.ik["s"], self.ik.get("h_top")
                elif all(abs(self.ik["set"][k] - v) < 2.0 for k, v in self.posa_in_piedi().items()):
                    s0 = 1.0
                elif (all(abs(self.ik["set"][k] - v) < 2.0 for k, v in self.posa_in_piedi().items() if k != "h")
                      and IN_PIEDI_H <= self.ik["set"]["h"] <= IN_PIEDI_H + ALZATA_SOPRA_MM + 1.0):
                    s0, h_top = 1.0, self.ik["set"]["h"]     # nella discesa finale, sopra la posa in piedi
                quota = s0 if s0 is not None else max(a[2] / 108.0 for a in a0.values())
                self.seduta = {"a0": a0, "s0": s0, "h_top": h_top, "t0": time.monotonic(),
                               "T": SEDUTA_STOP_S * max(0.2, min(1.5, quota))}
            self.giunti = {}
            self.ik = None
            if self.home:
                self.home = None
                self.home_esito = (False, "interrotto: " + motivo, time.time())
            if self.micro:
                self.micro = None
                self.micro_esito = (False, "interrotto: " + motivo, time.time())
            self.bb_auto(motivo)
            self.accuccianti = {m for m in self.attivi() if m not in self.esclusi
                                and (self.ultimo[m]["mode"] != MODO_TIMEOUT or m in self.ripresa)}
            self.t_accuccia = time.monotonic()
            self.motivo_accuccia = motivo
            self.fase = ACCUCCIA
            self.dici("Accucciamento: " + motivo + (" (prima seduta coordinata)" if self.seduta else ""))

    def taglia(self, motivo):
        """Reazione C: stop secco a tutti, subito."""
        if self.fase == LETTURA:
            return
        if self.micro:
            self.micro_esito = (False, "interrotto: " + motivo, time.time())
        if motivo != "richiesto dalla GUI":
            self._allarme("taglio", motivo)
        self.bb_auto("TAGLIO " + motivo)
        self._fine("TAGLIO: " + motivo)

    def _fine(self, testo):
        if self.policy is not None:
            self.policy.annulla()
        self.pj3 = None
        self.caduta, self.peso = None, None
        self.trotto = None
        self.seduta = None
        self.micro = None
        self.verso = None
        self.giunti = {}
        self.ik = None
        if self.home:
            self.home_esito = (False, "interrotto", time.time())
        self.home = None
        self.fase, self.proprietario = LETTURA, None
        self.accuccianti = set()
        self.stop_una_volta = set(IDS)
        self.enc_anomalo = set()
        self.esclusi = {}
        self.dici(testo)
        self.bb.fine_run(time.monotonic())

    def in_frenata(self):
        """1 dic: come _protetto ma senza effetti (non avvia il tempo): spinta, caduta o impatto in corso."""
        cd = self.caduta
        if not cd or self.fase != ARMATO or cd.get("fase") not in ("spinta", "cade", "impatto"):
            return False
        return self.t_protetto is None or time.monotonic() - self.t_protetto < PROTEZIONE_MAX_S

    def _salto_in_frenata(self, dp, dt_, vv):
        """1 dic: salto dell'encoder durante spinta/caduta/impatto spiegabile come movimento vero (vedi
        ENC_FRENATA_MAX_DEG): stesso verso della velocita' letta, sotto i limiti assoluti."""
        if not self.in_frenata() or not vv or dt_ <= 0:
            return False
        if abs(dp) / dt_ > VEL_ENC_ASSOLUTO or abs(dp) * 360.0 > ENC_FRENATA_MAX_DEG:
            return False
        return any(v * dp > 0 and abs(v) >= ENC_FRENATA_VMIN for v in vv)

    def _protetto(self):
        """25 nov sera: True mentre il robot cade o frena un atterraggio (caduta, piu' avanti il salto). In quel
        momento seduta e taglio automatici farebbero cedere le gambe: si rimandano a fine frenata (al massimo
        PROTEZIONE_MAX_S). STOP e TAGLIA dalla GUI restano immediati."""
        cd = self.caduta
        dentro = bool(cd) and self.fase == ARMATO and cd.get("fase") in ("spinta", "cade", "impatto")
        if not dentro:
            self.t_protetto = None
            return False
        ora = time.monotonic()
        if self.t_protetto is None:
            self.t_protetto = ora
        return ora - self.t_protetto < PROTEZIONE_MAX_S

    def _rimanda(self, motivo):
        if not self.reazione_rimandata:
            self.reazione_rimandata = motivo
            self.bb_auto("rimandata: " + motivo)
            self.dici(f"Durante l'atterraggio: {motivo}. Finisco la frenata, poi mi siedo", "caduta")

    def sorveglia(self):
        """A ogni ciclo: black box automatica; da armato decide se e come reagire."""
        in_fault = {m for m in IDS if self.ultimo.get(m, {}).get("mode") == MODO_FAULT}
        nuovi_fault = in_fault - self.fault_visti
        self.fault_visti = in_fault
        if nuovi_fault:
            self.bb_auto("fault " + ",".join(map(str, sorted(nuovi_fault))))
        t = self.tmax()
        if t is not None and t >= BB_T_AUTO and not getattr(self, "_t_alta", False):
            self._t_alta = True
            self.bb_auto(f"temperatura {t:.0f}")
        elif t is not None and t < BB_T_AUTO - 2:
            self._t_alta = False

        if self.fase == ARMATO:
            self.aggiorna_micro()
            self.aggiorna_verso()
            self.aggiorna_giunti()
            self.aggiorna_homing()
            self.aggiorna_pj3()
            for nome, fn in (("test di caduta", self.aggiorna_caduta), ("taratura del peso", self.aggiorna_peso)):
                try:                                  # 25 nov: un errore nelle prove nuove non deve fermare il ciclo
                    fn()
                except Exception as e:
                    self.caduta, self.peso = None, None
                    self.bb_auto(f"errore nel {nome}")
                    self.dici(f"Errore nel {nome} ({type(e).__name__}: {e}): prova fermata, resto in piedi")
            self.aggiorna_ik()
            if self.policy_attiva():
                try:
                    self.policy.aggiorna()
                except Exception as e:                # 6 dic: un errore nella policy -> seduta, mai motori molli
                    self.bb_auto("errore nella policy")
                    self.accuccia(f"errore nella policy ({type(e).__name__}: {e})")

        if self.fase == LETTURA:
            self.enc_anomalo = set()      # in sola lettura un salto non conta (giunti mossi a mano)
            self.reazione_rimandata, self.t_protetto = None, None
            return

        protetto = self._protetto()
        if not protetto and self.reazione_rimandata and self.fase == ARMATO:
            motivo, self.reazione_rimandata = self.reazione_rimandata, None
            return self.accuccia(motivo + " (rimandata a fine atterraggio)")

        nuovi = {}
        for m in IDS:
            a = self.anomalia(m)
            if a == "timeout" and m in self.ripresa and time.monotonic() - self.t_ripresa < RIPRESA_S:
                continue                      # sta uscendo dal timeout (stop mandato), non e' nuovo
            if a and m not in self.esclusi:
                nuovi[m] = a
        # Timeout causato da uno stallo del NOSTRO ciclo (16 nov: 0,3 s fermo -> tutti in timeout ->
        # TAGLIO -> robot caduto). I moteus sono sani: uno stop di un giro li fa uscire dal timeout,
        # poi si riprende a comandarli e ci si siede in modo coordinato invece di tagliare.
        if (nuovi and all(a == "timeout" for a in nuovi.values())
                and time.monotonic() - self.t_stallo < RIPRESA_S and self.fase in (ARMATO, ACCUCCIA)):
            self.ripresa |= set(nuovi)
            self.t_ripresa = time.monotonic()
            self.stop_una_volta |= set(nuovi)
            self.bb_auto("timeout dopo stallo del ciclo")
            if self.fase == ARMATO and protetto:
                self._rimanda(f"il ciclo si e' fermato e {len(nuovi)} moteus sono andati in timeout")
            elif self.fase == ARMATO:
                return self.accuccia(f"il ciclo si e' fermato e {len(nuovi)} moteus sono andati in timeout: "
                                     "ripresi, mi siedo")
            self.dici(f"{len(nuovi)} moteus in timeout dopo uno stallo del ciclo: ripresi")
            nuovi = {}
        if nuovi:
            in_accuccia = self.fase == ACCUCCIA
            self.esclusi.update(nuovi)
            # stop a chi ha l'encoder anomalo o e' in fault (con l'encoder sbagliato il moteus
            # puo' rompersi); un muto non riceve niente, uno in timeout si frena gia' da solo
            self.stop_una_volta |= {m for m, a in nuovi.items() if a.startswith("encoder") or a.startswith("fault")}
            for m, a in nuovi.items():
                if a.startswith("encoder"):
                    self.enc_errori[m] = a.replace("encoder: ", "") + time.strftime(
                        " alle %H:%M", time.localtime(self.ora_mac() or time.time()))
            elenco = ", ".join(f"{m} ({a})" for m, a in sorted(self.esclusi.items()))
            gambe = {gamba(m) for m in self.esclusi}
            # 25 nov sera: niente piu' taglio subito con piu' gambe o piu' encoder (dal 16 nov: TAGLIO). Da in
            # piedi il taglio fa cadere il robot: prima la seduta (i giunti anomali sono gia' fermi), il taglio
            # solo se la seduta non finisce in tempo (ACCUCCIA_TIMEOUT_S). Durante un atterraggio si aspetta.
            self.bb_auto("anomalia su " + elenco)
            if in_accuccia:
                self.accuccianti -= set(self.esclusi)
                self.dici(f"Altra anomalia durante l'accucciamento ({elenco}): fermati quei giunti, continuo a sedermi")
            elif protetto:
                self._rimanda(("anomalie su piu' gambe: " if len(gambe) >= 2 else "anomalia su ") + elenco)
            else:
                self.accuccia(("anomalie su piu' gambe: " if len(gambe) >= 2 else "anomalia su ") + elenco)
                self.accuccianti -= set(self.esclusi)

        if self.fase == ARMATO:
            motivo = self.problema_generale()
            if motivo and protetto:
                self._rimanda(motivo)                       # 25 nov: si finisce la frenata, poi ci si siede
            elif motivo:
                self.accuccia(motivo)

        if self.fase == ACCUCCIA and self.seduta:
            sd = self.seduta
            if time.monotonic() - sd["t0"] >= sd["T"]:
                self.seduta = None
                self.t_accuccia = time.monotonic()     # da qui il tempo dell'accucciamento normale
            return
        if self.fase == ACCUCCIA:
            self.accuccianti -= set(self.esclusi)
            arrivati = all(abs(self.ultimo[m]["pos"] - RIPOSO[m]) <= ACCUCCIA_TOLL for m in self.accuccianti)
            if arrivati:
                self._fine("A riposo, in sola lettura. Motivo: " + (getattr(self, "motivo_accuccia", "")
                           or self.evento.replace("Accucciamento: ", "")))
            elif time.monotonic() - self.t_accuccia > ACCUCCIA_TIMEOUT_S:
                self.taglia("accucciamento non finito in tempo")

    def comandi(self):
        """Comando da mandare a ogni moteus in questo ciclo."""
        c = {}
        # --- QUI andra' il controllo dei motori, solo se self.fase == ARMATO ---
        mc = self.micro
        if self.fase == ARMATO and mc and mc["pausa_fino"] is None:
            for m, g in mc["giunti"].items():
                if g["fase"] in ("andata", "ritorno"):
                    bersaglio = g["p0"] + (g["verso"] * g["delta"] if g["fase"] == "andata" else 0.0)
                    c[m] = ("pos", bersaglio, dict(
                        velocity=0.0, maximum_torque=MICRO_COPPIA_NM, kp_scale=MICRO_KP_SCALE,
                        kd_scale=MICRO_KD_SCALE, velocity_limit=MICRO_VEL, accel_limit=MICRO_ACCEL))
        if self.fase == ARMATO:
            for m, g in self.giunti.items():
                if m in self.esclusi:          # 25 nov: fermato per anomalia (stop gia' mandato), finche' si aspetta
                    continue                   # la fine dell'atterraggio non riceve altri comandi
                # velocity = velocita' prevista del bersaglio (alzata/seduta): senza, il termine kd
                # (45 Nm·s/giro) frena il movimento, ~5 Nm in piu' sul ginocchio a 45 gradi/s
                bersaglio = g["giri"]
                vlim = GIUNTO_VEL[g["vel"]]
                alim = (SHOW_ACCEL if self.ik and self.ik.get("show") else 1.0) if g["vel"] == "ik" else GIUNTO_ACCEL
                if self.trotto and g["vel"] == "ik":
                    scalini, vlim, alim = METODI.get(self.trotto["metodo"], METODI["A"])
                    if not scalini and g.get("t_cmd"):
                        # senza scalini: il bersaglio avanza alla velocita' prevista dall'ultimo calcolo
                        gr = self.gradi(m, g["giri"] + g.get("vff", 0.0) * min(time.monotonic() - g["t_cmd"], 0.02))
                        lo, hi = self.corsa(m)
                        bersaglio = self.giri(m, max(lo, min(hi, gr)))
                    ora_c, rif = time.monotonic(), g.get("salto_rif")
                    if rif is not None and abs(bersaglio - rif[0]) * 360.0 > TROTTO_SALTO_BASE + (DIN_SALTO_VEL if self.dinamica else TROTTO_SALTO_VEL) * (ora_c - rif[1]):
                        salto = abs(bersaglio - rif[0]) * 360.0
                        bersaglio, g["vff"] = rif[0], 0.0                   # tiene il bersaglio di prima, fermo
                        self._trotto_emergenza(f"bersaglio del giunto {m} saltato di {salto:.1f}° in un ciclo")
                    else:
                        g["salto_rif"] = (bersaglio, ora_c)
                kp_s, kd_s, coppia = 1.0, 1.0, g.get("coppia", GIUNTO_COPPIA_NM)
                if g["vel"] == "ik":
                    if self.caduta and self.caduta.get("guadagni"):
                        kp_s, kd_s, coppia = self.caduta["guadagni"]     # profilo di atterraggio
                        if self.caduta.get("attivo") or self.caduta.get("libero"):
                            vlim, alim = -1.0, -1.0                       # discesa attiva: segue il Pi, niente filtri
                    elif self.dinamica:
                        coppia = NAN                                      # tutta quella della config (70 A)
                c[m] = ("pos", bersaglio, dict(
                    velocity=g.get("vff", 0.0), maximum_torque=coppia,
                    feedforward_torque=g.get("ff", 0.0) if g["vel"] == "ik" else 0.0,
                    kp_scale=kp_s, kd_scale=kd_s, velocity_limit=vlim, accel_limit=alim))
        if self.fase == ARMATO and self.policy_attiva():
            c.update(self.policy.comandi())          # 6 dic: durante la policy self.giunti e' vuoto
        pj = self.pj3
        if self.fase == ARMATO and pj and pj.get("cmd"):
            c[pj["ids"][0]] = pj["cmd"]                  # prove kd, movimenti, coppia-velocita' (aggiorna_pj3)
        elif self.fase == ARMATO and pj:
            if pj["tipo"] == "gioco":
                m = pj["ids"][0]
                t = time.monotonic() - pj["t0"]
                c[m] = ("pos", self.ultimo[m]["pos"] if self.ultimo.get(m) else pj["p0"], dict(
                    velocity=0.0, feedforward_torque=self.cal["versi"][m] * self.pj3_coppia(t),
                    maximum_torque=PJ3_GIOCO_NM + 0.5, kp_scale=0.0, kd_scale=PJ3_GIOCO_KD,
                    velocity_limit=GIUNTO_VEL["lento"], accel_limit=GIUNTO_ACCEL))
        vs = self.verso
        if self.fase == ARMATO and vs and vs["fase"] in ("andata", "attesa", "ritorno"):
            bersaglio = vs["p0"] + (vs["d"] if vs["fase"] in ("andata", "attesa") else 0.0)
            c[vs["m"]] = ("pos", bersaglio, dict(
                velocity=0.0, maximum_torque=VERSO_COPPIA_NM, kp_scale=1.0, kd_scale=1.0,
                velocity_limit=VERSO_VEL, accel_limit=0.5))
        if self.fase == ACCUCCIA and self.seduta and self.cal:
            sd = self.seduta
            u = min(1.0, (time.monotonic() - sd["t0"]) / sd["T"])
            if sd.get("s0") is not None:       # lungo il percorso: corpo avanti finche' si puo'
                bersagli = self.ik_gradi(self.alzati_angoli(sd["s0"] * profilo(1.0 - u), sd.get("h_top")))   # parte dolce
            else:                              # da una posa qualsiasi: in linea retta verso 0
                k1 = 1.0 if sd.get("tieni_j1") else (1.0 - u)   # 6 dic: dalla policy le anche restano ferme (piedi
                bersagli = self.ik_gradi({g: (a[0] * k1, a[1] * (1.0 - u), a[2] * (1.0 - u))   # stretti che non
                                          for g, a in sd["a0"].items()})                         # strisciano)
            for m in self.accuccianti:
                c[m] = ("pos", self.giri(m, bersagli[m]), dict(
                    velocity=0.0, maximum_torque=IK_COPPIA_NM, kp_scale=1.0, kd_scale=1.0,
                    velocity_limit=GIUNTO_VEL["ik"], accel_limit=GIUNTO_ACCEL))
        elif self.fase == ACCUCCIA:
            for m in self.accuccianti:
                c[m] = cmd_accuccia(m)
        for m in self.stop_una_volta:
            c[m] = ("stop",)
        self.stop_una_volta = set()
        self.ultimi_cmd = c
        return c

    def config_da_rileggere(self):
        return any("lettura non riuscita" in d for ds in self.cfg_diff.values() for d in ds)

    def snapshot(self):
        ora = time.monotonic()
        if ora - self.sys_t > 1.0:
            self.sys_cache, self.sys_t = self.sistema.leggi(), ora
        fault_t, margin = self._soglie()
        motors = {}
        for m in IDS:
            u = self.ultimo.get(m)
            if u is None:
                motors[str(m)] = {"ok": False, "anom": "muto"}
                continue
            motors[str(m)] = {
                "ok": not self.e_muto(m),
                "anom": self.esclusi.get(m, ""),
                "mode": u["mode"], "fault": u["fault"],
                "pos": num(u["pos"]), "vel": num(u["vel"]),
                "torque": num(u["torque"]), "q_A": num(u["q_A"]),
                "voltage": num(u["voltage"]), "temp": num(u["temp"]), "power": num(u["power"]),
            }
        sc = self.sistema_corrente()
        v_media, p_tot = sc["voltage"], sc["power"]
        nomi = {LETTURA: "Solo lettura", ARMATO: "ARMATO", ACCUCCIA: "ACCUCCIAMENTO"}
        sys_ = dict(self.sys_cache)
        sys_.update({
            "voltage": v_media, "power": p_tot,
            "current": (p_tot / v_media) if (p_tot is not None and v_media) else None,
            "loop_hz": len(self.cicli_t) / 2.0,
            "loop_max_ms": max(self.durate) * 1000 if self.durate else None,
            "loop_p99_ms": (sorted(self.periodi)[int(len(self.periodi) * 0.99)] * 1000
                            if len(self.periodi) > 100 else None),
            "lost_10s": len(self.perse),
            "ciclo_fermo_s": round(self.ciclo_fermo_s(), 2),
            "mode": nomi[self.fase] + (" (simulato)" if self.simulato else ""),
        })
        return {
            "t": time.time(), "simulated": self.simulato,
            "ciclo_fermo_s": round(self.ciclo_fermo_s(), 2),
            "phase": self.fase, "armed": self.armato,
            "arm_block": self.blocco_arm() if self.fase == LETTURA else "",
            "arm_warn": self.avviso_arm() if self.fase == LETTURA else "",
            "event": self.evento,
            "cfg": {"fault_temperature": fault_t, "temperature_margin": margin,
                    "t_arm_warn": T_ARM_AVVISO, "t_crouch": T_ACCUCCIA},
            "motors": motors, "sys": sys_, "imu": self.imu,
            "micro_running": self.micro is not None,
            "home_running": self.home is not None,
            "prova_j3": ({"tipo": self.pj3["tipo"], "ids": self.pj3["ids"],
                          "t": round(time.monotonic() - self.pj3["t0"], 1), "tot": round(self.pj3["tot"], 0)}
                         if self.pj3 else None),
            "prova_j3_ris": self.pj3_ris,
            "prova_j3_fase": (self.pj3 or {}).get("fase"),
            "conf_prova": {str(m): v for m, v in self.conf_prova.items() if v},
            "conf_scrive": bool(self.conf_coda), "conf_esito": self.conf_esito, "conf_auto": CONF_AUTO,
            "conf_rileggi": sorted(self.conf_rileggi), "caduta_migliore": CADUTA_MIGLIORE, "allarme": self.allarme,
            "kd_cfg": {str(m): (self.cfg.get(m) or {}).get("servo.pid_position.kd") for m in IDS},
            "dinamica": self.dinamica, "dinamica_abilitata": DINAMICA_ABILITATA,
            "corri": {"ok": self.corri_ok, "max": min(max(CORRI_LIVELLI), self.corri_ok + 1),
                      "livelli": {str(k): v for k, v in CORRI_LIVELLI.items()},
                      "attivo": (self.trotto or {}).get("corri")},
            "posture": POSTURE_DINAMICA,
            "caduta": self.stato_caduta(), "caduta_ris": self.caduta_ris[-20:],
            "peso": ({"i": self.peso["i"], "n": len(self.peso["seq"]), "fase": self.peso["fase"]}
                     if self.peso else None),
            "peso_ris": self.peso_ris,
            "giunti": self.stato_giunti(),
            "ik": self.stato_ik(),
            "trotto": self.stato_trotto(),
            "attrito": self.stato_attrito(),
            "verso": {"running": self.verso is not None, "domanda": self.domanda_verso(),
                      "risultati": {str(m): r for m, r in self.verso_risultati.items()}},
            "bb": {"recording": bool(self.bb.attiva and self.bb.attiva["tipo"] in ("manuale", "run")),
                   "auto": bool(self.bb.attiva and self.bb.attiva["tipo"] == "auto"),
                   "files": len(self.bb.file()), "last": self.bb.ultimo_file},
            "sanity": self.controlli(),
            "policy": self.policy.snapshot() if self.policy is not None else {"errore": "modulo astra_policy assente"},
        }


# 6 dic: comandi ammessi con la Policy attiva (tutto il resto potrebbe muovere i giunti insieme alla policy)
POLICY_CMD_AMMESSI = {"hb", "stop", "kill", "disarm", "policy", "bb_start", "bb_stop", "marker", "clock"}


# ------------------------------------------------------------- rete ---------
class Server:
    def __init__(self, stato, sorgente):
        self.stato, self.sorgente = stato, sorgente
        self.client = set()

    def esegui(self, msg, writer):
        st, cmd = self.stato, msg.get("cmd")
        if st.policy_attiva() and cmd not in POLICY_CMD_AMMESSI:   # 6 dic: durante la policy solo questi
            return st.dici(f"Comando '{cmd}' rifiutato: Policy attiva (prima Esci dalla policy, STOP resta immediato)")
        if cmd == "hb":
            if st.proprietario is writer:
                st.t_heartbeat = time.monotonic()
        elif cmd == "arm":
            st.arma(writer, bool(msg.get("force")))
        elif cmd == "disarm":
            st.accuccia("richiesto dalla GUI (DISARM)")
        elif cmd == "stop":
            st.accuccia("STOP dalla GUI")
        elif cmd == "kill":
            st.taglia("richiesto dalla GUI")
        elif cmd == "shutdown":
            asyncio.ensure_future(spegni_pi(st))
        elif cmd == "verso_avvia":
            st.avvia_verso()
        elif cmd == "verso_risposta":
            st.risposta_verso(str(msg.get("r", "")))
        elif cmd == "micro":
            st.avvia_micro()
        elif cmd == "calibrazione":
            st.carica_calibrazione(msg)
        elif cmd in ("ik_avvia", "ik_posa") and st.proprietario is not writer:
            st.dici("Comando al corpo rifiutato: solo dalla GUI che ha armato")
        elif cmd == "ik_gamba" and st.proprietario is not writer:
            st.dici("Comando alla gamba rifiutato: solo dalla GUI che ha armato")
        elif cmd == "ik_gamba":
            try:
                st.ik_gamba_avvia(int(msg.get("gamba")), msg.get("piede") or {})
            except (TypeError, ValueError):
                st.dici("Prova della gamba rifiutata: gamba non valida")
        elif cmd in ("alzati", "siediti", "alzati_pausa"):
            if st.proprietario is not writer:
                return st.dici("Comando rifiutato: solo dalla GUI che ha armato")
            {"alzati": st.alzati_avvia, "siediti": st.siediti, "alzati_pausa": st.alzati_pausa}[cmd]()
        elif cmd in ("prova_j3", "prova_j3_ferma", "prova_j3_continua"):
            if st.proprietario is not writer:
                return st.dici("Comando rifiutato: solo dalla GUI che ha armato")
            if cmd == "prova_j3":
                st.pj3_avvia(msg.get("tipo"), msg.get("gamba", 1), msg)
            elif cmd == "prova_j3_continua":
                st.pj3_continua()
            else:
                st.pj3_ferma()
        elif cmd == "conf_prova":
            st.conf_chiedi(str(msg.get("azione", "")), msg.get("gamba", 2))
        elif cmd == "dinamica":
            st.dinamica_imposta(bool(msg.get("on")))
        elif cmd in ("corri", "corri_tieni"):
            if st.proprietario is not writer:
                return st.dici("Comando rifiutato: solo dalla GUI che ha armato")
            if cmd == "corri":
                st.corri(msg)
            elif st.corri_tieni_t is not None:
                st.corri_tieni_t = time.monotonic()
        elif cmd in ("caduta", "caduta_fine", "caduta_passo", "peso", "peso_ferma", "salto", "salto_via",
                     "caduta_postura"):
            if st.proprietario is not writer and cmd in ("caduta", "caduta_passo", "peso", "salto", "salto_via",
                                                         "caduta_postura"):
                return st.dici("Comando rifiutato: solo dalla GUI che ha armato")
            {"caduta": lambda: st.caduta_avvia(msg), "salto": lambda: st.caduta_avvia(dict(msg, salto=True)),
             "caduta_postura": lambda: st.caduta_postura(msg),
             "salto_via": lambda: st.salto_via(msg), "caduta_fine": lambda: (st.dici("Aspetta: salto o atterraggio in corso (STOP resta immediato)")
                                     if (st.caduta or {}).get("fase") in ("spinta", "cade", "impatto")
                                     else st.caduta_fine("fermata dalla GUI")),
             "caduta_passo": lambda: st.caduta_passo(str(msg.get("azione", ""))),
             "peso": st.peso_avvia, "peso_ferma": lambda: st.peso_fine("fermata dalla GUI")}[cmd]()
        elif cmd == "sim_caduta" and st.simulato:      # test di caduta finto: terra, sospeso, cade (h in m)
            SIM_CADUTA.update(attivo=True, stato=msg.get("stato", "terra"), t=time.monotonic(),
                              h=float(msg.get("h", 0.05)))
        elif cmd in ("trotto", "trotto_param", "trotto_ferma", "attrito", "attrito_ferma", "prova_metodi",
                     "trotto_vivo", "guida"):
            if st.proprietario is not writer and cmd not in ("trotto_ferma", "attrito_ferma") \
                    and not (cmd == "guida" and not msg.get("on")):
                return st.dici("Comando rifiutato: solo dalla GUI che ha armato")
            if cmd == "trotto_vivo":
                st.trotto_vivo(msg)
            elif cmd == "guida":
                st.guida(msg)
            elif cmd == "trotto":
                st.trotto_comando(msg)
            elif cmd == "prova_metodi":
                st.trotto_avvia(dict(msg, sul_posto=True, prova_metodi=True))
            elif cmd == "trotto_param":
                st.trotto_param(msg)
            elif cmd == "trotto_ferma":
                st.trotto_ferma()
            elif cmd == "attrito":
                st.attrito_avvia()
            else:
                st.attrito_ferma()
        elif cmd == "riassesta":
            if st.proprietario is not writer:
                return st.dici("Comando rifiutato: solo dalla GUI che ha armato")
            st.riassesta()
        elif cmd in ("show", "show_ferma"):
            if st.proprietario is not writer:
                return st.dici("Comando rifiutato: solo dalla GUI che ha armato")
            st.show_avvia() if cmd == "show" else st.show_ferma()
        elif cmd == "ik_avvia":
            st.ik_avvia(msg.get("posa") or {})
        elif cmd == "ik_posa":
            st.ik_posa(msg.get("posa") or {})
        elif cmd == "ik_esci":
            st.ik_esci()
        elif cmd in ("giunti_home", "giunto_tieni", "giunto_vai") and st.ik:
            st.dici("Comando ai giunti rifiutato: modalita' corpo attiva (prima Esci)")
        elif cmd in ("giunti_home", "giunto_tieni", "giunto_vai", "giunto_rilascia") and st.pj3:
            st.dici("Comando ai giunti rifiutato: prova del joint 3 in corso (Ferma prova)")
        elif cmd in ("giunti_home", "giunto_tieni", "giunto_vai") and st.home:
            st.dici("Comando ai giunti rifiutato: homing in corso")
        elif cmd == "giunti_home":
            if st.proprietario is not writer:
                return st.dici("Comando ai giunti rifiutato: solo dalla GUI che ha armato")
            st.home_giunti(msg.get("vel"))
        elif cmd in ("giunto_tieni", "giunto_vai", "giunto_rilascia"):
            if st.proprietario is not writer and cmd != "giunto_rilascia":
                return st.dici("Comando al giunto rifiutato: solo dalla GUI che ha armato")
            m = msg.get("id")
            m = "tutti" if m == "tutti" else int(m) if str(m).isdigit() else None
            st.comando_giunto(cmd.split("_")[1], m, msg.get("gradi"), msg.get("vel"))
        elif cmd == "policy":
            self.policy_cmd(msg, writer)
        elif cmd == "bb_start":
            st.bb_manuale(True)
        elif cmd == "bb_stop":
            st.bb_manuale(False)
        elif cmd == "marker":
            st.marker(str(msg.get("text", ""))[:200])
        elif cmd == "clock":
            st.delta_mac = float(msg["t"]) - time.time()
        elif cmd == "sim_salto" and st.simulato and st.giunti.get(int(msg["id"])):   # bersaglio sbagliato finto
            st.giunti[int(msg["id"])]["giri"] += float(msg.get("gradi", 30.0)) / 360.0
        elif cmd == "sim_yaw" and st.simulato:         # yaw finto: deriva (gradi/s), segno della risposta, ferma
            for k_ in ("deriva", "segno", "ferma", "roll", "pitch"):     # 1 dic: roll / pitch in piu' (gradi)
                if k_ in msg:
                    SIM_YAW[k_] = msg[k_]
        elif cmd == "sim_stallo" and st.simulato:      # ferma il ciclo come un calcolo lungo
            time.sleep(float(msg.get("secondi", 0.3)))
        elif cmd and cmd.startswith("sim_") and st.simulato:
            self.sorgente.guasto(cmd, int(msg["id"]), msg.get("value"))

    def policy_cmd(self, msg, writer):
        """6 dic: Modalita' Policy. azione: verifica, auto (prova a mano), avvia (a terra), alfa, comando, esci."""
        st, a = self.stato, msg.get("azione")
        if st.policy is None:
            return st.dici("Policy non disponibile: " + ("modulo astra_policy assente" if astra_policy is None
                                                         else "controllore non avviato"))
        if a == "verifica":
            st.policy.verifica = bool(msg.get("on"))
            return
        if a == "esci":
            return st.policy.esci()
        if st.proprietario is not writer:
            return st.dici("Comando alla policy rifiutato: solo dalla GUI che ha armato")
        if a == "avvia":
            st.policy.avvia_da_gui(msg)
        elif a == "auto":                       # 6 dic sera: prova automatica col robot tenuto a mano
            st.policy.avvia_auto()
        elif a == "sequenza":                   # 6 dic sera: sequenze a terra a tempo (fermo / muovi)
            st.policy.avvia_sequenza(str(msg.get("nome", "")))
        elif a == "mimic":                      # 7 dic: SuperMimic a terra dalla nostra posa in piedi (fermo / clip)
            st.policy.avvia_mimic(str(msg.get("nome", "")))
        elif a == "pace":                       # 8 Dec: PACE identification session (robot strapped on a box)
            sub = str(msg.get("passo", ""))
            if sub == "avvia":
                st.policy.avvia_pace(dry=bool(msg.get("dry")))
            elif sub == "pronto":
                st.policy.pace_pronto()
            elif sub == "salta":
                st.policy.pace_salta()
        elif a == "alfa":
            st.policy.alfa(msg.get("valore"))
        elif a == "comando":
            st.policy.imposta_comando(msg)
        else:
            st.dici(f"Policy: azione sconosciuta '{a}'")

    async def gestisci(self, reader, writer):
        indirizzo = writer.get_extra_info("peername")
        print(f"GUI collegata: {indirizzo}", flush=True)
        self.client.add(writer)
        try:
            while True:
                riga = await reader.readline()
                if not riga:
                    break
                try:
                    msg = json.loads(riga)
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    t_cmd = time.monotonic()
                    self.esegui(msg, writer)
                    lento = time.monotonic() - t_cmd
                    if lento > BLOCCO_AVVISO_S:      # un comando che ferma il ciclo: da correggere subito
                        self.stato.dici(f"ATTENZIONE: il comando '{msg.get('cmd')}' ha fermato il ciclo per "
                                        f"{lento * 1000:.0f} ms (i moteus vanno in timeout a 100 ms)", "blocco")
        except (ConnectionError, OSError):
            pass
        finally:
            self.client.discard(writer)
            if self.stato.proprietario is writer:
                self.stato.accuccia("la GUI si e' scollegata")
                self.stato.proprietario = None
            writer.close()
            print(f"GUI scollegata: {indirizzo}", flush=True)

    async def invia(self):
        while True:
            if (self.client and self.stato.in_frenata()                # 1 dic: niente stato durante la frenata
                    and time.monotonic() - getattr(self, "t_invio", 0.0) < INVIO_FRENATA_MAX_S):
                await asyncio.sleep(PERIODO_INVIO_S)
                continue
            if (self.client and BB_CSV[0]                               # 2 dic: ne' mentre la black box prepara
                    and time.monotonic() - getattr(self, "t_invio", 0.0) < INVIO_BB_MAX_S):   # i dati
                await asyncio.sleep(0.02)
                continue
            if self.client:
                self.t_invio = time.monotonic()
                t_cmd = time.monotonic()
                riga = (json.dumps(self.stato.snapshot()) + "\n").encode()
                lento = time.monotonic() - t_cmd
                if lento > BLOCCO_STATO_S and time.monotonic() - getattr(self, "t_avviso_stato", 0) > 30:
                    self.t_avviso_stato = time.monotonic()
                    self.stato.dici(f"ATTENZIONE: preparare lo stato per la GUI ha fermato il ciclo per "
                                    f"{lento * 1000:.0f} ms", "blocco")
                for w in list(self.client):
                    try:
                        w.write(riga)
                        await asyncio.wait_for(w.drain(), 0.5)
                    except Exception:
                        self.client.discard(w)
                        w.close()
            await asyncio.sleep(PERIODO_INVIO_S)


async def spegni_pi(stato):
    """Spegne il Raspberry Pi dalla GUI. Solo in sola lettura (motori fermi)."""
    if stato.fase != LETTURA:
        return stato.dici("Spegnimento rifiutato: prima DISARM")
    stato.dici("Spegnimento del Pi tra pochi secondi")
    stato.bb.chiudi()                                   # salva la registrazione in corso, se c'e'
    for _ in range(50):                                 # aspetta che la black box sia scritta (max 5 s)
        if stato.bb.q.empty():
            break
        await asyncio.sleep(0.1)
    await asyncio.sleep(1.0)
    if stato.simulato:
        print("(simulato) qui il Pi si spegnerebbe", flush=True)
        return
    os.system("systemctl poweroff")


async def loop_controllo(sorgente, stato):
    t_prec = None
    while True:
        t0 = time.monotonic()
        periodo = None if t_prec is None else t0 - t_prec
        t_prec = t0
        if periodo is not None:
            stato.periodi.append(periodo)
        imu = None
        try:
            # tetto anche qui (oltre a quello sul CAN): il ciclo non deve mai restare appeso
            letture, imu = await asyncio.wait_for(sorgente.ciclo(stato.comandi()), CICLO_TETTO_S)
        except Exception as e:
            # Un ciclo senza risposte: lo si conta e lo si scrive nella black box (i primi 5,
            # poi uno ogni 100), cosi' la causa si vede anche senza il journal del Pi.
            stato.errori_ciclo += 1
            n = stato.errori_ciclo
            if n <= 5 or n % 100 == 0:
                testo = f"Errore nel ciclo n. {n}: {type(e).__name__}: {e}"
                print(testo, flush=True)
                stato.bb.evento(_t(time.time()), _t(stato.ora_mac()), "errore_ciclo", testo[:300])
            letture = {}
        durata = time.monotonic() - t0
        stato.t_ciclo = time.monotonic()
        fermo_prima = (periodo or 0.0) - PERIODO_LOOP_S     # tempo perso tra la fine del giro prima e questo
        if (durata > DIAG_SOGLIA_S or fermo_prima > DIAG_SOGLIA_S) and stato.t_ciclo - DIAG.t_report > 1.0:
            # giro lento o ciclo fermo tra due giri: chi l'ha bloccato? (solo misura: black box e journal)
            DIAG.t_report = stato.t_ciclo
            da = t0 - periodo if fermo_prima > DIAG_SOGLIA_S else t0
            testo = (f"Giro lento: durata {durata * 1000:.0f} ms, intervallo dal giro prima "
                     f"{(periodo or 0) * 1000:.0f} ms. " + DIAG.rapporto(da, stato.t_ciclo, sorgente))
            print(testo, flush=True)
            stato.bb.evento(_t(time.time()), _t(stato.ora_mac()), "diagnosi_blocco", testo[:1000])
        if durata > STALLO_S or (periodo or 0) > STALLO_S:
            stato.t_stallo = stato.t_ciclo
        tg = getattr(sorgente, "tempi", None) or {}               # 2 dic: quando sono state prese le letture
        stato.t_can = (tg.get("giro_can_inizio"), tg.get("giro_can_fine"))
        stato.registra(letture, durata, imu)
        stato.sorveglia()
        stato.registra_bb(durata, periodo)
        # 6 dic sera: da armato niente raccolte automatiche (alle 19:36 una raccolta "gen0" ha fermato il processo
        # 106 ms durante la policy: moteus in timeout). Si riaccendono, con una pulizia completa, in sola lettura.
        if stato.fase != LETTURA and gc.isenabled():
            gc.disable()
            stato.bb.evento(_t(time.time()), _t(stato.ora_mac()), "pulizia_memoria",
                            "da armato: raccolte automatiche della memoria spente")
        elif stato.fase == LETTURA and not gc.isenabled():
            gc.enable()
            stato.t_gc = 0.0                    # pulizia completa al prossimo controllo qui sotto
        if stato.fase == LETTURA and stato.t_ciclo - stato.t_gc > GC_PULIZIA_S:
            # pulizia completa della memoria solo a motori non comandati (sola lettura)
            stato.t_gc = time.monotonic()
            gc.collect()
            pausa = time.monotonic() - stato.t_gc
            if pausa > 0.02:
                stato.bb.evento(_t(time.time()), _t(stato.ora_mac()), "pulizia_memoria",
                                f"pulizia della memoria in sola lettura: {pausa * 1000:.0f} ms")
            t_prec = None                       # la pausa voluta non conta come ciclo fermo

        # 25 nov: config di prova. Si scrive solo in sola lettura; usata da armato -> torna da sola come sempre.
        if stato.fase != LETTURA and (stato.conf_prova or stato.dinamica):
            stato.conf_usata = True
        if stato.trotto_attesa:
            stato.trotto_attesa_pronto()
        if stato.corri_tieni_t is not None:
            stato.corri_controlla()
        if stato.fase == LETTURA and stato.conf_usata and not stato.conf_coda:
            stato.conf_usata = False
            stato.conf_ripristina("tornato in sola lettura")
        if stato.fase == LETTURA and stato.conf_rileggi and not stato.conf_coda:
            tornati = [m for m in stato.conf_rileggi if not stato.e_muto(m) and stato.muto.get(m, 0) == 0]
            for m in tornati:                   # tornato dopo essere sparito: si riscrive quello che il Pi crede
                stato.conf_rileggi.discard(m)
                v_ = dict(stato.conf_voluta(m))
                v_.update({n: x for n, x in (stato.conf_prova.get(m) or {}).items() if n in CONF_PROVA_NOMI})
                stato.conf_coda += [(m, n, x) for n, x in v_.items()]
            if tornati:
                stato.conf_esito = "riscrivo la config sui moteus tornati: " + ", ".join(map(str, sorted(tornati)))
        if stato.fase == LETTURA and stato.conf_coda:
            # un moteus per giro (qualche decina di ms): il ciclo non resta fermo abbastanza da sembrare bloccato
            mid0 = stato.conf_coda[0][0]
            voci = [v for v in stato.conf_coda if v[0] == mid0]
            if stato.e_muto(mid0):
                # 27 nov: moteus che non risponde (es. scollegato): prima si aspettavano 4 s a vuoto con il ciclo
                # fermo (GUI ferma). Ora si salta e si riscrive quando torna (conf_rileggi: ARM bloccato fino ad allora)
                stato.conf_rileggi.add(mid0)
            else:
                esito = await sorgente.conf_set(voci)
                stato.conf_parziale.update(esito)
            stato.conf_coda = [v for v in stato.conf_coda if v[0] != mid0]
            if not stato.conf_coda:
                esito, stato.conf_parziale = stato.conf_parziale, {}
                stato.conf_fatto(esito)
            t_prec = None                       # la pausa voluta non conta come ciclo fermo
        sorgente.imu_hz = IMU_HZ_VELOCE if (stato.dinamica or stato.caduta or stato.policy_attiva()) else IMU_HZ

        # Se all'avvio la configurazione non si e' letta (es. moteus accesi dopo), riprova.
        if (stato.fase == LETTURA and stato.config_da_rileggere()
                and time.monotonic() - stato.t_config > RILEGGI_CONFIG_S):
            # 27 nov: si rilegge solo chi non era riuscito E ora risponde. Prima si rileggevano tutti e 12 ogni 10 s,
            # con 4 s di attesa a vuoto per ogni moteus scollegato: ciclo fermo e GUI che sembrava perdere il Pi.
            falliti = [m for m, ds in stato.cfg_diff.items() if any("lettura non riuscita" in d for d in ds)]
            vivi = [m for m in falliti if not stato.e_muto(m)]
            if vivi:
                cfg_, diff_ = await sorgente.leggi_config(vivi)
                stato.cfg.update(cfg_)
                stato.cfg_diff.update(diff_)
                t_prec = None                   # la pausa voluta non conta come ciclo fermo
            stato.t_config = time.monotonic()

        resto = PERIODO_LOOP_S - (time.monotonic() - t0)
        await asyncio.sleep(max(0.0, resto))


async def main():
    # Il ciclo di controllo e i thread (black box, rete) si contendono il GIL di Python:
    # cambi piu' frequenti = meno attesa per il ciclo quando la black box scrive su disco.
    sys.setswitchinterval(0.0005)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="dati simulati, senza robot")
    args = ap.parse_args()

    t_prep = time.monotonic()
    prepara_calcoli()
    print(f"Calcoli preparati in {time.monotonic() - t_prep:.1f} s (show: {len(PRONTO['show_tab'])} pose"
          + (", NON valido: " + PRONTO["show_motivo"] if PRONTO["show_motivo"] else "") + ")", flush=True)
    sorgente = MoteusSim() if args.sim else Moteus()
    print("Lettura della configurazione dei 12 moteus...", flush=True)
    cfg, diff = await sorgente.leggi_config()
    for m in IDS:
        print(f"  {m}: " + ("ok" if not diff[m] else "DIVERSO -> " + "; ".join(diff[m])))

    stato = Stato(cfg, diff, args.sim)
    try:                                          # 27 nov: ultima calibrazione accettata (per l'app del telefono)
        with open(CAL_FILE) as f:
            stato.carica_calibrazione(dict(json.load(f), _dal_pi=True))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    server = Server(stato, sorgente)
    avvia_server_file()
    srv = await asyncio.start_server(server.gestisci, "0.0.0.0", PORTA)
    print(f"Server in ascolto sulla porta {PORTA} (file black box sulla {PORTA_FILE}, in {BB_DIR}). "
          "Avviato in sola lettura.", flush=True)
    # Garbage collector (19 novembre: una raccolta di generazione 1 ha fermato il processo 83 ms, oltre i
    # 100 ms i moteus vanno in timeout). Gli oggetti creati all'avvio vengono congelati (le raccolte non li
    # ripassano piu'), le raccolte automatiche grandi (generazioni 1 e 2) sono spente: restano solo quelle
    # piccole della generazione 0. La pulizia completa si fa solo in sola lettura (loop_controllo).
    gc.collect()
    gc.freeze()
    gc.set_threshold(700, 10 ** 9, 10 ** 9)
    async with srv:
        await asyncio.gather(loop_controllo(sorgente, stato), server.invia(), DIAG.ritardo_asyncio())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nServer fermato.")
