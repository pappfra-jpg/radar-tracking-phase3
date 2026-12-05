"""
FASE 1 - Kalman 1D su un CSV registrato (un solo bersaglio).

La classe Kalman1D e' scritta per essere riusata IDENTICA nella fase 2
(tempo reale dalla seriale) e nella fase 3 (ESP32): lavora un frame alla
volta con predict(dt) + update(z).

Richiede: numpy, matplotlib
"""

import csv
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# PARAMETRI
# ---------------------------------------------------------------------------
CSV_FILE = "radar_20261018_151829.csv"   # <-- il tuo file

# Rumore di misura del sensore (deviazione standard, in metri).
# Si misura UNA volta con il bersaglio FERMO: e' la std dei dati di quel file
# (nel tuo file fermo: circa 1.5 cm). NON ricalcolarlo su un file in movimento.
MEAS_STD = 0.015

# Quanto puo' "sorprenderci" il bersaglio (accelerazione tipica, m/s^2).
# Basso = traccia liscia ma in ritardo nei cambi di moto; alto = segue meglio
# ma filtra meno il rumore. E' LA manopola da regolare.
SIGMA_A = 0.5

# Scarta le misure oltre N sigma dalla predizione (falsi allarmi, altri oggetti)
GATE_SIGMA = 5.0

# Se per questo numero di frame CONSECUTIVI il gate scarta tutte le misure, la
# traccia si considera persa e il filtro riparte dall'ultima misura.
# (senza questo, un cambio di moto brusco con SIGMA_A basso blocca il filtro per sempre)
MAX_GATED_RUN = 15

# Metti True se il file e' di un bersaglio FERMO: stampa anche rumore prima/dopo
FILE_FERMO = False


# ---------------------------------------------------------------------------
# IL FILTRO (riusabile cosi' com'e' nelle fasi successive)
# ---------------------------------------------------------------------------
class Kalman1D:
    """Stato x = [range, velocita']. Si usa un frame alla volta."""

    def __init__(self, z0, meas_std, sigma_a):
        self.R = meas_std ** 2                  # varianza del rumore di misura
        self.sigma_a = sigma_a
        self.x = np.array([z0, 0.0])            # parto dalla prima misura, v=0
        self.P = np.diag([self.R, 1.0])         # poca fiducia sulla velocita' iniziale
        self.H = np.array([[1.0, 0.0]])         # misuriamo solo il range

    def predict(self, dt):
        """Proietta lo stato in avanti di dt secondi (si fa SEMPRE, ogni frame)."""
        F = np.array([[1.0, dt],
                      [0.0, 1.0]])
        Q = self.sigma_a ** 2 * np.array([[dt**4 / 4, dt**3 / 2],
                                          [dt**3 / 2, dt**2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation(self, z):
        """Scarto tra misura e predizione (y) e la sua incertezza (S)."""
        y = z - (self.H @ self.x)[0]
        S = (self.H @ self.P @ self.H.T)[0, 0] + self.R
        return y, S

    def update(self, z):
        """Corregge lo stato con la misura (si fa solo se c'e' una detection)."""
        y, S = self.innovation(z)
        K = (self.P @ self.H.T)[:, 0] / S       # guadagno di Kalman
        self.x = self.x + K * y
        self.P = (np.eye(2) - np.outer(K, self.H[0])) @ self.P


# ---------------------------------------------------------------------------
# LETTURA CSV: ogni frame ha 0, 1 o piu' detection
# ---------------------------------------------------------------------------
def load_frames(path):
    dets = defaultdict(list)     # frame -> lista di distanze
    times = {}                   # frame -> t_s (prima riga del frame)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            k = int(row["frame"])
            times.setdefault(k, float(row["t_s"]))
            if row["distance_m"] != "":
                dets[k].append(float(row["distance_m"]))
    return sorted(times), times, dets


# ---------------------------------------------------------------------------
# ESECUZIONE DEL FILTRO SU TUTTI I FRAME
# ---------------------------------------------------------------------------
def run_filter(frames, times, dets, meas_std, sigma_a, gate_sigma, max_gated_run=MAX_GATED_RUN):
    k0, k1 = frames[0], frames[-1]

    # dt nominale = durata totale / numero di intervalli. Conta anche i frame
    # senza detection, e non si lascia ingannare dai gruppi di righe lette
    # tutte insieme dal buffer seriale (il jitter).
    dt = (times[k1] - times[k0]) / (k1 - k0)

    n = len(frames)
    t = np.full(n, np.nan)       # tempo ricostruito = indice frame * dt
    z = np.full(n, np.nan)       # misura scelta (se c'e')
    rng = np.full(n, np.nan)     # range stimato
    vel = np.full(n, np.nan)     # velocita' stimata
    y = np.full(n, np.nan)       # innovazione (per TUTTE le misure considerate)
    s = np.full(n, np.nan)       # sigma dell'innovazione
    used = np.zeros(n, dtype=bool)   # True se la misura e' passata dal gate
    gated = 0
    missed = 0
    reinit = 0
    gated_run = 0

    kf = None
    for i, k in enumerate(frames):
        t[i] = (k - k0) * dt
        zs = dets.get(k, [])

        if kf is None:                       # aspetto la prima detection
            if zs:
                kf = Kalman1D(zs[0], meas_std, sigma_a)
                z[i] = zs[0]
                rng[i], vel[i] = kf.x
            continue

        kf.predict(dt)                       # sempre

        if zs:
            # con piu' detection nello stesso frame prendo la piu' vicina alla predizione
            zi = min(zs, key=lambda d: abs(d - kf.x[0]))
            z[i] = zi
            yi, Si = kf.innovation(zi)
            y[i], s[i] = yi, np.sqrt(Si)
            if abs(yi) <= gate_sigma * np.sqrt(Si):
                kf.update(zi)
                used[i] = True
                gated_run = 0
            else:
                gated += 1                   # misura rifiutata dal gate
                gated_run += 1
                if gated_run >= max_gated_run:   # traccia persa: riparto da qui
                    kf = Kalman1D(zi, meas_std, sigma_a)
                    reinit += 1
                    gated_run = 0
        else:
            missed += 1                      # nessuna detection: solo predict

        rng[i], vel[i] = kf.x

    return dict(dt=dt, t=t, z=z, rng=rng, vel=vel, y=y, s=s, used=used,
                gated=gated, missed=missed, reinit=reinit)


# ---------------------------------------------------------------------------
# REPORT E GRAFICO
# ---------------------------------------------------------------------------
def report(res, fermo):
    considered = ~np.isnan(res["y"])           # misure arrivate al filtro (accettate o scartate)
    inside = np.mean(np.abs(res["y"][considered]) <= 2 * res["s"][considered]) * 100
    n_meas = considered.sum()
    print(f"frame: {len(res['t'])}   dt: {res['dt']*1000:.2f} ms ({1/res['dt']:.0f} Hz)")
    print(f"frame senza detection (solo predict): {res['missed']}")
    print(f"misure scartate dal gate: {res['gated']} su {n_meas} ({res['gated']/n_meas*100:.1f}%)")
    print(f"traccia persa e reinizializzata: {res['reinit']} volte")
    print(f"innovazioni dentro +-2 sigma: {inside:.1f}%  (ideale: circa 95%)")
    if res["reinit"] > 0 or res["gated"] / n_meas > 0.05:
        print("ATTENZIONE: il filtro perde il bersaglio. SIGMA_A probabilmente troppo basso.")
    if fermo:
        sk = 100
        zz = res["z"][sk:]
        zz = zz[~np.isnan(zz)]
        print(f"\nstd raw      : {zz.std()*100:.2f} cm")
        print(f"std filtrato : {np.nanstd(res['rng'][sk:])*100:.2f} cm")
        print(f"velocita' stimata: std {np.nanstd(res['vel'][sk:])*100:.2f} cm/s (vera: 0)")


def plot(res):
    fig, (a1, a2, a3) = plt.subplots(3, 1, sharex=True, figsize=(10, 8))

    a1.plot(res["t"], res["z"], ".", markersize=2, color="tab:orange", label="detection")
    a1.plot(res["t"], res["rng"], "-", color="tab:blue", linewidth=1.5, label="Kalman")
    a1.set_ylabel("Range (m)")
    a1.legend()
    a1.grid(alpha=0.3)

    a2.plot(res["t"], res["vel"] * 100, color="tab:green")
    a2.axhline(0, color="gray", linestyle="--")
    a2.set_ylabel("Velocita' stimata (cm/s)")
    a2.grid(alpha=0.3)

    cons = ~np.isnan(res["y"])
    good = cons & res["used"]
    bad = cons & ~res["used"]
    a3.plot(res["t"][good], res["y"][good] * 100, ".", markersize=2, color="tab:purple",
            label="innovazione (accettata)")
    a3.plot(res["t"][bad], res["y"][bad] * 100, "x", markersize=4, color="red",
            label="scartata dal gate")
    a3.fill_between(res["t"][cons], -2 * res["s"][cons] * 100, 2 * res["s"][cons] * 100,
                    color="gray", alpha=0.25, label="+-2 sigma attesi")
    a3.set_ylabel("Innovazione (cm)")
    a3.set_xlabel("Tempo (s)")
    a3.legend()
    a3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("kalman_result.png", dpi=130)
    plt.show()


def main():
    frames, times, dets = load_frames(CSV_FILE)
    res = run_filter(frames, times, dets, MEAS_STD, SIGMA_A, GATE_SIGMA)
    report(res, FILE_FERMO)
    plot(res)


if __name__ == "__main__":
    main()
