"""
FASE 2 - Kalman 1D in tempo reale sulle detection del radar via seriale (con timestamp ESP32).
"""

import queue
import re
import threading
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from kalman_phase1 import Kalman1D

# ---------------------------------------------------------------------------
# PARAMETRI
# ---------------------------------------------------------------------------
USE_SIMULATOR = False
PORT = "COM6"
BAUDRATE = 115200

DT_NOMINAL = 0.02134         # s, solo per dimensionare i buffer del grafico
MEAS_STD = 0.015
SIGMA_A = 2.0
GATE_SIGMA = 5.0
MAX_GATED_RUN = 15
MAX_COAST_S = 0.5
WINDOW_S = 10.0

# ---------------------------------------------------------------------------
# PARSING DELLE RIGHE (estrae sia le distanze sia il timestamp t= in us)
# ---------------------------------------------------------------------------
FRAME_RE = re.compile(r"^(\d+)\s+detected distances:?(.*)")
DIST_RE = re.compile(r"(\d+(?:\.\d+)?)\s*m")
TIME_RE = re.compile(r"\bt=(\d+)")


def parse_line(line):
    """Ritorna (t_s, distances) oppure None se la riga e' troncata/non valida."""
    m = FRAME_RE.match(line.strip())
    if not m:
        return None
    count = int(m.group(1))
    rest = m.group(2)
    distances = [float(x) for x in DIST_RE.findall(rest)]
    if len(distances) != count:
        return None
    tm = TIME_RE.search(rest)
    t_s = (int(tm.group(1)) / 1e6) if tm else time.perf_counter()
    return t_s, distances


# ---------------------------------------------------------------------------
# FINTO RADAR
# ---------------------------------------------------------------------------
class FakeSerial:
    def __init__(self, dt=0.02134, silent=False, hide=None):
        self.dt = dt
        self.silent = silent
        self.hide = hide
        self.k = 0
        self.t_next = time.perf_counter()
        self.rng = np.random.default_rng()

    def reset_input_buffer(self):
        pass

    def close(self):
        pass

    def readline(self):
        self.t_next += self.dt
        wait = self.t_next - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        t = self.k * self.dt
        t_us = int(t * 1e6)
        self.k += 1
        phase = (t % 8.0) / 8.0
        truth = 0.5 + 1.5 * (1 - abs(2 * phase - 1))
        r = self.rng.random()
        absent = self.hide is not None and self.hide[0] <= t < self.hide[1]
        if absent or r < 0.04:
            return b"" if self.silent else f"0 detected distances t={t_us}\n".encode()
        d = truth + self.rng.normal(0, 0.015)
        if r > 0.98:
            return f"2 detected distances: {d:.6f} m {self.rng.uniform(0.3, 2.5):.6f} m t={t_us}\n".encode()
        return f"1 detected distances: {d:.6f} m t={t_us}\n".encode()


# ---------------------------------------------------------------------------
# THREAD LETTORE
# ---------------------------------------------------------------------------
def reader_thread(ser, q, stop, stats=None):
    first = True
    while not stop.is_set():
        line = ser.readline().decode("ascii", errors="ignore")
        parsed = parse_line(line)
        if parsed is not None:
            q.put(parsed)
        elif stats is not None and line.strip() and not first:
            stats["rejected"] = stats.get("rejected", 0) + 1
            stats["last_bad"] = line.strip()[:60]
        first = False


# ---------------------------------------------------------------------------
# TRACKER A BERSAGLIO SINGOLO
# ---------------------------------------------------------------------------
class SingleTargetTracker:
    def __init__(self):
        self.kf = None
        self.gated_run = 0
        self.missed_s = 0.0
        self.gated = 0
        self.reinit = 0
        self.dropped = 0

    def step(self, zs, dt):
        nan = float("nan")
        if self.kf is None:
            if zs:
                self.kf = Kalman1D(zs[0], MEAS_STD, SIGMA_A)
                self.missed_s = 0.0
                return zs[0], zs[0], 0.0, nan, nan, False
            return nan, nan, nan, nan, nan, False

        self.kf.predict(dt)

        z = nan
        y_out = s_out = nan
        used = False
        if zs:
            self.missed_s = 0.0
            z = min(zs, key=lambda d: abs(d - self.kf.x[0]))
            y, S = self.kf.innovation(z)
            y_out, s_out = y, float(np.sqrt(S))
            if abs(y) <= GATE_SIGMA * np.sqrt(S):
                self.kf.update(z)
                used = True
                self.gated_run = 0
            else:
                self.gated += 1
                self.gated_run += 1
                if self.gated_run >= MAX_GATED_RUN:
                    self.kf = Kalman1D(z, MEAS_STD, SIGMA_A)
                    self.reinit += 1
                    self.gated_run = 0
        else:
            self.missed_s += dt
            if self.missed_s > MAX_COAST_S:
                self.kf = None
                self.dropped += 1
                return nan, nan, nan, nan, nan, False

        return z, self.kf.x[0], self.kf.x[1], y_out, s_out, used


def make_app(ser):
    q = queue.Queue()
    stop = threading.Event()
    stats = {"rejected": 0, "last_bad": ""}
    threading.Thread(target=reader_thread, args=(ser, q, stop, stats), daemon=True).start()

    tracker = SingleTargetTracker()
    n_keep = int(WINDOW_S / DT_NOMINAL) + 100
    T = deque(maxlen=n_keep)
    Z = deque(maxlen=n_keep)
    R = deque(maxlen=n_keep)
    V = deque(maxlen=n_keep)
    Y = deque(maxlen=n_keep)
    SG = deque(maxlen=n_keep)
    U = deque(maxlen=n_keep)
    hist = deque()
    lines_total = [0]
    time_ref = {"t0": None, "prev_t": None}
    reported = [0]

    fig, (a1, a2, a3) = plt.subplots(3, 1, sharex=True, figsize=(10, 9))
    (l_z,) = a1.plot([], [], ".", markersize=3, color="tab:orange", label="detection")
    (l_r,) = a1.plot([], [], "-", linewidth=1.8, color="tab:blue", label="Kalman")
    a1.set_ylabel("Range (m)")
    a1.legend(loc="upper right")
    a1.grid(alpha=0.3)

    (l_v,) = a2.plot([], [], color="tab:green")
    a2.axhline(0, color="gray", linestyle="--")
    a2.set_ylabel("Velocita' stimata (m/s)")
    a2.grid(alpha=0.3)

    (l_ok,) = a3.plot([], [], ".", markersize=3, color="tab:purple", label="innovazione (accettata)")
    (l_bad,) = a3.plot([], [], "x", markersize=5, color="red", label="scartata dal gate")
    (l_hi,) = a3.plot([], [], "--", color="gray", linewidth=1, label="+-2 sigma attesi")
    (l_lo,) = a3.plot([], [], "--", color="gray", linewidth=1)
    a3.axhline(0, color="gray", linewidth=0.5)
    a3.set_ylabel("Innovazione (cm)")
    a3.set_xlabel("Tempo ESP32 (s)")
    a3.legend(loc="upper right", fontsize=8, ncol=3)
    a3.grid(alpha=0.3)

    a1.set_title("titolo")
    a3.set_title("titolo", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.97))

    def push(t_s, zs):
        if time_ref["t0"] is None:
            time_ref["t0"] = t_s
            time_ref["prev_t"] = t_s
            dt = DT_NOMINAL
        else:
            dt = t_s - time_ref["prev_t"]
            if dt <= 0 or dt > 1.0:
                dt = DT_NOMINAL
            time_ref["prev_t"] = t_s

        t_rel = t_s - time_ref["t0"]
        z, r, v, y, sg, used = tracker.step(zs, dt)
        T.append(t_rel); Z.append(z); R.append(r); V.append(v)
        Y.append(y); SG.append(sg); U.append(used)

    def update(_frame):
        while True:
            try:
                t_s, zs = q.get_nowait()
            except queue.Empty:
                break
            lines_total[0] += 1
            push(t_s, zs)

        if not T:
            return []

        now = time.perf_counter()
        hist.append((now, lines_total[0]))
        while len(hist) > 1 and now - hist[1][0] >= 1.0:
            hist.popleft()
        t_old, n_old = hist[0]
        rate = (lines_total[0] - n_old) / (now - t_old) if now > t_old else 0.0

        t_arr = np.array(T)
        z_arr, r_arr, v_arr = np.array(Z), np.array(R), np.array(V)
        l_z.set_data(t_arr, z_arr)
        l_r.set_data(t_arr, r_arr)
        l_v.set_data(t_arr, v_arr)

        a1.set_xlim(max(0, t_arr[-1] - WINDOW_S), max(WINDOW_S, t_arr[-1]))
        vals = z_arr[np.isfinite(z_arr)]
        if vals.size:
            lo, hi = vals.min(), vals.max()
            pad = max(0.15, (hi - lo) * 0.1)
            a1.set_ylim(lo - pad, hi + pad)
        vmax = np.nanmax(np.abs(v_arr)) if np.isfinite(v_arr).any() else 0.5
        a2.set_ylim(-max(0.5, vmax * 1.2), max(0.5, vmax * 1.2))

        y_arr = np.array(Y) * 100
        band = 2 * np.array(SG) * 100
        u_arr = np.array(U, dtype=bool)
        cons = np.isfinite(y_arr)
        good = cons & u_arr
        bad = cons & ~u_arr
        lim = 6.0
        if good.any():
            lim = max(lim, 1.3 * np.abs(y_arr[good]).max())
        if np.isfinite(band).any():
            lim = max(lim, 1.3 * np.nanmax(band))
        l_ok.set_data(t_arr[good], y_arr[good])
        l_bad.set_data(t_arr[bad], np.clip(y_arr[bad], -lim, lim))
        l_hi.set_data(t_arr, band)
        l_lo.set_data(t_arr, -band)
        a3.set_ylim(-lim, lim)
        if cons.sum() >= 30:
            inside = np.mean(np.abs(y_arr[cons]) <= band[cons]) * 100
            a3.set_title(f"Innovazione: dentro +-2 sigma {inside:.0f}%  (ideale ~95%)", fontsize=10)

        stato = "TRACCIA ATTIVA" if tracker.kf is not None else "nessuna traccia"
        if stats["rejected"] > reported[0] and reported[0] < 5:
            reported[0] = stats["rejected"]
            print(f"[parser] riga non riconosciuta (n.{stats['rejected']}): {stats['last_bad']!r}")
        a1.set_title(f"righe/s: {rate:.1f}  non lette: {stats['rejected']}  |  {stato}  |  "
                     f"scartate: {tracker.gated}  reinit: {tracker.reinit}  eliminate: {tracker.dropped}",
                     fontsize=10)
        return [l_z, l_r, l_v, l_ok, l_bad]

    return fig, update, stop


def main():
    if USE_SIMULATOR:
        ser = FakeSerial(DT_NOMINAL)
    else:
        import serial
        ser = serial.Serial(PORT, BAUDRATE, timeout=1)
        time.sleep(1.2)
        ser.reset_input_buffer()

    fig, update, stop = make_app(ser)
    fig.canvas.mpl_connect("close_event", lambda _e: stop.set())

    ani = animation.FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    plt.show()
    stop.set()
    ser.close()
    return ani


if __name__ == "__main__":
    main()
