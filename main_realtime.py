"""
main_realtime.py  -  il MAIN: usa i timestamp reali t= inviati dall'ESP32.
"""

import queue
import threading
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from kalman_realtime import parse_line, reader_thread
from multitarget import MultiTargetTracker, simulate_scene

# ---------------------------------------------------------------------------
# CONFIGURAZIONE
# ---------------------------------------------------------------------------
USE_SIMULATOR = False
PORT = "COM3"                # <-- Verifica la porta COM del tuo ESP32
BAUDRATE = 115200            # <-- Allineato al main.cpp dell'ESP32

DT_FALLBACK = 0.02134        # s, usato solo sul primissimo frame prima di avere due t=
MEAS_STD = 0.015             # m, rumore del sensore
SIGMA_A = 2.0                # m/s^2
GATE_SIGMA = 5.0
CONFIRM_M, CONFIRM_N = 3, 5
MAX_COAST_S = 0.5
MIN_SEPARATION = 0.08

MAX_LOST_S = 5.0
REACQ_SPEED = 1.0
REACQ_BASE = 0.08

WINDOW_S = 10.0


# ---------------------------------------------------------------------------
# FINTO RADAR MULTI-BERSAGLIO (emette t= in microsecondi come l'ESP32)
# ---------------------------------------------------------------------------
class ReplaySerial:
    def __init__(self, dt=0.02134, silent=False, hide=None):
        _, _, self.frames = simulate_scene(dt, duration=10.0, seed=int(time.time()) % 1000)
        self.silent = silent
        self.hide = hide
        self.dt = dt
        self.k = 0
        self.t_next = time.perf_counter()

    def reset_input_buffer(self):
        pass

    def close(self):
        pass

    def readline(self):
        self.t_next += self.dt
        wait = self.t_next - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        zs = self.frames[self.k % len(self.frames)]
        t = self.k * self.dt
        t_us = int(t * 1e6)
        self.k += 1
        if self.hide is not None and self.hide[0] <= t < self.hide[1]:
            zs = []
        if not zs and self.silent:
            return b""
        text = (f"{len(zs)} detected distances:" + "".join(f" {z:.6f} m" for z in zs) + f" t={t_us}\n") if zs \
            else f"0 detected distances t={t_us}\n"
        return text.encode()


# ---------------------------------------------------------------------------
# COLLEGAMENTO + GRAFICO
# ---------------------------------------------------------------------------
def make_app(ser):
    q = queue.Queue()
    stop = threading.Event()
    stats = {"rejected": 0, "last_bad": ""}
    threading.Thread(target=reader_thread, args=(ser, q, stop, stats), daemon=True).start()

    tracker = MultiTargetTracker(
        dt=DT_FALLBACK, meas_std=MEAS_STD, sigma_a=SIGMA_A, gate_sigma=GATE_SIGMA,
        confirm_m=CONFIRM_M, confirm_n=CONFIRM_N, max_coast_s=MAX_COAST_S,
        min_separation=MIN_SEPARATION,
        max_lost_s=MAX_LOST_S, reacq_speed=REACQ_SPEED, reacq_base=REACQ_BASE,
    )

    n_keep = int(WINDOW_S / DT_FALLBACK) + 100
    dets = deque(maxlen=n_keep * 3)
    hist = {}
    lines = {}
    hist_lost = {}
    lines_lost = {}
    rate_hist = deque()
    state = {"frame": 0, "t": 0.0, "n_active": 0, "last_dt": DT_FALLBACK}
    time_ref = {"t0": None, "prev_t": None}
    lines_total = [0]
    reported = [0]
    cmap = plt.get_cmap("tab10")

    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    (l_det,) = a1.plot([], [], ".", markersize=3, color="lightgray", label="detection")
    a1.set_ylabel("Range (m)")
    a1.grid(alpha=0.3)
    a2.axhline(0, color="gray", linestyle="--")
    a2.set_ylabel("Velocita' stimata (m/s)")
    a2.set_xlabel("Tempo ESP32 (s)")
    a2.grid(alpha=0.3)
    plt.tight_layout(rect=(0, 0, 1, 0.94))

    def push(t_s, zs):
        if time_ref["t0"] is None:
            time_ref["t0"] = t_s
            time_ref["prev_t"] = t_s
            dt = DT_FALLBACK
        else:
            dt = t_s - time_ref["prev_t"]
            if dt <= 0 or dt > 1.0:
                dt = DT_FALLBACK
            time_ref["prev_t"] = t_s

        state["frame"] += 1
        state["last_dt"] = dt
        state["t"] = t = t_s - time_ref["t0"]

        for z in zs:
            dets.append((t, z))
        confirmed = tracker.step(zs, dt=dt)
        state["n_active"] = len(confirmed)
        for l in tracker.lost:
            hist_lost.setdefault(l["id"], deque(maxlen=n_keep)).append((t, l["range"]))
        for trk in confirmed:
            h = hist.setdefault(trk["id"], deque(maxlen=n_keep))
            if h and t - h[-1][0] > 0.15:
                h.append((h[-1][0] + dt, float("nan"), float("nan")))
            h.append((t, trk["range"], trk["vel"]))

    def update(_frame):
        while True:
            try:
                t_s, zs = q.get_nowait()
            except queue.Empty:
                break
            lines_total[0] += 1
            push(t_s, zs)

        if state["frame"] == 0:
            return []
        t_now = state["t"]

        for tid in [i for i, h in hist_lost.items() if h[-1][0] < t_now - WINDOW_S]:
            del hist_lost[tid]
            lines_lost.pop(tid).remove()

        for tid in [i for i, h in hist.items() if h[-1][0] < t_now - WINDOW_S]:
            del hist[tid]
            for ln in lines.pop(tid, ()):
                ln.remove()

        now = time.perf_counter()
        rate_hist.append((now, lines_total[0]))
        while len(rate_hist) > 1 and now - rate_hist[1][0] >= 1.0:
            rate_hist.popleft()
        t_old, n_old = rate_hist[0]
        rate = (lines_total[0] - n_old) / (now - t_old) if now > t_old else 0.0

        d = np.array(dets) if dets else np.empty((0, 2))
        l_det.set_data(d[:, 0], d[:, 1])
        for tid, h in hist_lost.items():
            arr = np.array(h)
            if tid not in lines_lost:
                (ll,) = a1.plot([], [], ":", linewidth=2.5, color=cmap(tid % 10))
                lines_lost[tid] = ll
            lines_lost[tid].set_data(arr[:, 0], arr[:, 1])
        for tid, h in hist.items():
            arr = np.array(h)
            if tid not in lines:
                col = cmap(tid % 10)
                (lr,) = a1.plot([], [], "-", linewidth=1.8, color=col, label=f"traccia #{tid}")
                (lv,) = a2.plot([], [], "-", linewidth=1.5, color=col)
                lines[tid] = (lr, lv)
            lines[tid][0].set_data(arr[:, 0], arr[:, 1])
            lines[tid][1].set_data(arr[:, 0], arr[:, 2])

        a1.set_xlim(max(0, t_now - WINDOW_S), max(WINDOW_S, t_now))
        vis = d[d[:, 0] >= t_now - WINDOW_S, 1]
        if vis.size:
            pad = max(0.15, (vis.max() - vis.min()) * 0.1)
            a1.set_ylim(vis.min() - pad, vis.max() + pad)
        def _vmax(h):
            v = np.abs(np.array(h)[:, 2])
            v = v[np.isfinite(v)]
            return v.max() if v.size else 0.0
        vmax = max([_vmax(h) for h in hist.values()], default=0.5)
        a2.set_ylim(-max(0.5, vmax * 1.2), max(0.5, vmax * 1.2))

        if stats["rejected"] > reported[0] and reported[0] < 5:
            reported[0] = stats["rejected"]
            print(f"[parser] riga non riconosciuta (n.{stats['rejected']}): {stats['last_bad']!r}")
        dt_ms = state["last_dt"] * 1000.0
        a1.set_title(f"righe/s: {rate:.1f}  dt ESP32: {dt_ms:.1f} ms  non lette: {stats['rejected']}  |  "
                     f"attive: {state['n_active']}  perse: {len(tracker.lost)}", fontsize=10)
        a1.legend(loc="upper right", fontsize=8, ncol=2)
        return []

    return fig, update, stop, tracker


def main():
    if USE_SIMULATOR:
        ser = ReplaySerial(DT_FALLBACK)
    else:
        import serial
        ser = serial.Serial(PORT, BAUDRATE, timeout=1)
        time.sleep(1.2)
        ser.reset_input_buffer()

    fig, update, stop, _tracker = make_app(ser)
    fig.canvas.mpl_connect("close_event", lambda _e: stop.set())

    ani = animation.FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    plt.show()
    stop.set()
    ser.close()
    return ani


if __name__ == "__main__":
    main()
