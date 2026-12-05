"""
Tracker MULTI-bersaglio 1D (solo range) costruito sopra Kalman1D.
Supporta dt dinamico passato frame per frame dai timestamp hardware.
"""

from collections import Counter, deque

import numpy as np

from association import associate
from kalman_phase1 import Kalman1D


class Track:
    def __init__(self, z, meas_std, sigma_a, window):
        self.id = None
        self.meas_std, self.sigma_a, self.window = meas_std, sigma_a, window
        self.kf = Kalman1D(z, meas_std, sigma_a)
        self.recent = deque([1], maxlen=window)
        self.missed_run = 0
        self.missed_s = 0.0
        self.state = "provvisoria"
        self.last_x = z
        self.was_lost = False
        self.lost_s = 0.0

    @property
    def confirmed(self):
        return self.state == "confermata"

    def restart(self, z):
        self.kf = Kalman1D(z, self.meas_std, self.sigma_a)
        self.recent = deque([1], maxlen=self.window)
        self.missed_run = 0
        self.missed_s = 0.0
        self.state = "riagganciata"


class MultiTargetTracker:
    def __init__(self, dt=0.02134, meas_std=0.015, sigma_a=2.0, gate_sigma=5.0,
                 confirm_m=3, confirm_n=5, max_coast_s=0.5, min_separation=0.08,
                 max_lost_s=5.0, reacq_speed=1.0, reacq_base=0.08):
        self.dt = dt
        self.meas_std = meas_std
        self.sigma_a = sigma_a
        self.gate_sigma = gate_sigma
        self.confirm_m = confirm_m
        self.confirm_n = confirm_n
        self.max_coast_s = max_coast_s
        self.min_separation = min_separation
        self.max_lost_s = max_lost_s
        self.reacq_speed = reacq_speed
        self.reacq_base = reacq_base
        self.tracks = []
        self._next_id = 1

    @property
    def lost(self):
        return [dict(id=tr.id, range=tr.last_x, lost_s=tr.lost_s)
                for tr in self.tracks if tr.state in ("persa", "riagganciata")]

    @staticmethod
    def _pred_and_S(kf):
        return float((kf.H @ kf.x)[0]), float((kf.H @ kf.P @ kf.H.T)[0, 0] + kf.R)

    def step(self, zs, dt=None):
        """zs = lista delle distanze di questo frame; dt = intervallo reale in secondi."""
        if dt is None or dt <= 0:
            dt = self.dt

        active = [tr for tr in self.tracks if tr.state != "persa"]
        for tr in active:
            tr.kf.predict(dt)
        for tr in self.tracks:
            if tr.was_lost:
                tr.lost_s += dt

        chosen = {}
        if active and zs:
            ps = [self._pred_and_S(tr.kf) for tr in active]
            res = associate([p for p, _ in ps], [S for _, S in ps], zs, gate_d2=self.gate_sigma ** 2)
            chosen = dict(res.matches)

        for i, tr in enumerate(active):
            if i in chosen:
                tr.kf.update(zs[chosen[i]])
                if tr.state != "riagganciata":
                    tr.last_x = float(tr.kf.x[0])
                tr.recent.append(1)
                tr.missed_run = 0
                tr.missed_s = 0.0
            else:
                tr.recent.append(0)
                tr.missed_run += 1
                tr.missed_s += dt
        matched = set(chosen.values())

        lost = [tr for tr in self.tracks if tr.state == "persa"]
        free = [j for j in range(len(zs)) if j not in matched]
        if lost and free:
            radius = [self.reacq_base + self.reacq_speed * tr.lost_s for tr in lost]
            res = associate([tr.last_x for tr in lost], [self.reacq_base ** 2] * len(lost),
                            [zs[j] for j in free],
                            gate_d2=[(r / self.reacq_base) ** 2 for r in radius])
            for i, jj in res.matches:
                lost[i].restart(zs[free[jj]])
                matched.add(free[jj])

        for j, z in enumerate(zs):
            if j in matched:
                continue
            if any(abs(z - tr.kf.x[0]) < self.min_separation for tr in self.tracks if tr.state != "persa"):
                continue
            self.tracks.append(Track(z, self.meas_std, self.sigma_a, self.confirm_n))

        alive = []
        for tr in self.tracks:
            if tr.state in ("provvisoria", "riagganciata") and sum(tr.recent) >= self.confirm_m:
                tr.state = "confermata"
                tr.was_lost, tr.lost_s = False, 0.0
                tr.last_x = float(tr.kf.x[0])
                if tr.id is None:
                    tr.id = self._next_id
                    self._next_id += 1
            if tr.state == "confermata":
                if tr.missed_s > self.max_coast_s:
                    tr.state = "persa"
                    tr.was_lost = True
                    tr.lost_s = tr.missed_s
            elif tr.state == "provvisoria":
                if tr.missed_run >= 2:
                    continue
            elif tr.state == "riagganciata":
                if tr.missed_run >= 2:
                    tr.state = "persa"
            if tr.state == "persa" and tr.lost_s > self.max_lost_s:
                continue
            alive.append(tr)
        self.tracks = alive

        return [dict(id=tr.id, range=tr.kf.x[0], vel=tr.kf.x[1], coasting=tr.missed_run > 0)
                for tr in self.tracks if tr.state == "confermata"]


MIN_SEP = 0.08


def simulate_scene(dt, duration=10.0, seed=0, p_detect=0.95, p_false=0.015):
    rng = np.random.default_rng(seed)
    n = int(duration / dt)
    t = np.arange(n) * dt
    truths = {
        "A": 0.5 + 0.2 * t,
        "B": 2.5 - 0.2 * t,
        "C": np.where((t >= 6) & (t < 9), 0.9, np.nan),
    }
    frames = []
    for k in range(n):
        zs = []
        for tr in truths.values():
            if not np.isnan(tr[k]) and rng.random() < p_detect:
                zs.append(tr[k] + rng.normal(0, 0.015))
        zs.sort()
        merged = []
        for z in zs:
            if merged and z - merged[-1][-1] < MIN_SEP:
                merged[-1].append(z)
            else:
                merged.append([z])
        zs = [float(np.mean(g)) for g in merged]
        if rng.random() < p_false:
            zs.append(float(rng.uniform(0.3, 2.6)))
        frames.append(sorted(zs))
    return t, truths, frames
