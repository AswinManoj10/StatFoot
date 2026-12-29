"""Physical / tactical analytics in metric pitch space."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def smooth_series(a, k=7):
    if len(a) < k:
        return np.asarray(a, float)
    pad = k // 2
    ap = np.pad(np.asarray(a, float), ((pad, pad), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(ap[:, j], ker, mode="valid") for j in range(a.shape[1])], 1)


def voronoi_control(team_xy: dict, length, width, res=1.0):
    """Fraction of the pitch nearer to each team's players (simple space control)."""
    gx, gy = np.meshgrid(np.arange(0, length, res) + res / 2, np.arange(0, width, res) + res / 2)
    grid = np.stack([gx.ravel(), gy.ravel()], 1)
    pts, lab = [], []
    for t, xy in team_xy.items():
        xy = np.asarray(xy, float)
        xy = xy[np.isfinite(xy).all(1)]
        pts.append(xy); lab += [t] * len(xy)
    if not pts or sum(len(p) for p in pts) < 2:
        return {}
    _, idx = cKDTree(np.vstack(pts)).query(grid)
    lab = np.array(lab)[idx]
    return {t: float((lab == t).mean()) for t in team_xy}


class MatchAnalytics:
    def __init__(self, length, width, fps, ball_radius=2.5, max_speed=12.0):
        self.L, self.W, self.fps = length, width, fps
        self.ball_radius, self.max_speed = ball_radius, max_speed
        self.traj = defaultdict(list)     # tid -> [(frame,x,y)]
        self.team = {}
        self.ball = {}                    # frame -> (x,y)
        self.poss_frames = {0: 0, 1: 0}
        self.events = []
        self._holder = None               # (tid, team)
        self._cand, self._cand_n = None, 0
        self._ball_at_pickup = None
        self._pickup_frame = 0
        self.control = []                 # (frame, {team: frac})

    def update(self, frame, players, ball_xy):
        """players: {tid: (x, y, team)}  ball_xy: (x, y) or None, all metres."""
        for tid, (x, y, team) in players.items():
            if np.isfinite(x) and team in (0, 1):
                self.traj[tid].append((frame, x, y))
                self.team[tid] = team
        if ball_xy is not None and np.isfinite(ball_xy).all():
            self.ball[frame] = tuple(ball_xy)
            self._possession(frame, players, ball_xy)
        if frame % max(int(self.fps), 1) == 0:
            t = {k: [(x, y) for (x, y, tm) in players.values() if tm == k and np.isfinite(x)]
                 for k in (0, 1)}
            if all(len(v) >= 3 for v in t.values()):
                self.control.append((frame, voronoi_control(t, self.L, self.W, 2.0)))

    def _possession(self, frame, players, ball_xy):
        best, bd = None, 1e9
        for tid, (x, y, team) in players.items():
            if team in (0, 1) and np.isfinite(x):
                d = np.hypot(x - ball_xy[0], y - ball_xy[1])
                if d < bd:
                    best, bd = (tid, team), d
        if best is None or bd > self.ball_radius:
            return
        self.poss_frames[best[1]] += 1
        if best == self._holder:
            self._cand, self._cand_n = None, 0
            return
        if best == self._cand:
            self._cand_n += 1
        else:
            self._cand, self._cand_n = best, 1
        if self._cand_n >= 3:                         # hysteresis: 3 consecutive frames
            if self._holder is not None and self._ball_at_pickup is not None:
                dist = float(np.hypot(*(np.array(ball_xy) - np.array(self._ball_at_pickup))))
                dt = (frame - self._pickup_frame) / self.fps
                if dist > 3.0 and dt < 4.0:
                    kind = "pass" if self._holder[1] == best[1] else "turnover"
                    self.events.append(dict(frame=frame, type=kind, team=self._holder[1],
                                            from_id=self._holder[0], to_id=best[0],
                                            distance_m=round(dist, 1)))
            self._holder, self._ball_at_pickup, self._pickup_frame = best, ball_xy, frame
            self._cand, self._cand_n = None, 0

    def player_stats(self):
        rows = []
        for tid, lst in self.traj.items():
            if len(lst) < 5:
                continue
            a = np.array(lst)
            xy = smooth_series(a[:, 1:3], 7)
            dt = np.diff(a[:, 0]) / self.fps
            dt[dt <= 0] = 1 / self.fps
            step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            v = step / dt
            valid = v <= self.max_speed
            rows.append(dict(track_id=int(tid), team=int(self.team[tid]),
                             frames=len(lst),
                             distance_m=float(step[valid].sum()),
                             avg_speed_kmh=float(v[valid].mean() * 3.6) if valid.any() else 0.0,
                             top_speed_kmh=float(v[valid].max() * 3.6) if valid.any() else 0.0,
                             sprints=int(self._count_sprints(v, valid, dt))))
        return rows

    def _count_sprints(self, v, valid, dt, thr=7.0, min_s=1.0):
        n, run = 0, 0.0
        for vi, ok, d in zip(v, valid, dt):
            if ok and vi >= thr:
                run += d
            else:
                if run >= min_s:
                    n += 1
                run = 0.0
        return n + (1 if run >= min_s else 0)

    def heatmap(self, tid=None, team=None, sigma=2.0, res=1.0):
        H = np.zeros((int(self.W / res), int(self.L / res)))
        for k, lst in self.traj.items():
            if (tid is not None and k != tid) or (team is not None and self.team[k] != team):
                continue
            a = np.array(lst)
            h, _, _ = np.histogram2d(a[:, 2], a[:, 1], bins=H.shape,
                                     range=[[0, self.W], [0, self.L]])
            H += h
        H = gaussian_filter(H, sigma)
        return H / H.max() if H.max() > 0 else H

    def possession_pct(self):
        tot = sum(self.poss_frames.values())
        return {t: (100.0 * n / tot if tot else 0.0) for t, n in self.poss_frames.items()}
