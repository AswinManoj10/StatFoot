"""Formation recognition for football (+ generic team-shape metrics for any sport).

Two independent estimators are fused:
  A) line clustering  - split outfield players into depth lines at the largest gaps
  B) template matching - Hungarian assignment of players to canonical formation slots
Operating on temporally-median positions (robust to ball-driven movement).
"""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

FORMATIONS = ["4-4-2", "4-3-3", "4-2-3-1", "3-5-2", "3-4-3", "5-3-2", "4-1-4-1",
              "4-5-1", "5-4-1", "4-3-2-1", "4-4-1-1", "3-4-1-2", "4-1-2-1-2"]


def _slots(formation: str):
    lines = [int(c) for c in formation.split("-")]
    depths = np.linspace(0.22, 0.85, len(lines))
    pts = []
    for d, n in zip(depths, lines):
        for i in range(n):
            pts.append((d, (i + 1) / (n + 1)))
    return np.array(pts)


TEMPLATES = {f: _slots(f) for f in FORMATIONS}


def _z(a):
    return (a - a.mean(0)) / (a.std(0) + 1e-6)


def to_attack_frame(xy, length, width, attack_dir):
    """Map pitch metres to (depth, lateral) in [0,1]; depth grows toward the goal attacked."""
    xy = np.asarray(xy, float)
    depth = xy[:, 0] / length if attack_dir > 0 else 1.0 - xy[:, 0] / length
    return np.stack([depth, xy[:, 1] / width], 1)


def formation_by_lines(dl):
    """dl: (n,2) depth/lateral of outfield players. Splits depth into 3 or 4 lines at the
    largest gaps; 4 lines are only used if the extra split is nearly as clear as the others."""
    order = np.argsort(dl[:, 0])
    d = dl[order, 0]
    gaps = np.diff(d)
    if len(d) < 5:
        return None
    srt = np.sort(gaps)[::-1]
    k = 4 if (len(srt) >= 3 and srt[2] >= 0.7 * srt[1]) else 3
    cuts = np.sort(np.argsort(gaps)[-(k - 1):])
    sizes = [len(g) for g in np.split(np.arange(len(d)), cuts + 1)]
    return "-".join(map(str, sizes))


def formation_by_template(dl):
    """Hungarian match against every template; returns (name, margin, costs)."""
    n = len(dl)
    P = _z(dl)
    costs = {}
    for name, T in TEMPLATES.items():
        if n > len(T):
            continue
        Tz = _z(T)
        C = np.linalg.norm(P[:, None, :] - Tz[None, :, :], axis=2)
        r, c = linear_sum_assignment(C)
        costs[name] = C[r, c].mean()
    ranked = sorted(costs.items(), key=lambda kv: kv[1])
    margin = ranked[1][1] - ranked[0][1] if len(ranked) > 1 else 0.0
    return ranked[0][0], float(margin), costs


def estimate_formation(outfield_xy, length, width, attack_dir, min_players=8):
    """Returns dict(formation, line_estimate, template_estimate, confidence) or None."""
    outfield_xy = np.asarray(outfield_xy, float)
    if len(outfield_xy) < min_players:
        return None
    dl = to_attack_frame(outfield_xy, length, width, attack_dir)
    tmpl, margin, costs = formation_by_template(dl)
    line = formation_by_lines(dl) if len(dl) == 10 else None
    formation = tmpl
    if line is None or line not in costs:
        conf = min(0.7, 0.2 + margin)
    elif line == tmpl:
        conf = min(1.0, 0.6 + margin)
    else:
        # estimators disagree: trust the line estimate only if it fits almost as well
        if costs[line] <= costs[tmpl] * 1.05:
            formation = line
        conf = min(0.6, 0.3 + margin)
    return dict(formation=formation, line_estimate=line, template_estimate=tmpl,
                confidence=float(conf))


def infer_attack_direction(xs_history, length):
    """Team that spends most time in the left half is (heuristically) attacking right."""
    return 1 if np.nanmedian(xs_history) < length / 2 else -1


class FormationTracker:
    """Rolling-window formation estimates per team + smoothed mode."""

    def __init__(self, length, width, fps, window_s=6.0, step_s=1.0, min_players=8):
        self.L, self.W = length, width
        self.win = int(window_s * fps)
        self.step = max(int(step_s * fps), 1)
        self.min_players = min_players
        self.pos = {0: {}, 1: {}}                 # team -> track_id -> list[(frame,x,y)]
        self.history = {0: [], 1: []}             # (frame, formation, conf)
        self.attack_dir = {0: None, 1: None}

    def update(self, frame_idx, players, gk_ids=()):
        """players: dict track_id -> (x, y, team)."""
        self.gk_ids = set(gk_ids)
        for tid, (x, y, team) in players.items():
            if team in (0, 1) and np.isfinite(x):
                self.pos[team].setdefault(tid, []).append((frame_idx, x, y))
        if frame_idx % self.step == 0:
            for team in (0, 1):
                self._estimate(frame_idx, team)

    def _estimate(self, frame_idx, team):
        meds = {}
        for tid, lst in self.pos[team].items():
            recent = [(x, y) for f, x, y in lst if frame_idx - self.win <= f <= frame_idx]
            if len(recent) >= self.win * 0.4:
                meds[tid] = np.median(np.array(recent), axis=0)
        if not meds:
            return
        ids = list(meds)
        xy = np.array([meds[i] for i in ids])
        if len(xy) < self.min_players:
            return
        # goalkeeper = labelled GK if visible, else the most isolated extreme player in depth
        gk = [i for i, t in enumerate(ids) if t in self.gk_ids]
        if gk:
            g = gk[0]
        else:
            o = np.argsort(xy[:, 0])
            g = o[0] if (xy[o[1], 0] - xy[o[0], 0]) >= (xy[o[-1], 0] - xy[o[-2], 0]) else o[-1]
        ad = 1 if xy[g, 0] < self.L / 2 else -1        # GK on the left -> attacking right
        self.attack_dir[team] = ad
        outfield = np.delete(xy, g, axis=0)
        res = estimate_formation(outfield, self.L, self.W, ad, self.min_players)
        if res:
            self.history[team].append((frame_idx, res["formation"], res["confidence"]))

    def current(self, team, k=5):
        h = self.history[team][-k:]
        if not h:
            return None, 0.0
        c = Counter()
        for _, f, conf in h:
            c[f] += conf
        f, s = c.most_common(1)[0]
        return f, s / sum(c.values())

    def summary(self):
        out = {}
        for t in (0, 1):
            c = Counter(f for _, f, _ in self.history[t])
            out[t] = dict(most_common=c.most_common(3), n_estimates=len(self.history[t]))
        return out


def team_shape(xy):
    """Sport-agnostic metrics: centroid, width, depth, hull area, stretch index."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(1)]
    if len(xy) < 3:
        return None
    c = xy.mean(0)
    try:
        area = float(ConvexHull(xy).volume)
    except Exception:
        area = 0.0
    return dict(centroid=c.tolist(), width=float(np.ptp(xy[:, 1])), depth=float(np.ptp(xy[:, 0])),
                hull_area=area, stretch=float(np.linalg.norm(xy - c, axis=1).mean()))
