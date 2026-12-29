"""Ball tracking: constant-velocity Kalman filter with adaptive gating and gap bridging."""
from __future__ import annotations
import numpy as np


class BallTracker:
    def __init__(self, max_gap=20, base_gate=80.0, q=4.0, r=6.0):
        self.max_gap, self.base_gate = max_gap, base_gate
        self.q, self.r = q, r
        self.x = None            # [px, py, vx, vy]
        self.P = None
        self.miss = 0
        self.hits = 0            # consecutive confirmations; track is tentative until >= 2
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

    def _init(self, candidates):
        if not candidates:
            return None
        c = max(candidates, key=lambda c: c[2])
        self.x = np.array([c[0], c[1], 0, 0], float)
        self.P = np.eye(4) * 50.0
        self.miss, self.hits = 0, 1
        return (float(c[0]), float(c[1]), "detected")

    def _predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.eye(4) * self.q

    def update(self, candidates):
        """candidates: list of (x, y, conf). Returns (x, y, state) with state in
        {'detected','predicted'} or None if track is lost."""
        if self.x is None:
            return self._init(candidates)
        self._predict()
        gate = self.base_gate * (1 + 0.5 * self.miss)
        best, best_score = None, -1
        for (cx, cy, cf) in candidates:
            d = np.hypot(cx - self.x[0], cy - self.x[1])
            if d <= gate:
                score = cf / (1.0 + d / gate)
                if score > best_score:
                    best, best_score = (cx, cy), score
        if best is None and self.hits < 2:
            # tentative track was not confirmed -> it was probably a false positive
            self.x = None
            return self._init(candidates)
        if best is not None:
            self.hits += 1
            z = np.array(best, float)
            S = self.H @ self.P @ self.H.T + np.eye(2) * self.r
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ (z - self.H @ self.x)
            self.P = (np.eye(4) - K @ self.H) @ self.P
            self.miss = 0
            return (float(self.x[0]), float(self.x[1]), "detected")
        self.miss += 1
        if self.miss > self.max_gap:
            self.x = None
            return None
        return (float(self.x[0]), float(self.x[1]), "predicted")
