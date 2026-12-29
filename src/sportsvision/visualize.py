"""Rendering: instance masks, track labels, minimap, formation overlay."""
from __future__ import annotations
import numpy as np
import cv2

TEAM_COLORS = {0: (60, 76, 231), 1: (219, 152, 52), -1: (0, 215, 255), None: (200, 200, 200)}


def draw_frame(frame, det, teams, ball, formation_txt=None, alpha=0.35):
    out = frame.copy()
    overlay = frame.copy()
    for box, poly, tid, name in zip(det.boxes, det.polygons, det.track_ids, det.cls_name):
        if name == "ball":
            continue
        col = TEAM_COLORS.get(teams.get(int(tid)), TEAM_COLORS[None])
        if name == "referee":
            col = TEAM_COLORS[-1]
        if poly is not None and len(poly) >= 3:
            cv2.fillPoly(overlay, [poly.astype(np.int32)], col)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
        if tid >= 0:
            cv2.putText(out, str(int(tid)), (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, col, 1, cv2.LINE_AA)
    out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    if ball is not None:
        bx, by, state = ball
        c = (0, 255, 255) if state == "detected" else (0, 140, 255)
        cv2.circle(out, (int(bx), int(by)), 8, c, 2, cv2.LINE_AA)
    if formation_txt:
        for k, line in enumerate(formation_txt):
            cv2.putText(out, line, (20, 35 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(out, line, (20, 35 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 0), 1, cv2.LINE_AA)
    return out


def draw_minimap(template, players, ball_xy, scale=8.0, trail=None):
    img = template.draw(scale)
    for tid, (x, y, team) in players.items():
        if not np.isfinite(x):
            continue
        p = template.to_pixels(np.array([x, y]), scale).astype(int)
        cv2.circle(img, tuple(p), 6, TEAM_COLORS.get(team, TEAM_COLORS[None]), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(p), 6, (0, 0, 0), 1, cv2.LINE_AA)
    if ball_xy is not None and np.isfinite(ball_xy).all():
        p = template.to_pixels(np.array(ball_xy), scale).astype(int)
        cv2.circle(img, tuple(p), 5, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def heatmap_image(template, H, scale=8.0):
    base = template.draw(scale)
    hm = cv2.resize((H * 255).astype(np.uint8), (base.shape[1] - 40, base.shape[0] - 40))
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    roi = base[20:-20, 20:-20]
    base[20:-20, 20:-20] = cv2.addWeighted(roi, 0.4, hm, 0.6, 0)
    return base
