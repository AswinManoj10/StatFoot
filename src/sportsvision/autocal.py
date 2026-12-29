"""Automatic pitch calibration: green-pitch segmentation -> boundary quad -> homography.

Works when the whole pitch boundary is visible (tactical / wide / drone views). For
zoomed broadcast shots use a trained keypoint model (PITCH_WEIGHTS) instead.
"""
import cv2
import numpy as np


def auto_calibrate(frame, tmpl):
    """Returns (H_img2pitch, confidence 0..1, quad(4,2) in image px) or (None, 0, None)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None, 0.0, None
    c = max(cs, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    area = cv2.contourArea(hull)
    frac = area / float(frame.shape[0] * frame.shape[1])
    if frac < 0.12:
        return None, 0.0, None
    peri, quad = cv2.arcLength(hull, True), None
    for e in np.linspace(0.01, 0.12, 23):
        a = cv2.approxPolyDP(hull, e * peri, True)
        if len(a) == 4:
            quad = a[:, 0, :].astype(np.float32); break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    q = quad[np.argsort(quad[:, 1])]
    top, bot = q[:2][np.argsort(q[:2, 0])], q[2:][np.argsort(q[2:, 0])]
    src = np.float32([top[0], top[1], bot[1], bot[0]])
    L, W = float(tmpl.length), float(tmpl.width)
    H = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [L, 0], [L, W], [0, W]]))
    conf = float(min(1.0, frac / 0.45) * min(1.0, cv2.contourArea(c) / max(area, 1)))
    return H, conf, src
