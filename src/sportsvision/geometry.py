"""Camera geometry: keypoint homography, camera-motion propagation, temporal smoothing."""
from __future__ import annotations
import numpy as np
import cv2
from .pitch import PitchTemplate


def _norm(H):
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


class CameraMotion:
    """Frame-to-frame background motion (homography) with player regions masked out.

    Used to propagate the image->pitch homography on frames where too few pitch
    keypoints are detected (zoomed-in or occluded broadcast shots).
    """

    def __init__(self, max_corners=400):
        self.max_corners = max_corners
        self.prev_gray = None

    def estimate(self, frame_bgr, exclude_boxes=()):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        M = None
        if self.prev_gray is not None:
            mask = np.full(gray.shape, 255, np.uint8)
            for x1, y1, x2, y2 in exclude_boxes:
                cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 0, -1)
            p0 = cv2.goodFeaturesToTrack(self.prev_gray, self.max_corners, 0.01, 8, mask=mask)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None)
                ok = st.ravel() == 1
                if ok.sum() >= 12:
                    M, _ = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 3.0)  # prev -> cur
        self.prev_gray = gray
        return M


class PitchHomography:
    """Estimates H (image -> pitch metres) per frame.

    Priority: (1) RANSAC on detected pitch keypoints; (2) camera-motion propagation;
    (3) last known H. Output is exponentially smoothed to remove jitter.
    """

    def __init__(self, template: PitchTemplate, conf_thr=0.5, min_points=4,
                 reproj_px=12.0, smooth=0.6):
        self.t = template
        self.conf_thr, self.min_points = conf_thr, min_points
        self.reproj_px, self.smooth = reproj_px, smooth
        self.H = None                # image -> pitch
        self.source = "none"
        self.n_inliers = 0

    def _from_keypoints(self, kps_xy, kps_conf):
        idx = np.where(kps_conf >= self.conf_thr)[0]
        if len(idx) < self.min_points:
            return None, 0
        img = kps_xy[idx].astype(np.float32)
        world = self.t.keypoints[idx].astype(np.float32)
        Hp2i, inl = cv2.findHomography(world, img, cv2.RANSAC, self.reproj_px)  # pitch->image
        if Hp2i is None or abs(np.linalg.det(Hp2i)) < 1e-12:
            return None, 0
        inl = inl.ravel().astype(bool)
        if inl.sum() < self.min_points:
            return None, 0
        # refit on inliers only for accuracy
        Hp2i, _ = cv2.findHomography(world[inl], img[inl], 0)
        if Hp2i is None:
            return None, 0
        proj = cv2.perspectiveTransform(world[inl][None], Hp2i)[0]
        if np.linalg.norm(proj - img[inl], axis=1).mean() > self.reproj_px:
            return None, 0
        try:
            return _norm(np.linalg.inv(Hp2i)), int(inl.sum())
        except np.linalg.LinAlgError:
            return None, 0

    def update(self, kps_xy=None, kps_conf=None, cam_motion=None):
        Hn, n = (None, 0)
        if kps_xy is not None:
            Hn, n = self._from_keypoints(np.asarray(kps_xy), np.asarray(kps_conf))
        if Hn is not None:
            self.source, self.n_inliers = "keypoints", n
            if self.H is None or self.smooth <= 0:
                self.H = Hn
            else:
                self.H = _norm(self.smooth * self.H + (1 - self.smooth) * Hn) \
                    if self._close(self.H, Hn) else Hn
        elif self.H is not None and cam_motion is not None:
            try:
                self.H = _norm(self.H @ np.linalg.inv(cam_motion))   # cur -> prev -> pitch
                self.source, self.n_inliers = "motion", 0
            except np.linalg.LinAlgError:
                self.source = "stale"
        elif self.H is not None:
            self.source = "stale"
        return self.H

    def _close(self, A, B, tol=0.25):
        pts = np.array([[[200, 200]], [[900, 200]], [[900, 500]], [[200, 500]]], np.float32)
        a = cv2.perspectiveTransform(pts, A)[:, 0]
        b = cv2.perspectiveTransform(pts, B)[:, 0]
        scale = max(self.t.length, 1.0)
        return float(np.linalg.norm(a - b, axis=1).mean()) < tol * scale * 0.2

    def to_pitch(self, pts_xy):
        pts = np.asarray(pts_xy, np.float32).reshape(-1, 1, 2)
        if self.H is None or len(pts) == 0:
            return np.full((len(pts), 2), np.nan, np.float32)
        return cv2.perspectiveTransform(pts, self.H)[:, 0]

    def in_bounds(self, xy, margin=3.0):
        xy = np.asarray(xy)
        return ((xy[:, 0] > -margin) & (xy[:, 0] < self.t.length + margin) &
                (xy[:, 1] > -margin) & (xy[:, 1] < self.t.width + margin))
