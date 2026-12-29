"""YOLO instance-segmentation + ByteTrack wrapper (ultralytics), with tiled ball search."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class FrameDetections:
    boxes: np.ndarray                    # (N,4) xyxy
    conf: np.ndarray
    cls_name: list
    track_ids: np.ndarray                # (N,) int, -1 if untracked
    polygons: list                       # per-instance (M,2) mask outline or None
    ball: list = field(default_factory=list)       # [(cx, cy, conf)]


def foot_point(box, polygon=None):
    """Ground contact point. With an instance mask we use the lowest mask pixels
    (far more accurate than the bbox bottom-centre for limbs / diving players)."""
    if polygon is not None and len(polygon) >= 5:
        ys = polygon[:, 1]
        low = polygon[ys >= np.percentile(ys, 95)]
        return float(low[:, 0].mean()), float(ys.max())
    return float((box[0] + box[2]) / 2), float(box[3])


class Detector:
    def __init__(self, weights="yolov8m-seg.pt", device=None, imgsz=1280, conf=0.25,
                 iou=0.6, tracker="bytetrack.yaml", class_map=None, ball_tiles=(2, 3), ball_weights=None, ball_every=3):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.ball_model = YOLO(ball_weights) if ball_weights else None
        self.ball_every, self._n = ball_every, 0
        self.device, self.imgsz, self.conf, self.iou = device, imgsz, conf, iou
        self.tracker, self.ball_tiles = tracker, ball_tiles
        names = self.model.names
        self.names = names
        cm = class_map or {}
        lower = {i: n.lower() for i, n in names.items()}
        self.role_of = {}
        for role, aliases in cm.items():
            for i, n in lower.items():
                if n in aliases:
                    self.role_of[i] = role
        self.ball_ids = [i for i, r in self.role_of.items() if r == "ball"]

    def _run(self, frame):
        return self.model.track(frame, persist=True, tracker=self.tracker, imgsz=self.imgsz,
                                conf=self.conf, iou=self.iou, device=self.device,
                                verbose=False)[0]

    def __call__(self, frame, search_ball_tiles=True) -> FrameDetections:
        r = self._run(frame)
        b = r.boxes
        if b is None or len(b) == 0:
            det = FrameDetections(np.zeros((0, 4)), np.zeros(0), [], np.zeros(0, int), [])
        else:
            xyxy = b.xyxy.cpu().numpy()
            conf = b.conf.cpu().numpy()
            cls = b.cls.cpu().numpy().astype(int)
            ids = (b.id.cpu().numpy().astype(int) if b.id is not None
                   else -np.ones(len(cls), int))
            polys = list(r.masks.xy) if r.masks is not None else [None] * len(cls)
            roles = [self.role_of.get(c, "other") for c in cls]
            keep = [i for i, ro in enumerate(roles) if ro != "other"]
            det = FrameDetections(xyxy[keep], conf[keep], [roles[i] for i in keep],
                                  ids[keep], [polys[i] for i in keep])
        det.ball = [((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, c)
                    for bx, c, n in zip(det.boxes, det.conf, det.cls_name) if n == "ball"]
        self._n += 1
        if self.ball_model is not None and self._n % self.ball_every == 0:
            det.ball = det.ball + self._slice_ball(frame)
        elif self.ball_model is None and not det.ball and search_ball_tiles and self.ball_ids:
            det.ball = self._ball_tiles(frame)
        return det

    def _slice_ball(self, frame):
        """640x640 sliding windows (20% overlap) so the tiny ball stays visible - as in roboflow/sports."""
        H, W = frame.shape[:2]
        xs = list(range(0, max(W - 640, 0) + 1, 512)); ys = list(range(0, max(H - 640, 0) + 1, 512))
        if W > 640 and xs[-1] + 640 < W: xs.append(W - 640)
        if H > 640 and ys[-1] + 640 < H: ys.append(H - 640)
        tiles = [(x, y) for y in ys for x in xs]
        res = self.ball_model.predict([frame[y:y + 640, x:x + 640] for x, y in tiles], imgsz=640,
                                      conf=0.2, device=self.device, verbose=False)
        out = []
        for (x, y), r in zip(tiles, res):
            for bx, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                out.append(((bx[0] + bx[2]) / 2 + x, (bx[1] + bx[3]) / 2 + y, float(c)))
        return out

    def _ball_tiles(self, frame):
        """Small objects vanish at 1280px: re-search overlapping tiles at native resolution."""
        H, W = frame.shape[:2]
        rows, cols = self.ball_tiles
        th, tw = int(H / rows * 1.25), int(W / cols * 1.25)
        out = []
        for i in range(rows):
            for j in range(cols):
                y0 = min(int(i * H / rows - 0.125 * H / rows), H - th); y0 = max(y0, 0)
                x0 = min(int(j * W / cols - 0.125 * W / cols), W - tw); x0 = max(x0, 0)
                tile = frame[y0:y0 + th, x0:x0 + tw]
                res = self.model.predict(tile, imgsz=int(np.ceil(max(th, tw) / 32) * 32), conf=0.15, device=self.device,
                                         classes=self.ball_ids, verbose=False)[0]
                for bx, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                    out.append(((bx[0] + bx[2]) / 2 + x0, (bx[1] + bx[3]) / 2 + y0, float(c)))
        return out


class PitchKeypointModel:
    """YOLO-pose model trained with train/train_pitch_keypoints.py (one 'pitch' class)."""

    def __init__(self, weights, device=None, imgsz=640, conf=0.25, n_kps=27):
        from ultralytics import YOLO
        self.m = YOLO(weights)
        self.device, self.imgsz, self.conf, self.n = device, imgsz, conf, n_kps

    def __call__(self, frame):
        r = self.m.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device,
                           verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return None, None
        i = int(r.boxes.conf.argmax())
        xy = r.keypoints.xy[i].cpu().numpy()
        cf = (r.keypoints.conf[i].cpu().numpy() if r.keypoints.conf is not None
              else np.ones(len(xy)))
        # keypoints that were not visible are returned as (0,0): zero their confidence
        cf = np.where((xy[:, 0] > 1) | (xy[:, 1] > 1), cf, 0.0)
        return xy, cf
