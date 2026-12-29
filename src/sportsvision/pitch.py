"""Sport templates: metric coordinates of pitch/court landmarks + drawing shapes.

The keypoint ORDER defined here is the label order you must use when annotating
data for train/train_pitch_keypoints.py.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import cv2


@dataclass
class PitchTemplate:
    name: str
    length: float                 # metres along x
    width: float                  # metres along y
    keypoints: np.ndarray         # (N,2) metres
    keypoint_names: list
    shapes: list = field(default_factory=list)   # ("line",x0,y0,x1,y1) | ("circle",cx,cy,r)

    def draw(self, scale: float = 10.0, margin: int = 20,
             bg=(34, 110, 50), fg=(255, 255, 255)) -> np.ndarray:
        h = int(self.width * scale) + 2 * margin
        w = int(self.length * scale) + 2 * margin
        img = np.full((h, w, 3), bg, np.uint8)
        P = lambda x, y: (int(x * scale) + margin, int(y * scale) + margin)
        for s in self.shapes:
            if s[0] == "line":
                cv2.line(img, P(s[1], s[2]), P(s[3], s[4]), fg, 2, cv2.LINE_AA)
            elif s[0] == "circle":
                cv2.circle(img, P(s[1], s[2]), max(int(s[3] * scale), 2), fg, 2, cv2.LINE_AA)
        return img

    def to_pixels(self, xy: np.ndarray, scale: float = 10.0, margin: int = 20) -> np.ndarray:
        return np.asarray(xy, np.float32) * scale + margin


def _rect(x0, y0, x1, y1):
    return [("line", x0, y0, x1, y0), ("line", x1, y0, x1, y1),
            ("line", x1, y1, x0, y1), ("line", x0, y1, x0, y0)]


def football_template(L=105.0, W=68.0, pb_d=16.5, pb_w=40.32, gb_d=5.5, gb_w=18.32) -> PitchTemplate:
    pb_y0, pb_y1 = (W - pb_w) / 2, (W + pb_w) / 2
    gb_y0, gb_y1 = (W - gb_w) / 2, (W + gb_w) / 2
    r = 9.15
    pts, names = [], []

    def add(n, x, y):
        names.append(n); pts.append((x, y))

    add("corner_tl", 0, 0); add("corner_bl", 0, W); add("corner_tr", L, 0); add("corner_br", L, W)
    add("half_top", L / 2, 0); add("half_bottom", L / 2, W); add("center", L / 2, W / 2)
    add("circle_top", L / 2, W / 2 - r); add("circle_bottom", L / 2, W / 2 + r)
    for side, sx in (("L", 0.0), ("R", L)):
        d = 1 if side == "L" else -1
        add(f"{side}_pb_goalline_top", sx, pb_y0); add(f"{side}_pb_goalline_bot", sx, pb_y1)
        add(f"{side}_pb_front_top", sx + d * pb_d, pb_y0); add(f"{side}_pb_front_bot", sx + d * pb_d, pb_y1)
        add(f"{side}_gb_goalline_top", sx, gb_y0); add(f"{side}_gb_goalline_bot", sx, gb_y1)
        add(f"{side}_gb_front_top", sx + d * gb_d, gb_y0); add(f"{side}_gb_front_bot", sx + d * gb_d, gb_y1)
        add(f"{side}_penalty_spot", sx + d * 11.0, W / 2)
    shapes = _rect(0, 0, L, W) + [("line", L / 2, 0, L / 2, W), ("circle", L / 2, W / 2, r)]
    shapes += _rect(0, pb_y0, pb_d, pb_y1) + _rect(L - pb_d, pb_y0, L, pb_y1)
    shapes += _rect(0, gb_y0, gb_d, gb_y1) + _rect(L - gb_d, gb_y0, L, gb_y1)
    shapes += [("circle", 11.0, W / 2, 0.3), ("circle", L - 11.0, W / 2, 0.3)]
    return PitchTemplate("football", L, W, np.array(pts, np.float32), names, shapes)


def basketball_template() -> PitchTemplate:
    L, W = 28.65, 15.24
    paint_d, py0, py1 = 5.79, 5.18, 10.06
    pts, names = [], []

    def add(n, x, y):
        names.append(n); pts.append((x, y))

    add("corner_tl", 0, 0); add("corner_bl", 0, W); add("corner_tr", L, 0); add("corner_br", L, W)
    add("half_top", L / 2, 0); add("half_bottom", L / 2, W); add("center", L / 2, W / 2)
    for side, sx in (("L", 0.0), ("R", L)):
        d = 1 if side == "L" else -1
        add(f"{side}_paint_base_top", sx, py0); add(f"{side}_paint_base_bot", sx, py1)
        add(f"{side}_paint_ft_top", sx + d * paint_d, py0); add(f"{side}_paint_ft_bot", sx + d * paint_d, py1)
        add(f"{side}_ft_center", sx + d * paint_d, W / 2)
        add(f"{side}_hoop", sx + d * 1.575, W / 2)
    shapes = _rect(0, 0, L, W) + [("line", L / 2, 0, L / 2, W), ("circle", L / 2, W / 2, 1.83)]
    shapes += _rect(0, py0, paint_d, py1) + _rect(L - paint_d, py0, L, py1)
    shapes += [("circle", paint_d, W / 2, 1.83), ("circle", L - paint_d, W / 2, 1.83),
               ("circle", 1.575, W / 2, 0.23), ("circle", L - 1.575, W / 2, 0.23)]
    return PitchTemplate("basketball", L, W, np.array(pts, np.float32), names, shapes)


def football32_template() -> PitchTemplate:
    """Pitch with the exact 32-keypoint order of roboflow/sports SoccerPitchConfiguration
    (MIT licence) = keypoint order of the Roboflow 'football-field-detection-f07vi' dataset.
    Dimensions in metres (120 x 70)."""
    w, l, pbw, pbl, gbw, gbl, r, ps = 7000, 12000, 4100, 2015, 1832, 550, 915, 1100
    v = [(0, 0), (0, (w - pbw) / 2), (0, (w - gbw) / 2), (0, (w + gbw) / 2), (0, (w + pbw) / 2), (0, w),
         (gbl, (w - gbw) / 2), (gbl, (w + gbw) / 2), (ps, w / 2),
         (pbl, (w - pbw) / 2), (pbl, (w - gbw) / 2), (pbl, (w + gbw) / 2), (pbl, (w + pbw) / 2),
         (l / 2, 0), (l / 2, w / 2 - r), (l / 2, w / 2 + r), (l / 2, w),
         (l - pbl, (w - pbw) / 2), (l - pbl, (w - gbw) / 2), (l - pbl, (w + gbw) / 2), (l - pbl, (w + pbw) / 2),
         (l - ps, w / 2), (l - gbl, (w - gbw) / 2), (l - gbl, (w + gbw) / 2),
         (l, 0), (l, (w - pbw) / 2), (l, (w - gbw) / 2), (l, (w + gbw) / 2), (l, (w + pbw) / 2), (l, w),
         (l / 2 - r, w / 2), (l / 2 + r, w / 2)]
    t = football_template(120.0, 70.0, 20.15, 41.0, 5.5, 18.32)
    t.name = "football32"
    t.keypoints = (np.array(v, np.float32) / 100.0)
    t.keypoint_names = [f"kp{i + 1:02d}" for i in range(32)]
    return t


# Per-sport configuration. class_map maps *model class names* -> semantic role.
SPORTS = {
    "football": dict(template=football_template, players_per_team=11, ball_radius_m=2.5,
                     formation=True,
                     class_map={"player": ["person", "player"], "goalkeeper": ["goalkeeper"],
                                "referee": ["referee"], "ball": ["sports ball", "ball"]}),
    "football32": dict(template=football32_template, players_per_team=11, ball_radius_m=2.5,
                       formation=True, class_map=None),
    "basketball": dict(template=basketball_template, players_per_team=5, ball_radius_m=1.5,
                       formation=False,
                       class_map={"player": ["person", "player"], "goalkeeper": [],
                                  "referee": ["referee"], "ball": ["sports ball", "ball"]}),
}


def get_sport(name: str) -> dict:
    if name not in SPORTS:
        raise ValueError(f"Unknown sport '{name}'. Available: {list(SPORTS)}. "
                         "Add yours to SPORTS in pitch.py (template + class_map).")
    cfg = dict(SPORTS[name]); cfg["template"] = cfg["template"]()
    if cfg["class_map"] is None:
        cfg["class_map"] = SPORTS["football"]["class_map"]
    return cfg
