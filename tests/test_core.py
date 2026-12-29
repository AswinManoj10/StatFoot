import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, cv2
from sportsvision.pitch import get_sport
from sportsvision.geometry import PitchHomography
from sportsvision.formation import (estimate_formation, TEMPLATES, FormationTracker,
                                    team_shape)
from sportsvision.ball import BallTracker
from sportsvision.analytics import MatchAnalytics, voronoi_control


def synth_H(T):
    """A plausible broadcast-camera pitch->image homography."""
    src = np.float32([[0, 0], [T.length, 0], [T.length, T.width], [0, T.width]])
    dst = np.float32([[300, 200], [1600, 220], [1900, 900], [20, 880]])
    return cv2.getPerspectiveTransform(src, dst)


def test_homography_recovers_metres():
    T = get_sport("football")["template"]
    Hp2i = synth_H(T)
    img = cv2.perspectiveTransform(T.keypoints[None], Hp2i)[0]
    img += np.random.default_rng(0).normal(0, 0.8, img.shape)        # detector noise
    img[3] += [150, -90]                                              # gross outlier
    conf = np.ones(len(img)); conf[::4] = 0.1                         # some points invisible
    ph = PitchHomography(T)
    ph.update(img, conf)
    probe = np.array([[30.0, 20.0], [70.0, 50.0]], np.float32)
    px = cv2.perspectiveTransform(probe[None], Hp2i)[0]
    est = ph.to_pitch(px)
    assert np.abs(est - probe).max() < 0.5, est


def make_team(formation, noise=0.02, seed=0, L=105, W=68, attack=1):
    rng = np.random.default_rng(seed)
    slots = TEMPLATES[formation] + rng.normal(0, noise, TEMPLATES[formation].shape)
    depth = slots[:, 0]
    x = depth * L if attack > 0 else (1 - depth) * L
    return np.stack([x, slots[:, 1] * W], 1)


def test_formation_recognition_accuracy():
    L, W = 105, 68
    ok = tot = 0
    for f in ["4-4-2", "4-3-3", "4-2-3-1", "3-5-2", "5-3-2", "3-4-3"]:
        for attack in (1, -1):
            for seed in range(5):
                xy = make_team(f, 0.02, seed, attack=attack)
                res = estimate_formation(xy, L, W, attack)
                ok += res["formation"] == f; tot += 1
    acc = ok / tot
    print("synthetic formation accuracy", acc)
    assert acc >= 0.85


def test_formation_tracker_temporal():
    L, W, fps = 105, 68, 10
    ft = FormationTracker(L, W, fps, window_s=3, step_s=1)
    base = make_team("4-3-3", 0.0)
    gk = np.array([2.0, 34.0])
    rng = np.random.default_rng(1)
    for f in range(100):
        pl = {i: (*(base[i] + rng.normal(0, 1.5, 2)), 0) for i in range(10)}
        pl[99] = (*gk, 0)
        ft.update(f, pl, gk_ids=[99])
    name, conf = ft.current(0)
    assert name == "4-3-3", (name, conf)


def test_ball_tracker_bridges_gaps():
    bt = BallTracker(max_gap=10)
    out = []
    for t in range(40):
        cand = [(100 + 10 * t, 200 + 3 * t, 0.9)] if not (15 <= t < 20) else []
        if t % 7 == 0:
            cand.append((900, 50, 0.95))                              # false positive far away
        out.append(bt.update(cand))
    assert all(o is not None for o in out)
    assert out[17][2] == "predicted"
    assert abs(out[39][0] - (100 + 390)) < 15


def test_analytics_pass_possession_speed():
    fps = 10
    an = MatchAnalytics(105, 68, fps)
    for f in range(60):
        a_x = 30 + 0.5 * f                                            # player 1 runs at 5 m/s
        players = {1: (a_x, 30.0, 0), 2: (60.0, 30.0, 0), 3: (70.0, 40.0, 1)}
        ball = (a_x, 30.0) if f < 25 else (60.0, 30.0)                # pass to player 2
        an.update(f, players, ball)
    s = {r["track_id"]: r for r in an.player_stats()}
    assert abs(s[1]["avg_speed_kmh"] - 18.0) < 1.0
    assert any(e["type"] == "pass" and e["from_id"] == 1 and e["to_id"] == 2 for e in an.events)
    assert an.possession_pct()[0] > 90


def test_space_control_and_shape():
    c = voronoi_control({0: [(20, 34)], 1: [(85, 34)]}, 105, 68)
    assert abs(c[0] - 0.5) < 0.05
    s = team_shape([(10, 10), (30, 10), (30, 50), (10, 50)])
    assert abs(s["hull_area"] - 800) < 1e-6


def test_team_classifier_on_synthetic_kits():
    from sportsvision.team import TeamClassifier
    rng = np.random.default_rng(0)
    frame = np.full((600, 1000, 3), (40, 120, 40), np.uint8)          # grass
    boxes, polys, truth = [], [], []
    for i in range(16):
        x, y = 40 + 55 * i % 900, 100 + 120 * (i // 8) + 40 * (i % 3)
        kit = (30, 30, 220) if i % 2 == 0 else (230, 200, 40)        # red vs cyan-ish
        kit = tuple(int(v) for v in np.clip(np.array(kit) + rng.normal(0, 10, 3), 0, 255))
        cv2.rectangle(frame, (x, y), (x + 30, y + 90), kit, -1)
        boxes.append((x, y, x + 30, y + 90))
        polys.append(np.array([[x, y], [x + 30, y], [x + 30, y + 90], [x, y + 90]], float))
        truth.append(i % 2)
    tc = TeamClassifier()
    for _ in range(3):
        tc.collect(frame, boxes, polys)
    tc.fit()
    out = tc.assign(frame, list(range(16)), boxes, polys)
    pred = np.array([out[i] for i in range(16)]); truth = np.array(truth)
    acc = max((pred == truth).mean(), (pred != truth).mean())
    assert acc == 1.0, acc


def test_camera_motion_propagation():
    from sportsvision.geometry import CameraMotion
    rng = np.random.default_rng(0)
    base = (rng.random((540, 960)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    M_true = np.array([[1, 0, 12], [0, 1, -5], [0, 0, 1]], np.float64)
    shifted = cv2.warpPerspective(base, M_true, (960, 540))
    cm = CameraMotion()
    cm.estimate(base)
    M = cm.estimate(shifted)
    assert M is not None
    p = cv2.perspectiveTransform(np.array([[[400., 300.]]], np.float32), M)[0, 0]
    assert abs(p[0] - 412) < 1.0 and abs(p[1] - 295) < 1.0, p


def test_auto_calibration_on_synthetic_pitch():
    from sportsvision.autocal import auto_calibrate
    T = get_sport("football")["template"]
    f = np.full((720, 1280, 3), (90, 90, 90), np.uint8)
    quad = np.int32([[330, 150], [950, 150], [1220, 650], [60, 650]])
    cv2.fillPoly(f, [quad], (40, 140, 50))
    H, conf, _ = auto_calibrate(f, T)
    assert H is not None and conf > 0.4
    p = cv2.perspectiveTransform(np.float32([[[330, 150], [1220, 650]]]), H)[0]
    assert np.abs(p - [[0, 0], [105, 68]]).max() < 1.5, p


def test_football32_matches_roboflow_layout():
    T = get_sport("football32")["template"]
    k = T.keypoints
    assert k.shape == (32, 2) and T.length == 120 and T.width == 70
    assert tuple(k[0]) == (0, 0) and tuple(k[29]) == (120, 70)          # vertices 1 and 30
    assert np.allclose(k[30], [50.85, 35]) and np.allclose(k[31], [69.15, 35])   # centre-circle ends
