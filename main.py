"""StatFoot CLI - the same six modes as roboflow/sports examples/soccer.
  python main.py --source_video_path data/2e57b9_0.mp4 --target_video_path out.mp4 --mode RADAR
Modes: PITCH_DETECTION PLAYER_DETECTION BALL_DETECTION PLAYER_TRACKING TEAM_CLASSIFICATION RADAR"""
import argparse, pathlib, sys
import cv2, numpy as np
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from sportsvision.pitch import get_sport
from sportsvision.detector import Detector, PitchKeypointModel, foot_point
from sportsvision.geometry import PitchHomography, CameraMotion
from sportsvision.team import TeamClassifier
from sportsvision.ball import BallTracker
from sportsvision import visualize as viz

MODES = ["PITCH_DETECTION", "PLAYER_DETECTION", "BALL_DETECTION", "PLAYER_TRACKING", "TEAM_CLASSIFICATION", "RADAR"]
D, STRIDE = ROOT / "data", 60
ROLE = {"player": (0, 215, 255), "goalkeeper": (80, 200, 80), "referee": (0, 0, 255), "ball": (255, 255, 255)}


def wt(name, fallback=None):
    p = D / name
    if p.exists():
        return str(p)
    if fallback is None:
        sys.exit(f"Missing {p}. Run:  python scripts/setup_models.py")
    return fallback


def fit_teams(src, det):
    tc, cap = TeamClassifier(), cv2.VideoCapture(src)
    for f in range(0, int(cap.get(7)), STRIDE):          # sample every 60th frame, like the reference
        cap.set(1, f); ok, fr = cap.read()
        if not ok:
            break
        r = det.model.predict(fr, conf=0.3, verbose=False, device=det.device)[0]
        bx = [b for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
              if det.role_of.get(c) == "player"]
        tc.collect(fr, bx, [None] * len(bx))
    cap.release(); tc.fit(); return tc


def teams_of(d, tc, fr):
    """player -> team by kit clustering; goalkeeper -> nearest team centroid; referee -> -1."""
    pi = [i for i, n in enumerate(d.cls_name) if n in ("player", "goalkeeper")]
    out = tc.assign(fr, d.track_ids[pi], d.boxes[pi], [d.polygons[i] for i in pi]) if pi else {}
    ctr = {}
    for t in (0, 1):
        pts = [((d.boxes[i][0] + d.boxes[i][2]) / 2, d.boxes[i][3]) for i in pi
               if d.cls_name[i] == "player" and out.get(int(d.track_ids[i])) == t]
        if pts:
            ctr[t] = np.mean(pts, axis=0)
    for i in pi:
        if d.cls_name[i] == "goalkeeper" and len(ctr) == 2:
            c = np.array([(d.boxes[i][0] + d.boxes[i][2]) / 2, d.boxes[i][3]])
            out[int(d.track_ids[i])] = min(ctr, key=lambda t: np.linalg.norm(ctr[t] - c))
    for i, n in enumerate(d.cls_name):
        if n == "referee":
            out[int(d.track_ids[i])] = -1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_video_path", required=True); ap.add_argument("--target_video_path", required=True)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--mode", choices=MODES, default="RADAR")
    a = ap.parse_args(); mode = a.mode
    sp = get_sport("football32"); T = sp["template"]
    kp = PitchKeypointModel(wt("football-pitch-detection.pt"), a.device) if mode in ("PITCH_DETECTION", "RADAR") else None
    det = None if mode == "PITCH_DETECTION" else Detector(
        wt("football-player-detection.pt", "yolov8m.pt"), a.device, 1280, class_map=sp["class_map"],
        ball_weights=wt("football-ball-detection.pt", "") or None, ball_every=1 if mode == "BALL_DETECTION" else 3)
    tc = fit_teams(a.source_video_path, det) if mode in ("TEAM_CLASSIFICATION", "RADAR") else None
    cap = cv2.VideoCapture(a.source_video_path)
    fps, W, H = cap.get(5) or 25, int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(a.target_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    cam, hom, bt, n = CameraMotion(), PitchHomography(T), BallTracker(), 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        n += 1; img = fr.copy()
        if mode == "PITCH_DETECTION":
            xy, cf = kp(fr)
            for i in range(0 if xy is None else len(xy)):
                if cf[i] > 0.5:
                    cv2.circle(img, tuple(map(int, xy[i])), 6, (255, 20, 147), -1)
                    cv2.putText(img, str(i + 1), tuple(map(int, xy[i] + 6)), 0, 0.5, (255, 255, 255), 1)
        else:
            d = det(fr, search_ball_tiles=True)
            tm = teams_of(d, tc, fr) if tc else {}
            M = cam.estimate(fr, [b for b, nme in zip(d.boxes, d.cls_name) if nme != "ball"]) if mode == "RADAR" else None
            for b, p, tid, nme in zip(d.boxes, d.polygons, d.track_ids, d.cls_name):
                if nme == "ball" and mode != "BALL_DETECTION":
                    continue
                col = viz.TEAM_COLORS.get(tm.get(int(tid))) if tc and nme != "ball" else ROLE[nme]
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                if mode != "PLAYER_DETECTION" and tid >= 0 and nme != "ball":
                    cv2.putText(img, f"#{int(tid)}", (x1, y1 - 5), 0, 0.5, col, 1)
            bs = bt.update(d.ball)
            if bs and mode in ("BALL_DETECTION", "RADAR", "PLAYER_TRACKING"):
                cv2.circle(img, (int(bs[0]), int(bs[1])), 9, (0, 255, 255), 2)
            if mode == "RADAR":
                kxy, kcf = kp(fr); hom.update(kxy, kcf, M)
                sel = [i for i, nme in enumerate(d.cls_name) if nme != "ball" and d.track_ids[i] >= 0]
                pxy = hom.to_pitch([foot_point(d.boxes[i], d.polygons[i]) for i in sel]) if sel else []
                players = {int(d.track_ids[i]): (float(p[0]), float(p[1]), tm.get(int(d.track_ids[i]), 0))
                           for i, p in zip(sel, pxy) if np.isfinite(p).all()}
                bxy = hom.to_pitch([(bs[0], bs[1])])[0] if bs else None
                mini = viz.draw_minimap(T, players, bxy)
                mh = int(H * 0.3); mw = int(mini.shape[1] * mh / mini.shape[0])
                img[H - mh - 10:H - 10, 10:10 + mw] = cv2.resize(mini, (mw, mh))
        out.write(img)
        if n % 25 == 0:
            print("frame", n, flush=True)
    cap.release(); out.release(); print("saved", a.target_video_path)


if __name__ == "__main__":
    main()
