"""End-to-end pipeline: video -> annotated video, minimap video, stats.json/csv, heatmaps."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

from .pitch import get_sport
from .detector import Detector, PitchKeypointModel, foot_point
from .geometry import PitchHomography, CameraMotion
from .team import TeamClassifier
from .ball import BallTracker
from .formation import FormationTracker, team_shape
from .analytics import MatchAnalytics
from . import visualize as viz


class SportsPipeline:
    def __init__(self, sport="football", det_weights="yolov8m-seg.pt", pitch_weights=None,
                 device=None, imgsz=1280, warmup_frames=60, deep_team_embed=False,
                 ball_weights=None, pitch_every=1, ball_every=3):
        self.cfg = get_sport(sport)
        self.sport = sport
        self.T = self.cfg["template"]
        self.det = Detector(det_weights, device, imgsz, class_map=self.cfg["class_map"],
                            ball_weights=ball_weights, ball_every=ball_every)
        self.kp = (PitchKeypointModel(pitch_weights, device, n_kps=len(self.T.keypoints))
                   if pitch_weights else None)
        self.cam = CameraMotion()
        self.H = PitchHomography(self.T)
        embedder = None
        if deep_team_embed:
            from .team import DeepEmbedder
            embedder = DeepEmbedder(device=device or "cpu")
        self.teams = TeamClassifier(embedder) if embedder else TeamClassifier()
        self.warmup = warmup_frames
        self.pitch_every = pitch_every
        self._mi, self._kp = (det_weights, bool(ball_weights)), (0, 0)
        self.ball = BallTracker()

    def run(self, video, out_dir="outputs", max_frames=None, stride=1, save_video=True,
            init_H=None, on_progress=None, max_seconds=None):
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise FileNotFoundError(video)
        fps = (cap.get(cv2.CAP_PROP_FPS) or 25.0) / stride
        W, Hh = int(cap.get(3)), int(cap.get(4))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_seconds:                      # Express mode: only analyse the first N seconds
            max_frames = int(max_seconds * fps)
        if max_frames:
            total = min(total, max_frames * stride)   # so progress reaches 100%
        analytics = MatchAnalytics(self.T.length, self.T.width, fps,
                                   ball_radius=self.cfg["ball_radius_m"])
        ftrack = (FormationTracker(self.T.length, self.T.width, fps)
                  if self.cfg["formation"] else None)
        writer = mini_w = None
        team_of_track, shape_log, hom_log = {}, [], []
        warm_buf = []
        fi = -1
        self._log, self._fps = [], fps
        kp_try = kp_ok = 0
        if init_H is not None:          # manual calibration; camera motion propagates it
            self.H.H, self.H.source = np.array(init_H, float), 'manual'
        pbar = tqdm(total=total, desc="frames")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            fi += 1
            if fi % stride:
                continue
            if max_frames and fi // stride >= max_frames:
                break
            pbar.update(stride)
            if on_progress: on_progress(fi, total)

            det = self.det(frame, search_ball_tiles=False)
            is_player = np.array([n in ("player", "goalkeeper") for n in det.cls_name], bool)
            boxes_p = det.boxes[is_player]

            # ---- camera -> pitch ------------------------------------------------
            M = self.cam.estimate(frame, boxes_p)
            kxy, kcf = (self.kp(frame) if (self.kp and (fi // stride) % self.pitch_every == 0)
                        else (None, None))
            self.H.update(kxy, kcf, M)
            if kxy is not None:
                kp_try += 1; kp_ok += int(self.H.source == 'keypoints')
            hom_log.append(self.H.source)

            # ---- teams (warm-up fit, then per-track voting) ---------------------
            idx_p = np.where(is_player)[0]
            polys_p = [det.polygons[i] for i in idx_p]
            if not self.teams.fitted:
                warm_buf.append(len(self.teams.samples))
                self.teams.collect(frame, boxes_p, polys_p)
                if fi // stride >= self.warmup and len(self.teams.samples) > 20:
                    self.teams.fit()
            if self.teams.fitted:
                team_of_track.update(self.teams.assign(frame, det.track_ids[idx_p],
                                                       boxes_p, polys_p))
                cen = {}
                for t in (0, 1):
                    pts = [((det.boxes[i][0] + det.boxes[i][2]) / 2, det.boxes[i][3]) for i in idx_p
                           if det.cls_name[i] == "player" and team_of_track.get(int(det.track_ids[i])) == t]
                    if pts:
                        cen[t] = np.mean(pts, axis=0)
                if len(cen) == 2:          # goalkeeper joins the nearer team (reference-repo rule)
                    for i in idx_p:
                        if det.cls_name[i] == "goalkeeper" and det.track_ids[i] >= 0:
                            c = np.array([(det.boxes[i][0] + det.boxes[i][2]) / 2, det.boxes[i][3]])
                            team_of_track[int(det.track_ids[i])] = min(cen, key=lambda t: np.linalg.norm(cen[t] - c))
            # referees -> team -1
            for i, n in enumerate(det.cls_name):
                if n == "referee" and det.track_ids[i] >= 0:
                    team_of_track[int(det.track_ids[i])] = -1

            # ---- project players to pitch metres -------------------------------
            players, gk_ids, feet = {}, [], []
            sel = [i for i, n in enumerate(det.cls_name) if n in ("player", "goalkeeper", "referee")]
            for i in sel:
                feet.append(foot_point(det.boxes[i], det.polygons[i]))
            xy = self.H.to_pitch(feet) if feet else np.zeros((0, 2))
            inb = self.H.in_bounds(xy) if len(xy) else np.zeros(0, bool)
            for k, i in enumerate(sel):
                tid = int(det.track_ids[i])
                if tid < 0 or not inb[k]:
                    continue
                team = team_of_track.get(tid, None)
                if team is None:
                    continue
                players[tid] = (float(xy[k, 0]), float(xy[k, 1]), team)
                if det.cls_name[i] == "goalkeeper":
                    gk_ids.append(tid)

            # ---- ball -----------------------------------------------------------
            bstate = self.ball.update(det.ball)
            ball_xy = None
            if bstate is not None:
                p = self.H.to_pitch([(bstate[0], bstate[1])])[0]
                if np.isfinite(p).all() and self.H.in_bounds(p[None], 5.0)[0]:
                    ball_xy = p

            # ---- analytics -----------------------------------------------------
            analytics.update(fi // stride, players, ball_xy)
            ftxt = None
            if ftrack:
                ftrack.update(fi // stride, players, gk_ids)
                ftxt = []
                for t, nm in ((0, "Team A"), (1, "Team B")):
                    f, c = ftrack.current(t)
                    if f:
                        ftxt.append(f"{nm}: {f} ({c:.0%})")
            for t in (0, 1):
                pts = [(x, y) for x, y, tm in players.values() if tm == t]
                s = team_shape(pts) if len(pts) >= 3 else None
                if s and fi % max(int(fps), 1) == 0:
                    shape_log.append(dict(frame=fi // stride, team=t, **{
                        k: v for k, v in s.items() if k != "centroid"},
                        cx=s["centroid"][0], cy=s["centroid"][1]))

            self._log.append(dict(f=fi // stride,
                p=[[t, round(x, 1), round(y, 1), tm] for t, (x, y, tm) in players.items()],
                b=None if ball_xy is None else [round(float(ball_xy[0]), 1), round(float(ball_xy[1]), 1)],
                fm=[(ftrack.current(t)[0] if ftrack else None) for t in (0, 1)],
                g=[int(i) for i in gk_ids]))
            # ---- render --------------------------------------------------------
            if save_video:
                ann = viz.draw_frame(frame, det, team_of_track, bstate, ftxt)
                mini = viz.draw_minimap(self.T, players, ball_xy)
                mh = int(Hh * 0.28); mw = int(mini.shape[1] * mh / mini.shape[0])
                ann[Hh - mh - 10:Hh - 10, 10:10 + mw] = cv2.resize(mini, (mw, mh))
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), fourcc, fps, (W, Hh))
                    mini_w = cv2.VideoWriter(str(out_dir / "minimap.mp4"), fourcc, fps,
                                             (mini.shape[1], mini.shape[0]))
                writer.write(ann); mini_w.write(mini)
        pbar.close(); cap.release()
        if writer: writer.release(); mini_w.release()
        self._kp = (kp_try, kp_ok)
        return self._export(out_dir, analytics, ftrack, shape_log, hom_log)

    def _export(self, out_dir, an, ftrack, shape_log, hom_log):
        stats = pd.DataFrame(an.player_stats())
        stats.to_csv(out_dir / "player_stats.csv", index=False)
        pd.DataFrame(shape_log).to_csv(out_dir / "team_shape.csv", index=False)
        for t in (0, 1):
            cv2.imwrite(str(out_dir / f"heatmap_team{t}.png"),
                        viz.heatmap_image(self.T, an.heatmap(team=t)))
        src = pd.Series(hom_log).value_counts(normalize=True).round(3).to_dict() if hom_log else {}
        report = dict(
            sport=self.sport,
            possession_pct={int(k): round(v, 1) for k, v in an.possession_pct().items()},
            events=an.events,
            n_passes={t: sum(1 for e in an.events if e["type"] == "pass" and e["team"] == t)
                      for t in (0, 1)},
            space_control=[dict(frame=f, **{str(k): round(v, 3) for k, v in c.items()})
                           for f, c in an.control],
            formations=ftrack.summary() if ftrack else None,
            homography_source_share=src,
            pitch_model_success=(round(self._kp[1] / self._kp[0], 3) if self._kp[0] else None),
            models=dict(player=str(self._mi[0]), pitch=bool(self.kp), ball=self._mi[1]),
        )
        with open(out_dir / "report.json", "w") as f:
            json.dump(report, f, indent=2, default=str)
        with open(out_dir / 'tracks.json', 'w') as f:
            json.dump(dict(team_colors=getattr(self.teams, "team_hex", None), shapes=self.T.shapes, fps=self._fps, L=self.T.length, W=self.T.width, frames=self._log,
                           report=report, stats=an.player_stats()), f, default=str)
        return report
