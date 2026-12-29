# StatFoot — Project Brief (handoff for a new Claude chat) — UPDATED

> Attach this file + `statfoot.zip` + the 6 replacement files listed in section 3, then paste the starter prompt in section 11.

## 1. What the project is
**StatFoot**: football-only deep-learning + computer-vision analytics web app for a class presentation.
Upload a match video -> detect/track players, goalkeepers, referees, ball -> split players into two teams ->
map everything to a top-down pitch (minimap) -> animated dashboard (heatmaps, possession, passes, speed/distance,
formations, territorial control). Student-level but advanced.

Constraints: user's laptop is **CPU-only (Windows, VS Code, miniconda Python 3.13)** with **slow/flaky internet**.
Analysis must be **fast for a live demo** (it took ~15 min before). **100% accuracy is impossible — never claim it**;
state limits honestly.

## 2. Pipeline (src/sportsvision)
`pitch.py` templates (`football32` = exact 32-keypoint layout of roboflow/sports, 120x70 m) · `detector.py` (YOLO + ByteTrack,
optional separate ball model with 640x640 sliced inference every `ball_every` frames, `PitchKeypointModel`) ·
`geometry.py` (RANSAC homography from keypoints conf>0.5, optical-flow camera-motion propagation between keypoint runs) ·
`autocal.py` (green-pitch fallback, full-pitch views only) · `team.py` (masked HSV/Lab kit clustering + KMeans, per-track voting,
kit colours exported) · `ball.py` (Kalman tracker) · `formation.py` · `analytics.py` (speed, distance, sprints, possession, passes,
heatmaps, Voronoi control) · `pipeline.py` · `visualize.py`. Also `main.py` (CLI with the roboflow/sports six modes),
`server.py` (FastAPI website), `web/index.html` (dashboard), `scripts/`, `tests/test_core.py` (10 passing tests, synthetic data).

## 3. Latest changes (sent to the user one file at a time)
| File | Goes in | What it does |
|---|---|---|
| `get_hf_models.py` | `statfoot/scripts/` | Resumable download of the pitch model from Hugging Face (`martinjolif/yolo-football-pitch-detection`) to `data/football-pitch-detection.pt` |
| `pipeline.py` | `statfoot/src/sportsvision/` | Adds `max_seconds`, `ball_every`; progress reaches 100% with a time limit |
| `server.py` | `statfoot/` | Presets **express** (first 20 s, stride 3, 640px, ball every 6th frame; default), fast, balanced, accurate; ETA in status; `/api/saved` (finished analyses on disk); with a pitch model it trusts only keypoints (no green-pitch guess); no auto-opening browser |
| `index.html` | `statfoot/web/` | Express default, time-left display, **Saved analyses** list (open instantly), Home button, "n/a" instead of zeros when the ball is rarely tracked |
| `train_models.py` | `statfoot/scripts/` | Trains player + **ball** models (+ optional `--with-pitch`), exports `export/football-player-detection.pt`, `football-ball-detection.pt`, `football-pitch-detection.pt` |
| `StatFoot_Train_Colab.ipynb` | Colab only | Step-by-step GPU training notebook that downloads datasets, trains, zips `export/*.pt` |

Models are auto-detected from `statfoot/data/` (or env vars `DET_WEIGHTS`, `PITCH_WEIGHTS`, `BALL_WEIGHTS`) with exactly these names:
`football-player-detection.pt`, `football-ball-detection.pt`, `football-pitch-detection.pt`.

## 4. Datasets (Roboflow Universe, via github.com/roboflow/sports)
Players `roboflow-jvuqo/football-players-detection-3zvbc` (classes ball, goalkeeper, player, referee; boxes only; small — project page showed 372 images, v1 663 after augmentation; CC BY 4.0 on copies, verify) ·
Ball `roboflow-jvuqo/football-ball-detection-rejhg` (size/licence not checked) ·
Pitch `roboflow-jvuqo/football-field-detection-f07vi` (32 keypoints, 1 class). Larger benchmarks (unverified): SoccerNet, SportsMOT.
Download with `scripts/get_datasets.py --key <Roboflow API key>` (tries versions 20 -> 1).

## 5. Model sources
- Pitch model on Hugging Face: `martinjolif/yolo-football-pitch-detection` (YOLOv8 pose, 32 keypoints, AGPL-3.0). **Not yet downloaded/tested by Claude.**
- Player/ball checkpoints: **no verified downloadable source**. Reference repo `setup.sh` Google Drive IDs are in `scripts/setup_models.py` (links unverified; Drive is slow/blocked for the user). Reliable route = train on Colab with the notebook.
- Reference repo: github.com/roboflow/sports `examples/soccer` (MIT code; 3 separate YOLOv8 models, sliced ball inference, SigLIP+UMAP+KMeans teams, goalkeepers to nearer team). Credit it. YOLOv8 weights are AGPL-3.0.

## 6. Current status
- Code compiles; 10 unit tests pass; page JS syntax-checked with node; server endpoints smoke-tested.
- **The full pipeline has never been run by Claude with real football weights** (sandbox cannot reach them). Numbers like speed gains are untested.
- Earlier user run with generic `yolov8m-seg.pt`: possession 0%, passes 0, goalkeepers 0, ball tracked 5%, pitch-model success 0% -> because the three football `.pt` files were not in `data/`.

## 7. Open problems (next steps)
1. Get the three football models into `data/` (HF pitch model + Colab-trained player/ball) and confirm the dashboard badge says all three are loaded.
2. Run Express on a real wide-angle clip: check pitch-model success %, team separation, minimap alignment, ball-tracked %; tune thresholds (keypoint conf 0.5, `reproj_px` 12, ball gate, possession radius 2.5 m).
3. Measure real analysis time on the user's CPU; if still too slow, shorten `seconds`, raise stride, or run the analysis on Colab GPU and copy the `jobs/<id>/` folder back so it appears under **Saved analyses**.
4. Evaluation table for the report: detection mAP, tracking IDF1, homography error, team accuracy on hand-labelled crops, formation accuracy.
5. Optional: SAM2 masks from boxes, SigLIP/UMAP teams in the website, PDF export.

## 8. Known limits (state honestly)
Small datasets; boxes not masks (foot point = box bottom); ball is weakest (possession/passes depend on it); auto-calibration only works when the whole pitch is visible; camera-motion propagation drifts; formations need >= 8 visible outfield players.

## 9. Run (Windows)
```
cd statfoot
pip install fastapi uvicorn python-multipart imageio-ffmpeg
python scripts/get_hf_models.py
python server.py      # open http://127.0.0.1:8000 in Chrome/Edge (not the VS Code browser)
```
Run the demo clip in **Express** mode BEFORE class so it appears under **Saved analyses**. Quick test: `$env:MAX_FRAMES=100` (PowerShell) before `python server.py`.

## 10. Presentation advice
Open the saved analysis instead of analysing live; credit Roboflow datasets, roboflow/sports and Hugging Face model authors; show the evaluation table; explain n/a metrics as honest limits.

## 11. Starter prompt for the new chat
"I'm continuing a class project called StatFoot (football analytics: YOLOv8, ByteTrack, pitch-keypoint homography, team clustering, FastAPI dashboard). I'm attaching StatFoot_Project_Brief.md, statfoot.zip and the six replacement files. My laptop is CPU-only with slow internet. Please work through section 7, starting with getting the football models loaded and testing Express mode on my clip. Be honest about accuracy and verify what you claim."
