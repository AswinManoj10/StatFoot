"""Download the Roboflow datasets used by this project (free Roboflow API key needed).
   pip install roboflow ;  python scripts/get_datasets.py --key YOUR_KEY
No key? Open each URL below -> 'Download Dataset' -> format 'YOLOv8' -> unzip into data/<name>."""
import argparse, pathlib
SETS = {  # name: (workspace, project, task)   source: github.com/roboflow/sports
    "players": ("roboflow-jvuqo", "football-players-detection-3zvbc", "detect"),
    "ball": ("roboflow-jvuqo", "football-ball-detection-rejhg", "detect"),
    "pitch": ("roboflow-jvuqo", "football-field-detection-f07vi", "pose"),
}
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--out", default="data")
a = ap.parse_args()
from roboflow import Roboflow
rf = Roboflow(api_key=a.key)
for name, (ws, proj, _) in SETS.items():
    p = rf.workspace(ws).project(proj)
    for v in range(20, 0, -1):                      # newest existing version wins
        try:
            p.version(v).download("yolov8", location=str(pathlib.Path(a.out) / name))
            print(f"[ok] {name}: version {v} -> {a.out}/{name}"); break
        except Exception:
            continue
    else:
        print(f"[fail] {name}: download manually from https://universe.roboflow.com/{ws}/{proj}")
