"""Train the StatFoot models on the Roboflow datasets (use a Colab GPU - this is far too slow on a laptop).

    python scripts/train_models.py --epochs 50               # player + ball models
    python scripts/train_models.py --epochs 50 --with-pitch  # also the pitch model
                                                             # (not needed if you downloaded it from Hugging Face)

Everything is copied to  export/  using the exact file names the website looks for:
    football-player-detection.pt   football-ball-detection.pt   football-pitch-detection.pt
Copy those files into your StatFoot  data/  folder.
"""
import argparse, pathlib, shutil
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--data", default="data", help="folder made by scripts/get_datasets.py")
ap.add_argument("--player-imgsz", type=int, default=960)
ap.add_argument("--ball-imgsz", type=int, default=1280, help="the ball is tiny - keep this large")
ap.add_argument("--with-pitch", action="store_true", help="also train the 32-keypoint pitch model")
a = ap.parse_args()

data, runs, export = pathlib.Path(a.data), pathlib.Path.cwd() / "runs", pathlib.Path("export")
export.mkdir(exist_ok=True)


def train(base, yaml_path, task, name, imgsz, out_name, batch, **extra):
    yaml_path = data / yaml_path
    if not yaml_path.exists():
        print(f"[skip] {yaml_path} not found - run scripts/get_datasets.py first")
        return
    model = YOLO(base)
    model.train(data=str(yaml_path), epochs=a.epochs, imgsz=imgsz, batch=batch, patience=20,
                project=str(runs / task), name=name, exist_ok=True, **extra)
    best = runs / task / name / "weights" / "best.pt"
    if best.exists():
        shutil.copy(best, export / out_name)
        print(f"[done] exported {export / out_name}")
    else:
        print(f"[warn] training finished but {best} was not found")


# 1) players / goalkeepers / referees / ball (boxes)
train("yolov8m.pt", "players/data.yaml", "detect", "players", a.player_imgsz,
      "football-player-detection.pt", a.batch)
# 2) dedicated ball detector (used with sliced inference, so it trains on large images)
train("yolov8m.pt", "ball/data.yaml", "detect", "ball", a.ball_imgsz,
      "football-ball-detection.pt", max(2, a.batch // 2))
# 3) optional: pitch keypoints (32 points, no horizontal flips because left/right matter)
if a.with_pitch:
    train("yolov8m-pose.pt", "pitch/data.yaml", "pose", "pitch", 640,
          "football-pitch-detection.pt", a.batch, fliplr=0.0)

print("\nFinished. Download the files in the 'export' folder and copy them into your StatFoot 'data' folder.")
