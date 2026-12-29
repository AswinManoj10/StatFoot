"""Fine-tune YOLO-pose to detect pitch landmarks (order = PitchTemplate.keypoint_names).

Dataset layout (YOLO-pose format, one 'pitch' class, N keypoints with visibility flag):
  data/pitch/images/{train,val}/*.jpg
  data/pitch/labels/{train,val}/*.txt   # cls cx cy w h  x1 y1 v1 ... xN yN vN (normalised)
Public data to start from: SoccerNet-calibration, Roboflow Universe pitch-keypoint sets
(re-map their keypoint order to pitch.py or edit pitch.py to match theirs).
"""
import argparse, pathlib, yaml
from ultralytics import YOLO
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from sportsvision.pitch import get_sport


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport", default="football")
    ap.add_argument("--data-root", default="data/pitch")
    ap.add_argument("--model", default="yolov8m-pose.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    n = len(get_sport(a.sport)["template"].keypoints)
    # flip_idx: horizontal flip swaps left/right landmarks. Left as identity -> DISABLE fliplr.
    cfg = dict(path=str(pathlib.Path(a.data_root).resolve()), train="images/train",
               val="images/val", kpt_shape=[n, 3], names={0: "pitch"})
    p = pathlib.Path(a.data_root) / "pitch.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg))
    YOLO(a.model).train(data=str(p), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                        fliplr=0.0, mosaic=0.5, degrees=3, scale=0.3, patience=30,
                        project="runs/pitch", name=a.sport)


if __name__ == "__main__":
    main()
