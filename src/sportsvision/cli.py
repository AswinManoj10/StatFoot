import argparse
from .pipeline import SportsPipeline


def main():
    ap = argparse.ArgumentParser(description="Instance-aware sports analytics & formation tracker")
    ap.add_argument("video")
    ap.add_argument("--sport", default="football", choices=["football", "football32"])
    ap.add_argument("--det-weights", default="yolov8m-seg.pt",
                    help="instance-seg model; use your fine-tuned weights for best accuracy")
    ap.add_argument("--pitch-weights", default=None,
                    help="pitch keypoint model (train/train_pitch_keypoints.py)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--device", default=None)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--deep-team-embed", action="store_true")
    a = ap.parse_args()
    rep = SportsPipeline(a.sport, a.det_weights, a.pitch_weights, a.device, a.imgsz,
                         deep_team_embed=a.deep_team_embed).run(
        a.video, a.out, a.max_frames, a.stride)
    print("possession %:", rep["possession_pct"], "| formations:", rep["formations"])


if __name__ == "__main__":
    main()
