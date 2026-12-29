"""Fine-tune YOLO instance segmentation on sports data with classes:
   0 player, 1 goalkeeper, 2 referee, 3 ball   (YOLO-seg polygon labels).
Tip: auto-generate masks by running SAM2 on boxes from a box-labelled set (SoccerNet-GSR,
SportsMOT, Roboflow football-players), then hand-fix a few hundred frames.
"""
import argparse
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="dataset yaml")
ap.add_argument("--model", default="yolov8m-seg.pt")
ap.add_argument("--epochs", type=int, default=120)
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()
YOLO(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                    mosaic=1.0, copy_paste=0.3, hsv_h=0.015, close_mosaic=15, patience=30,
                    project="runs/detect", name="sports_seg")
