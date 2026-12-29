"""Download the pre-trained football models + sample videos published by roboflow/sports
(examples/soccer/setup.sh).  pip install gdown ; python scripts/setup_models.py
Models are YOLOv8 (AGPL-3.0 licence). If Google Drive is blocked, download the same file ids in a browser."""
import pathlib, sys
try:
    import gdown
except ImportError:
    sys.exit("Run first:  pip install gdown")
D = pathlib.Path(__file__).resolve().parents[1] / "data"; D.mkdir(exist_ok=True)
FILES = {  # file ids copied from roboflow/sports examples/soccer/setup.sh
    "football-player-detection.pt": "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q",
    "football-ball-detection.pt": "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V",
    "football-pitch-detection.pt": "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf",
    "2e57b9_0.mp4": "19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf",
    "0bfacc_0.mp4": "12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF",
    "08fd33_0.mp4": "1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-",
}
for name, fid in FILES.items():
    out = D / name
    if out.exists():
        print("have", name); continue
    try:
        gdown.download(id=fid, output=str(out), quiet=False)
    except Exception as e:
        print("FAILED", name, e)
print("\nDone. Files are in", D, "- the website picks them up automatically.")
