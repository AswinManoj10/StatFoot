"""Download the football PITCH keypoint model from Hugging Face.
Resumable and retries forever, so it survives a slow or dropping connection.

    python scripts/get_hf_models.py

Saves to  data/football-pitch-detection.pt  (the name StatFoot looks for).
Model: martinjolif/yolo-football-pitch-detection (YOLOv8 pose, 32 keypoints, AGPL-3.0).
"""
import json, pathlib, time, urllib.error, urllib.request

REPO = "martinjolif/yolo-football-pitch-detection"
DEFAULT_FILE = "yolo-football-pitch-detection.pt"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "football-pitch-detection.pt"


def find_file():
    """Ask Hugging Face which .pt file the repo contains (falls back to the expected name)."""
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}", timeout=30) as r:
            files = [s["rfilename"] for s in json.load(r).get("siblings", [])]
        pts = [f for f in files if f.endswith(".pt")]
        if pts:
            return pts[0]
    except Exception as e:
        print("Could not list repo files, using the default name:", e)
    return DEFAULT_FILE


def download(url, dest):
    tmp = dest.with_suffix(".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 201):
        have = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "StatFoot"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                resumed = r.status == 206 and have > 0
                if not resumed:
                    have = 0
                cr = r.headers.get("Content-Range")
                total = int(cr.split("/")[-1]) if cr else have + int(r.headers.get("Content-Length", 0))
                with open(tmp, "ab" if resumed else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        print(f"\r  {have / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            if have > 1_000_000 and (not total or have >= total):
                tmp.replace(dest)
                print(f"\nSaved: {dest}")
                return True
        except urllib.error.HTTPError as e:
            if e.code == 416 and tmp.exists() and tmp.stat().st_size > 1_000_000:   # already complete
                tmp.replace(dest)
                print(f"\nSaved: {dest}")
                return True
            print(f"\nHTTP {e.code} - retrying (attempt {attempt})")
        except Exception as e:
            print(f"\nConnection problem ({e.__class__.__name__}) - retrying (attempt {attempt})")
        time.sleep(3)
    return False


def main():
    if OUT.exists():
        print("Already have", OUT)
    else:
        name = find_file()
        url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
        print("Downloading", url)
        if not download(url, OUT):
            raise SystemExit("Download failed. Open the URL above in your browser, save the file, "
                             f"and rename it to {OUT.name} inside the data folder.")
    try:                                              # sanity check: should be 32 keypoints
        from ultralytics import YOLO
        shape = YOLO(str(OUT)).model.kpt_shape
        print("Keypoint shape:", shape, "(expected [32, 3])")
    except Exception as e:
        print("Could not verify the model (this is OK):", e)
    print("\nNote: you still need the player and ball models for goalkeepers, ball and possession.")


if __name__ == "__main__":
    main()
