"""StatFoot web app backend.   Run:  python server.py   then open http://127.0.0.1:8000 in Chrome/Edge"""
import os, shutil, subprocess, sys, threading, time, uuid, json, pathlib
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from sportsvision.pitch import get_sport
from sportsvision.autocal import auto_calibrate

JOBS = ROOT / "jobs"; JOBS.mkdir(exist_ok=True)
DATA = ROOT / "data"
STATE = {}

# imgsz = detector resolution | stride = analyse every Nth frame | pitch_every / ball_every = how often
# the pitch / ball models run | seconds = only analyse the first N seconds (None = whole video)
PRESETS = {
    "express":  dict(imgsz=640,  stride=3, video=False, pitch_every=3, ball_every=6, seconds=20),
    "fast":     dict(imgsz=640,  stride=3, video=False, pitch_every=3, ball_every=4, seconds=None),
    "balanced": dict(imgsz=960,  stride=2, video=False, pitch_every=2, ball_every=3, seconds=None),
    "accurate": dict(imgsz=1280, stride=1, video=True,  pitch_every=1, ball_every=2, seconds=None),
}


def _w(env, fname, fallback=None):
    """Model path: environment variable first, then data/<fname>, else the fallback."""
    v = os.environ.get(env)
    if v:
        return v
    f = DATA / fname
    return str(f) if f.exists() else fallback


app = FastAPI(title="StatFoot")


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.post("/api/analyze")
async def analyze(mode: str = "express", file: UploadFile = File(...)):
    jid = uuid.uuid4().hex[:10]; d = JOBS / jid; d.mkdir()
    with open(d / "video.mp4", "wb") as f:
        shutil.copyfileobj(file.file, f)
    json.dump(dict(name=file.filename, mode=mode, created=time.time()), open(d / "meta.json", "w"))
    STATE[jid] = dict(state="running", progress=0.0, stage=0, error=None, started=time.time(), eta=None)
    threading.Thread(target=_run, args=(jid, "football", mode), daemon=True).start()
    return {"job": jid}


@app.get("/api/status/{jid}")
def status(jid: str):
    return STATE.get(jid, dict(state="unknown", progress=0.0, stage=0, error="Unknown job"))


@app.get("/api/saved")
def saved():
    """Finished analyses on disk - open them instantly (run them BEFORE your presentation)."""
    out = []
    for d in sorted(JOBS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "out" / "tracks.json").exists():
            meta = json.load(open(d / "meta.json")) if (d / "meta.json").exists() else {}
            out.append(dict(job=d.name, name=meta.get("name", d.name), mode=meta.get("mode", "?"),
                            created=meta.get("created", d.stat().st_mtime),
                            annotated=(d / "out" / "annotated.mp4").exists()))
    return out


@app.get("/api/system")
def system():
    return dict(detector=bool(_w("DET_WEIGHTS", "football-player-detection.pt")),
                pitch=bool(_w("PITCH_WEIGHTS", "football-pitch-detection.pt")),
                ball=bool(_w("BALL_WEIGHTS", "football-ball-detection.pt")))


def _web_encode(path):
    """Browsers can't play OpenCV's mp4v; re-encode to H.264 if ffmpeg is available."""
    try:
        import imageio_ffmpeg
        out = path.with_name("annotated_web.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(path), "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p", "-preset", "veryfast", str(out)],
                       check=True, capture_output=True)
        out.replace(path)
    except Exception as e:
        print("web re-encode skipped:", e)


def _progress(st):
    def cb(i, n):
        p = min(i / max(n, 1), 1.0)
        el = time.time() - st["started"]
        st.update(progress=p, eta=(el / p * (1 - p)) if p > 0.03 else None)
    return cb


def _run(jid, sport, mode="express"):
    st, d = STATE[jid], JOBS / jid
    pr = PRESETS.get(mode, PRESETS["express"])
    det_w = _w("DET_WEIGHTS", "football-player-detection.pt", "yolov8m-seg.pt")
    pitch_w = _w("PITCH_WEIGHTS", "football-pitch-detection.pt")
    ball_w = _w("BALL_WEIGHTS", "football-ball-detection.pt")
    if pitch_w:
        sport = "football32"      # 32-keypoint pitch model (Roboflow dataset layout)
    try:
        cap = cv2.VideoCapture(str(d / "video.mp4")); ok, fr = cap.read(); cap.release()
        if not ok:
            raise RuntimeError("Could not read that video file.")
        tmpl = get_sport(sport)["template"]
        H, conf, quad = auto_calibrate(fr, tmpl)
        if H is None and not pitch_w:
            raise RuntimeError("Could not detect the pitch automatically. Use a wide/tactical view that "
                               "shows the whole pitch, or add the pitch model (data/football-pitch-detection.pt).")
        json.dump(dict(conf=conf, quad=None if quad is None else quad.tolist(),
                       w=fr.shape[1], h=fr.shape[0]), open(d / "calib.json", "w"))
        # with a pitch model, trust only its keypoints (the green-pitch guess can be wrong on zoomed shots)
        init_H = None if pitch_w else H
        st["stage"] = 1
        from sportsvision.pipeline import SportsPipeline
        print(f"[StatFoot] mode={mode} | player: {det_w} | pitch: {pitch_w} | ball: {ball_w}", flush=True)
        p = SportsPipeline(sport, det_weights=det_w, pitch_weights=pitch_w, ball_weights=ball_w,
                           pitch_every=pr["pitch_every"], ball_every=pr["ball_every"],
                           device=os.environ.get("DEVICE") or None,
                           imgsz=int(os.environ.get("IMGSZ", pr["imgsz"])), warmup_frames=30)
        env_frames = int(os.environ.get("MAX_FRAMES", "0")) or None
        p.run(d / "video.mp4", d / "out", max_frames=env_frames, stride=pr["stride"],
              save_video=pr["video"], init_H=init_H, on_progress=_progress(st),
              max_seconds=None if env_frames else pr["seconds"])
        st["stage"] = 2
        if pr["video"]:
            _web_encode(d / "out" / "annotated.mp4")
        st["annotated"] = pr["video"]; st["eta"] = 0; st["state"] = "done"
    except Exception as e:
        import traceback; traceback.print_exc()
        st.update(state="error", error=str(e))


app.mount("/jobs", StaticFiles(directory=JOBS), name="jobs")

if __name__ == "__main__":
    import uvicorn
    print("\n  StatFoot is running  ->  open  http://127.0.0.1:8000  in Chrome or Edge\n")
    uvicorn.run(app, host="127.0.0.1", port=8000)
