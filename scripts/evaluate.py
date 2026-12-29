"""Self-check metrics for a finished StatFoot analysis (no ground-truth labels needed).

    python scripts/evaluate.py              # newest analysis in jobs/
    python scripts/evaluate.py jobs/<id>    # a specific analysis

Prints a table and writes  evaluation.md  next to tracks.json  - paste the numbers into your report.
These are CONSISTENCY checks (is the output plausible?), not accuracy against ground truth.
"""
import json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAX_HUMAN_SPEED = 12.0       # m/s - anything faster between frames is tracking/mapping jitter


def find_tracks(arg):
    if arg:
        p = pathlib.Path(arg)
        for c in (p, p / "tracks.json", p / "out" / "tracks.json"):
            if c.is_file():
                return c
        sys.exit(f"No tracks.json found under {arg}")
    runs = sorted((ROOT / "jobs").glob("*/out/tracks.json"), key=lambda q: q.stat().st_mtime)
    if not runs:
        sys.exit("No finished analyses found in jobs/. Run one in the website first.")
    return runs[-1]


def longest_gap(flags):
    best = cur = 0
    for f in flags:
        cur = 0 if f else cur + 1
        best = max(best, cur)
    return best


def main():
    path = find_tracks(sys.argv[1] if len(sys.argv) > 1 else None)
    R = json.load(open(path))
    frames, fps, rep = R["frames"], R["fps"], R.get("report", {})
    n = len(frames)
    if n == 0:
        sys.exit("The analysis contains no frames.")

    per = {0: [], 1: [], -1: []}
    ids = {0: set(), 1: set(), -1: set()}
    tracks = {}
    for F in frames:
        c = {0: 0, 1: 0, -1: 0}
        for tid, x, y, tm in F["p"]:
            if tm in c:
                c[tm] += 1
                ids[tm].add(tid)
            tracks.setdefault(tid, []).append((F["f"], x, y))
        for k in c:
            per[k].append(c[k])
    avg = {k: float(np.mean(v)) for k, v in per.items()}
    gk = float(np.mean([len(F.get("g", [])) for F in frames]))

    ball_flags = [bool(F.get("b")) for F in frames]
    ball_pct = 100 * float(np.mean(ball_flags))
    gap_s = longest_gap(ball_flags) / fps

    steps = bad = 0
    for lst in tracks.values():
        for (f0, x0, y0), (f1, x1, y1) in zip(lst, lst[1:]):
            dt = (f1 - f0) / fps
            if dt > 0:
                steps += 1
                bad += (np.hypot(x1 - x0, y1 - y0) / dt) > MAX_HUMAN_SPEED
    jitter = 100 * bad / steps if steps else float("nan")

    frag = {k: len(ids[k]) / max(avg[k], 1e-6) for k in (0, 1) if avg[k] > 0}
    models = rep.get("models", {})
    pm = rep.get("pitch_model_success")
    poss = rep.get("possession_pct", {})
    passes = rep.get("n_passes", {})

    def flag(ok, warn=False):
        return "OK" if ok else ("check" if warn else "weak")

    rows = [
        ("Frames analysed", f"{n} ({n / fps:.1f} s of video at {fps:.1f} analysed fps)", ""),
        ("Models used", f"player={pathlib.Path(str(models.get('player', '?'))).name}, "
                        f"pitch={'yes' if models.get('pitch') else 'no'}, ball={'yes' if models.get('ball') else 'no'}", ""),
        ("Pitch model success", "n/a" if pm is None else f"{100 * pm:.0f}% of attempts",
         "" if pm is None else flag(pm >= 0.7, pm >= 0.4)),
        ("Players per frame - Team A / Team B", f"{avg[0]:.1f} / {avg[1]:.1f}",
         flag(min(avg[0], avg[1]) >= 5, min(avg[0], avg[1]) >= 3)),
        ("Team balance (|A-B|)", f"{abs(avg[0] - avg[1]):.1f} players", flag(abs(avg[0] - avg[1]) <= 3, True)),
        ("Referees / goalkeepers per frame", f"{avg[-1]:.1f} / {gk:.1f}", ""),
        ("Ball tracked", f"{ball_pct:.0f}% of frames (longest gap {gap_s:.1f} s)",
         flag(ball_pct >= 50, ball_pct >= 20)),
        ("Impossible-speed steps (jitter)", f"{jitter:.1f}% of {steps} steps above {MAX_HUMAN_SPEED:.0f} m/s",
         flag(jitter < 3, jitter < 10)),
        ("ID fragmentation (ids / players on screen)",
         ", ".join(f"Team {'AB'[k]}: {v:.1f}x" for k, v in frag.items()) or "n/a",
         flag(all(v <= 3 for v in frag.values()), all(v <= 6 for v in frag.values())) if frag else ""),
        ("Possession % (A / B)", f"{poss.get('0', poss.get(0, 0)):.0f} / {poss.get('1', poss.get(1, 0)):.0f}",
         "" if ball_pct >= 10 else "unreliable (ball rarely tracked)"),
        ("Passes (A / B)", f"{passes.get('0', passes.get(0, 0))} / {passes.get('1', passes.get(1, 0))}", ""),
    ]
    width = max(len(r[0]) for r in rows)
    lines = ["# StatFoot evaluation (self-check)", f"Source: `{path}`", "",
             "| Metric | Value | Status |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    lines += ["", "Notes:",
              "- Status is a rule of thumb (OK / check / weak), not a guarantee of accuracy.",
              "- ID fragmentation near 1x means stable tracks; high values mean many ID switches.",
              "- For real accuracy numbers, hand-label ~200 player crops (team A/B/referee) and compare, "
              "and compute detector mAP with `yolo val` on the dataset's test split."]
    text = "\n".join(lines)
    (path.parent / "evaluation.md").write_text(text, encoding="utf-8")
    print("\n".join(f"{a:<{width}}  {b}  {c}" for a, b, c in rows))
    print(f"\nSaved {path.parent / 'evaluation.md'}")


if __name__ == "__main__":
    main()
