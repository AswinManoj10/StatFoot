"""Measure team-assignment accuracy on player crops YOU labelled by hand.

Folder layout (use tight crops of single players, ~30+ per team; referee is optional):
    labels/
        A/        crops of Team A players
        B/        crops of Team B players
        referee/  crops of referees (optional)

    python scripts/eval_teams.py labels

How it works: it runs the same kit-colour clustering StatFoot uses (unsupervised, fitted on the A+B crops
without looking at the labels), then compares the two clusters with your labels. Cluster numbers are
arbitrary, so the better of the two possible matchings is scored.
"""
import pathlib, sys
import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from sportsvision.team import TeamClassifier

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load(folder):
    imgs = []
    for p in sorted(pathlib.Path(folder).glob("*")):
        if p.suffix.lower() in EXT:
            im = cv2.imread(str(p))
            if im is not None and im.shape[0] >= 24 and im.shape[1] >= 12:
                imgs.append(im)
    return imgs


def box(im):
    return (0, 0, im.shape[1], im.shape[0])


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python scripts/eval_teams.py <labels folder>   (subfolders A, B, referee)")
    root = pathlib.Path(sys.argv[1])
    A, B = load(root / "A"), load(root / "B")
    R = load(root / "referee") if (root / "referee").exists() else []
    if len(A) < 5 or len(B) < 5:
        sys.exit(f"Need at least 5 crops in A and in B (found {len(A)} and {len(B)}); 30+ each is better.")

    tc = TeamClassifier()
    for im in A + B:
        tc.collect(im, [box(im)], None)
    if len(tc.samples) < 6:
        sys.exit("Too few usable crops (they may be too small or too blurry). Use larger, tighter crops.")
    tc.fit()

    def pred(imgs):
        return [tc.predict_one(im, box(im)) for im in imgs]

    pa, pb = pred(A), pred(B)
    pa = [p for p in pa if p is not None]
    pb = [p for p in pb if p is not None]

    def acc(a_cluster):
        ok = sum(p == a_cluster for p in pa) + sum(p == 1 - a_cluster for p in pb)
        return ok / max(len(pa) + len(pb), 1)

    a_cluster = 0 if acc(0) >= acc(1) else 1
    accuracy = acc(a_cluster)
    conf = np.zeros((2, 3), int)       # rows: true A,B ; cols: predicted A, B, outlier
    for p in pa:
        conf[0, {a_cluster: 0, 1 - a_cluster: 1}.get(p, 2)] += 1
    for p in pb:
        conf[1, {1 - a_cluster: 1, a_cluster: 0}.get(p, 2)] += 1

    print(f"Crops used: A={len(pa)}  B={len(pb)}")
    print(f"Team accuracy (A vs B): {100 * accuracy:.1f}%\n")
    print("Confusion matrix (rows = your label, columns = StatFoot):")
    print("            pred A   pred B   outlier")
    print(f"  true A    {conf[0, 0]:6d}   {conf[0, 1]:6d}   {conf[0, 2]:6d}")
    print(f"  true B    {conf[1, 0]:6d}   {conf[1, 1]:6d}   {conf[1, 2]:6d}")
    if R:
        pr = [p for p in pred(R) if p is not None]
        if pr:
            print(f"\nReferees flagged as 'not a team' (outlier): {100 * np.mean([p == -1 for p in pr]):.0f}% of {len(pr)}")
    print("\nTip: if accuracy is low, kits may look alike in colour (e.g. dark vs navy) - say so in your report.")


if __name__ == "__main__":
    main()
