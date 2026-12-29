"""Team assignment from *instance masks* (only jersey pixels vote, background excluded)."""
from __future__ import annotations
from collections import defaultdict, deque
import numpy as np
import cv2
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def torso_crop(frame, box, polygon=None):
    """Return (crop, mask) for the upper-body region; mask uses the segmentation polygon."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    if x2 - x1 < 6 or y2 - y1 < 12:
        return None, None
    crop = frame[y1:y2, x1:x2]
    mask = np.zeros(crop.shape[:2], np.uint8)
    if polygon is not None and len(polygon) >= 3:
        poly = (np.asarray(polygon) - [x1, y1]).astype(np.int32)
        cv2.fillPoly(mask, [poly], 255)
    else:
        mask[:] = 255
    h = crop.shape[0]
    top, bot = int(0.15 * h), int(0.55 * h)          # shirt region, skip head & shorts
    crop, mask = crop[top:bot], mask[top:bot]
    if crop.size == 0 or mask.sum() < 255 * 20:
        return None, None
    return crop, mask


def color_embedding(crop, mask, bins=(12, 6, 6)):
    """Masked HSV histogram + dominant Lab colour — robust, no GPU needed."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, list(bins), [0, 180, 0, 256, 0, 256]).ravel()
    hist = np.sqrt(hist / (hist.sum() + 1e-6))        # Hellinger-style normalisation
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[mask > 0].reshape(-1, 3)
    med = np.median(lab, axis=0) / 255.0
    return np.concatenate([hist, med * 3.0]).astype(np.float32)


class DeepEmbedder:
    """Optional: SigLIP/CLIP embeddings (transformers). Better for similar kits."""

    def __init__(self, name="google/siglip-base-patch16-224", device="cpu"):
        import torch
        from transformers import AutoProcessor, SiglipVisionModel
        self.torch, self.device = torch, device
        self.proc = AutoProcessor.from_pretrained(name)
        self.model = SiglipVisionModel.from_pretrained(name).to(device).eval()

    def __call__(self, crop, mask):
        img = cv2.cvtColor(crop * (mask[..., None] > 0), cv2.COLOR_BGR2RGB)
        with self.torch.no_grad():
            inp = self.proc(images=img, return_tensors="pt").to(self.device)
            out = self.model(**inp).pooler_output[0].cpu().numpy()
        return out / (np.linalg.norm(out) + 1e-8)


class TeamClassifier:
    """Unsupervised 2-team clustering fit on a warm-up window, then per-track voting.

    Referees / outliers: samples far from both centroids get label -1.
    """

    def __init__(self, embedder=color_embedding, vote_len=25, outlier_sigma=3.0):
        self.embed = embedder
        self.vote_len, self.outlier_sigma = vote_len, outlier_sigma
        self.samples = []
        self.fitted = False
        self.colors, self.team_hex, self.n = [], None, 0
        self.votes = defaultdict(lambda: deque(maxlen=vote_len))

    def collect(self, frame, boxes, polygons):
        for i, b in enumerate(boxes):
            crop, mask = torso_crop(frame, b, polygons[i] if polygons else None)
            if crop is not None:
                self.samples.append(self.embed(crop, mask))
                self.colors.append(cv2.mean(crop, mask)[:3])

    def fit(self):
        X = np.stack(self.samples)
        n_comp = min(8, X.shape[1], len(X) - 1)
        self.pca = PCA(n_components=n_comp, random_state=0).fit(X)
        Z = self.pca.transform(X)
        self.km = KMeans(2, n_init=10, random_state=0).fit(Z)
        d = np.linalg.norm(Z - self.km.cluster_centers_[self.km.labels_], axis=1)
        self.thr = d.mean() + self.outlier_sigma * d.std()
        cols, lab = np.array(self.colors), self.km.labels_
        self.team_hex = ['#%02x%02x%02x' % tuple(int(v) for v in (cols[lab == k].mean(0) if (lab == k).any() else [128] * 3)[::-1]) for k in (0, 1)]
        self.fitted = True

    def predict_one(self, frame, box, polygon=None):
        crop, mask = torso_crop(frame, box, polygon)
        if crop is None:
            return None
        z = self.pca.transform(self.embed(crop, mask)[None])
        dists = np.linalg.norm(self.km.cluster_centers_ - z, axis=1)
        k = int(dists.argmin())
        return -1 if dists[k] > self.thr else k

    def assign(self, frame, track_ids, boxes, polygons):
        """Returns {track_id: team in {0,1,-1}} using majority vote over time."""
        out = {}
        self.n += 1
        for i, tid in enumerate(track_ids):
            if len(self.votes[tid]) < 8 or self.n % 10 == 0:      # classify new tracks fast, re-check rarely
                p = self.predict_one(frame, boxes[i], polygons[i] if polygons else None)
                if p is not None:
                    self.votes[tid].append(p)
            v = self.votes[tid]
            if v:
                vals, cnt = np.unique(list(v), return_counts=True)
                out[tid] = int(vals[cnt.argmax()])
        return out
