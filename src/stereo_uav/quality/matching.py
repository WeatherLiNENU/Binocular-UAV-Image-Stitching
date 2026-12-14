"""Image-only proposal and verification. All saved points use native pixel centers."""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..visual_graph.features import load_stereo_pairs
from ..visual_graph.models import Config


@dataclass
class Features:
    shape: tuple
    xy: np.ndarray
    desc: np.ndarray
    index: object
    scale: float


@dataclass
class Edge:
    i: int
    j: int
    a: np.ndarray
    b: np.ndarray


def inputs(directory=None, left=None, right=None):
    if directory:
        if left or right:
            raise ValueError("Choose one image folder or a synchronized pair of folders")

        def order(path):
            return [int(v) if v.isdigit() else v for v in re.split(r"(\d+)", path.name.lower())]

        files = sorted(
            (
                p
                for p in Path(directory).iterdir()
                if p.is_file()
                and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
            ),
            key=order,
        )
        if not files:
            raise ValueError("No input images")
        return files, 1
    if not (left and right):
        raise ValueError("Supply --input or both --left and --right")
    # Read the first numeric frame ID, with or without a camera prefix.
    cfg = Config(FRAME_ID_REGEX=r"^\D*(\d+)")
    _, paths = load_stereo_pairs(Path(left), Path(right), cfg)
    return list(paths.values()), 2


def read(path, mode):
    image = cv2.imdecode(np.fromfile(path, np.uint8), mode | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def extract(path, side):
    cv2.setRNGSeed(7)
    gray = read(path, cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    scale = min(1.0, side / max(h, w))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=5500, contrastThreshold=0.018)
    kp, desc = sift.detectAndCompute(gray, None)
    if len(kp) < 16:
        return Features((h, w), np.empty((0, 2)), np.empty((0, 128), "f"), None, scale)
    # Strong points first for retrieval. Suppress duplicate orientations at one location.
    order = np.argsort([-k.response for k in kp])
    xy = np.array([k.pt for k in kp])[order]
    keep = np.sort(np.unique(np.rint(xy), axis=0, return_index=True)[1])
    xy = (xy[keep] + 0.5) / scale - 0.5
    desc = desc[order[keep]]
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1))
    index = cv2.flann_Index(desc, dict(algorithm=1, trees=4)) if len(desc) >= 12 else None
    return Features((h, w), xy, desc, index, scale)


def proposals(features, cameras, top=6):
    """Use a shared descriptor index to nominate cross-strip and revisit edges."""
    n = len(features)
    pairs = {(j, i) for i in range(n) for j in range(max(0, (i // cameras - 2) * cameras), i)}
    short = [f.desc[:320] for f in features]
    owner = np.repeat(np.arange(n), [len(d) for d in short])
    if len(owner) < 8:
        return sorted(pairs)
    cv2.setRNGSeed(7)
    bank = np.vstack(short)
    tree = cv2.flann_Index(bank, dict(algorithm=1, trees=5))
    for i, d in enumerate(short):
        if not len(d):
            continue
        ids, dist = tree.knnSearch(d, 8, params=dict(checks=96))
        target = owner[ids]
        # FLANN returns squared L2 distances.
        valid = (target != i) & (dist < 0.30)
        votes = np.bincount(target[valid], weights=np.exp(-12 * dist[valid]), minlength=n)
        count = 0
        for j in np.argsort(-votes):
            if votes[j] < 0.6 or count >= top:
                break
            if abs(i // cameras - j // cameras) > 2:
                pairs.add(tuple(sorted((i, int(j)))))
                count += 1
    return sorted(pairs)


def verify(f, g):
    if f.index is None or g.index is None:
        return None
    ids, d = g.index.knnSearch(f.desc, 2, params=dict(checks=64))
    ix = np.flatnonzero(d[:, 0] < 0.80**2 * d[:, 1])
    if len(ix) < 16:
        return None
    iy = ids[ix, 0]
    back, e = f.index.knnSearch(g.desc[iy], 2, params=dict(checks=64))
    ok = (back[:, 0] == ix) & (e[:, 0] < 0.87**2 * e[:, 1])
    x, y = f.xy[ix[ok]], g.xy[iy[ok]]
    if len(x) < 16:
        return None
    H, mask = cv2.findHomography(
        x, y, cv2.USAC_MAGSAC, 4 / g.scale, maxIters=3000, confidence=0.999
    )
    if H is None or mask.sum() < max(16, 0.28 * len(x)):
        return None
    x, y = x[mask.ravel() > 0], y[mask.ravel() > 0]
    for pts, shape in [(x, f.shape), (y, g.shape)]:
        area = cv2.contourArea(cv2.convexHull(pts.astype("f")))
        if area < 0.025 * np.prod(shape):
            return None
    # Bound local distortion over the observed patch, including narrow overlaps.
    c = x.mean(0)
    den = H[2, :2] @ c + H[2, 2]
    if abs(den) < 1e-8:
        return None
    v = (H[:2, :2] @ c + H[:2, 2]) / den
    J = (H[:2, :2] - np.outer(v, H[2, :2])) / den
    hi, lo = np.linalg.svd(J, compute_uv=False)
    if np.linalg.det(J) <= 0 or lo < 0.35 or hi > 3 or hi > 1.7 * lo:
        return None
    return x, y


def match(paths, cameras, side, workers):
    with ThreadPoolExecutor(workers) as pool:
        fs = list(pool.map(lambda p: extract(p, side), paths))
        pairs = proposals(fs, cameras)
        print(f"{len(paths)} images, {len(pairs)} candidates", flush=True)

        def check(pair):
            i, j = pair
            points = verify(fs[i], fs[j])
            return Edge(i, j, *points) if points is not None else None

        edges = [e for e in pool.map(check, pairs) if e is not None]
    return np.array([f.shape for f in fs]), edges
