"""Plane sweep of rectified views. The surface is a relative z field, not a DEM."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..quality.matching import read
from ..visual_graph.features import write_image
from .bundle import distort, undistort


def layout(C, R, K, shape, step):
    L = max(shape)
    s = L / step
    # The extreme points of a nearly nadir view occur close to the corners.
    corners = (np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * shape[::-1]) / L
    v = np.c_[undistort(corners, K), np.ones(4)] @ R
    d = v[:, :, :2] / v[:, :, 2:]
    p = C[:, None, :2] - d * C[:, None, 2:]
    lo, hi = p.min(1), p.max(1)
    pad = 0.08
    origin = lo.min(0) - pad
    size = tuple(np.ceil((hi.max(0) + pad - origin) * s).astype(int)[::-1])
    return origin, size, lo, hi


def project_grid(x, y, z, c, R, K, shape):
    # Broadcast a height or a raster. Coordinates use original sensor pixels.
    x, y, z = x - c[0], y - c[1], z - c[2]
    a, b, d = [r[0] * x + r[1] * y + r[2] * z for r in R]
    uv = distort(np.stack([a / d, b / d], axis=-1), K)
    return (uv * max(shape) + (shape[::-1] - 1) * 0.5).astype("f")


def rectified(path, c, R, K, shape, lo, hi, origin, s):
    start = np.floor((lo - origin) * s).astype(int) - 2
    w, h = np.ceil((hi - origin) * s).astype(int) - start + 3
    x = origin[0] + (np.arange(w) + start[0]) / s
    y = origin[1] + (np.arange(h)[:, None] + start[1]) / s
    xy = project_grid(x, y, 0, c, R, K, shape)
    uv = abs((xy + 0.5) / shape[::-1] * 2 - 1)
    weight = np.clip((0.99 - uv.max(2)) * 16, 0, 1) * np.clip((1.64 - (uv**2).sum(2)) * 4, 0, 1)
    weight[(x - c[0]) ** 2 + (y - c[1]) ** 2 > c[2] ** 2] = 0
    img = read(
        path,
        cv2.IMREAD_REDUCED_GRAYSCALE_4
        if path.suffix.lower() in (".jpg", ".jpeg")
        else cv2.IMREAD_GRAYSCALE,
    )
    target = tuple(np.maximum(2, np.rint(shape[::-1] * 1.45 * s / max(shape)).astype(int)))
    image = cv2.resize(img, target, interpolation=cv2.INTER_AREA)
    uv = (xy + 0.5) * (target / shape[::-1]).astype("f") - 0.5
    gray = cv2.remap(image, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype("f")
    # Normalize local contrast before comparing across cameras.
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 1.55)
    local = cv2.GaussianBlur(detail**2, (0, 0), 2.5)
    hp = np.clip(detail / np.sqrt(25 + local), -2.5, 2.5)
    a = np.stack([weight, weight * hp, weight * hp**2], axis=-1).astype("f")
    return a, start, (c[:2] - origin) * s, c[2]


def score(level, views, size):
    totals = np.zeros((*size, 3), "f")
    for im, start, center, cz in views:
        # At z the planar footprint scales about the camera's vertical projection.
        factor = 1 - level / cz
        pos = (start - center) * factor + center
        low = np.maximum(0, np.floor(pos).astype(int))
        w, h = (
            np.minimum(size[::-1], np.ceil(pos + np.array(im.shape[1::-1]) * factor).astype(int))
            - low
        )
        if min(w, h) <= 0:
            continue
        x, y = low
        A = np.array([[factor, 0, pos[0] - x], [0, factor, pos[1] - y]])
        totals[y : y + h, x : x + w] += cv2.warpAffine(im, A, (w, h))
    count, first, second = cv2.split(totals)
    valid = count > 1.8
    # Cross terms approximate local mean pairwise correlation.
    top = (first**2 - second) * valid
    bot = ((count - 1) * second) * valid
    top = cv2.boxFilter(top, -1, (7, 7))
    bot = cv2.boxFilter(bot, -1, (7, 7))
    return np.clip(top / (bot + 0.05), 0, 1)


def sparse_reference(X, rms, origin, size, s):
    good = X[(rms < 2.5) & (abs(X[:, 2]) < 0.38)]
    if len(good) < 12:
        raise ValueError("Insufficient reliable points for height reconstruction")
    tree = cKDTree((good[:, :2] - origin) * s)
    y, x = np.mgrid[: size[0], : size[1]]
    _, indices = tree.query(np.column_stack([x.ravel(), y.ravel()]), k=9, workers=4)
    prior = np.median(good[indices, 2], axis=1).reshape(size).astype("f")
    return cv2.GaussianBlur(prior, (0, 0), 4.0)


def sweep(root, step=10, workers=4):
    if step < 2 or step % 2:
        raise ValueError("The surface step must be a positive even integer")
    start = perf_counter()
    cv2.setNumThreads(1)
    with np.load(root / "tracks.npz") as data, np.load(root / "bundle.npz") as b:
        files = list(map(Path, data["files"]))
        shape = data["shape"]
        C, R, K, X, rms = [b[k] for k in ("C", "R", "K", "X", "rms")]
    origin, size, lo, hi = layout(C, R, K, shape, step)
    s = max(shape) / step
    prior = sparse_reference(X, rms, origin, size, s)
    low, high = np.percentile(X[(rms < 2.5) & (abs(X[:, 2]) < 0.38), 2], [0.1, 99.9])
    levels = np.arange(low - 0.019, high + 0.025, 1.8 / s, dtype="f")
    print(size, len(levels), "depth hypotheses", flush=True)

    def load(i):
        return rectified(files[i], C[i], R[i], K, shape, lo[i], hi[i], origin, s)

    with ThreadPoolExecutor(workers) as pool:
        views = list(pool.map(load, range(len(C))))
        volume = np.empty((len(levels), *size), "f")

        def evaluate(j):
            volume[j] = score(levels[j], views, size)

        list(pool.map(evaluate, range(len(levels))))
    # Penalize weak isolated peaks far from the sparse reconstruction.
    for level, layer in zip(levels, volume):
        layer -= 0.16 * np.minimum(np.abs(prior - level) / 0.07, 1)
    best = np.argmax(volume, axis=0)
    y, x = np.mgrid[: size[0], : size[1]]
    q = volume[best, y, x]
    a = volume[np.maximum(0, best - 1), y, x]
    b = volume[np.minimum(len(levels) - 1, best + 1), y, x]
    correction = 0.5 * (b - a) / np.maximum(2 * q - a - b, 1e-5)
    depth = levels[best] + np.clip(correction, -0.5, 0.5) * (levels[1] - levels[0])
    depth[q < 0.09] = prior[q < 0.09]
    depth = cv2.medianBlur(depth, 5)
    print("depth", np.percentile(depth, [0, 1, 50, 99, 100]), "seconds", perf_counter() - start)
    np.savez(root / "surface.npz", depth=depth, confidence=q, origin=origin, step=step, prior=prior)
    for name, arr in [("height", depth), ("sparse", prior)]:
        color = cv2.applyColorMap(
            np.clip((high - arr) / max(high - low, 1e-8) * 255, 0, 255).astype("uint8"),
            cv2.COLORMAP_TURBO,
        )
        color[q <= 0] = 0
        write_image(root / (name + ".png"), color)
    info = dict(seconds=perf_counter() - start, hypotheses=len(levels), step=step)
    (root / "sweep.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--step", type=int, default=10)
    sweep_args = parser.parse_args()
    sweep(sweep_args.run, sweep_args.step)
