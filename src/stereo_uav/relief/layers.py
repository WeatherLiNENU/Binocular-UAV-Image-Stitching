"""Image-space depth hypotheses for tall structures in near-nadir flights."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .surface import layout, rectified


def structures(z, depth, confidence, scale):
    """Detect connected elevated surfaces in world space. No region annotations."""
    good = (z - depth > 0.065) & (confidence > 0.2)
    r = max(1, round(0.01 * scale))
    mask = cv2.morphologyEx(
        good.astype("uint8"), cv2.MORPH_CLOSE, np.ones((2 * r + 1,) * 2, "uint8")
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    large = stats[:, 4] > 0.004 * scale**2
    large[0] = False
    return large[labels] & good


def zero_plane(xy, z, cam):
    """Coordinates of a 3D sample on the z=0 rectification of cam."""
    return cam[:2] + (xy - cam[:2]) / (1 - np.asarray(z)[..., None] / cam[2])


def transfer(start, source, other, level):
    """Map source patch pixels to a second rectification through one height layer."""
    _, _, c, cz = source
    _, offset, b, bz = other
    ratio = (1 - level / cz) / (1 - level / bz)
    shift = b - offset + (c - b) / (1 - level / bz) + ratio * (start - c)
    return np.array([[ratio, 0, shift[0]], [0, ratio, shift[1]]])


def winner(stack, levels):
    """Refine the strongest peak and compare to the best distinct layer."""
    j = np.argmax(stack, axis=0)
    y, x = np.indices(j.shape)
    top = stack[j, y, x]
    left = stack[np.maximum(j - 1, 0), y, x]
    right = stack[np.minimum(j + 1, len(stack) - 1), y, x]
    step = levels[1] - levels[0]
    delta = 0.5 * (right - left) / np.maximum(2 * top - left - right, 1e-5)
    height = levels[j] + np.clip(delta, -0.5, 0.5) * step
    runner = np.zeros_like(top)
    for k, layer in enumerate(stack):
        np.maximum(runner, layer, out=runner, where=abs(k - j) * step > 0.016)
    return height, top, top - runner


def sweep_view(k, views, neighbors, bounds, levels):
    """Require corroboration in two views. Another camera may be occluded."""
    source = views[k]
    a, offset, _, _ = source
    low, high = bounds
    x, y = low - offset
    w, h = high - low
    signal = np.ascontiguousarray(a[y : y + h, x : x + w])
    size = (9, 9)

    def box(image):
        return cv2.boxFilter(image, -1, size)

    power = box(signal**2) + 0.025
    volume = np.empty((len(levels), h, w), "f")
    for j, level in enumerate(levels):
        first = np.zeros_like(signal)
        second = np.zeros_like(signal)
        for other in neighbors:
            view = views[other]
            patch = cv2.warpAffine(
                view[0],
                transfer(low, source, view, level),
                (w, h),
                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
            )
            score = 2 * box(signal * patch) / (power + box(patch**2))
            second = np.maximum(second, np.minimum(first, score))
            first = np.maximum(first, score)
        volume[j] = 0.4 * first + 0.6 * second
    height, peak, margin = winner(volume, levels)
    central = cv2.medianBlur(height, 5)
    conf = np.minimum(peak, 0.38 + margin)
    conf[(abs(central - height) > 0.009) | (height <= levels[0]) | (height >= levels[-1])] = 0
    return low, central, conf


def estimate(sc, depth, confidence, pitch, dest):
    files, C, R, K, shape, step, z, origin = sc
    scale = max(shape) / pitch
    high = structures(z, depth, confidence, max(shape) / step)
    yy, xx = np.nonzero(high)
    if not len(xx):
        return []
    xy = origin + np.column_stack([xx, yy]) * step / max(shape)
    heights = depth[high]
    _, _, lo, hi = layout(C, R, K, shape, pitch)
    bounds = {}
    pad = round(0.035 * scale)
    for k, cam in enumerate(C):
        points = zero_plane(xy, heights, cam)
        inside = ((points > lo[k]) & (points < hi[k])).all(axis=1)
        if inside.sum() < 0.0015 * (max(shape) / step) ** 2:
            continue
        pts = (points[inside] - origin) * scale
        low = np.maximum(np.floor((lo[k] - origin) * scale), np.floor(pts.min(0)) - pad)
        top = np.minimum(np.ceil((hi[k] - origin) * scale), np.ceil(pts.max(0)) + pad)
        bounds[k] = low.astype(int), top.astype(int)
    if len(bounds) < 3:
        return []

    def prepare(k):
        im, start, c, cz = rectified(files[k], C[k], R[k], K, shape, lo[k], hi[k], origin, scale)
        return np.ascontiguousarray(im[:, :, 1]), start, c, cz

    levels = np.arange(
        max(C[:, 2].max() + 0.10, np.percentile(heights, 0.1) - 0.025),
        np.percentile(z[high], 99.9) + 0.025,
        0.0025,
        dtype="f",
    )
    if len(levels) < 3:
        return []
    keys = list(bounds)
    with ThreadPoolExecutor(3) as pool:
        views = dict(zip(keys, pool.map(prepare, keys)))

        def run(k):
            neighbors = sorted(
                (i for i in keys if i != k), key=lambda i: np.linalg.norm(C[i] - C[k])
            )[:4]
            low, height, conf = sweep_view(k, views, neighbors, bounds[k], levels)
            np.savez(dest / f"view_{k}.npz", low=low, height=height, conf=conf)
            print("camera", k, height.shape, round(float((conf >= 0.47).mean()), 3), flush=True)

        list(pool.map(run, keys))
    return keys


def read_maps(dest):
    result = {}
    for name in sorted(Path(dest).glob("view_*.npz")):
        with np.load(name) as a:
            result[int(name.stem.split("_")[1])] = a["low"], a["height"], a["conf"]
    return result


def sample(model, pos):
    low, h, confidence = model
    x, y = np.rint(pos - low).astype(int).T
    ok = (x >= 0) & (x < h.shape[1]) & (y >= 0) & (y < h.shape[0])
    height = np.zeros(len(x), "f")
    quality = np.zeros(len(x), "f")
    height[ok] = h[y[ok], x[ok]]
    quality[ok] = confidence[y[ok], x[ok]]
    return height, quality


def agree(z1, q1, z2, q2):
    """Reject occluded or ambiguous rays instead of averaging across a depth jump."""
    return (q1 >= 0.47) & (q2 >= 0.47) & (abs(z1 - z2) < 0.008)
