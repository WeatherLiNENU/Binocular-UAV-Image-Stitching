"""Inverse mesh warp, overlap exposure balancing and narrow graph-cut seams."""

import cv2
import numpy as np

from ..visual_graph.features import write_image
from .matching import read


def bounds(H, shapes, field):
    corners = (shapes[:, None, ::-1] - 1) * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    q = corners @ H[:, :2, :2].transpose(0, 2, 1) + H[:, None, :2, 2]
    d = (corners * H[:, None, 2, :2]).sum(axis=2) + H[:, None, 2, 2]
    if np.any(d <= 1e-8) or not np.isfinite(q).all():
        raise ValueError("Projective pole or invalid transform")
    q /= d[..., None]
    return q.min(axis=1) + field.min((1, 2)), q.max(axis=1) + field.max((1, 2))


def inverse_map(H, field, shape, size):
    """Solve x = H^-1(y - D(x)) on an overscanned lattice, then interpolate."""
    w, h = size
    step = 4
    u, v = np.meshgrid(np.arange(-step, w + step, step), np.arange(-step, h + step, step))
    dst = np.stack((u, v), axis=-1).astype(np.float64)
    inv = np.linalg.inv(H)
    xy = cv2.perspectiveTransform(dst, inv)
    if np.any(field):
        rows, cols = field.shape[:2]
        last = np.array([cols - 1, rows - 1])
        factor = last / (np.asarray(shape)[::-1] - 1)
        for _ in range(7):
            z = np.clip(xy * factor, 0, last)
            ij = np.minimum(z.astype(int), last - 1)
            a, b = ij[..., 0], ij[..., 1]
            f = z - ij
            left, top = 1 - f[..., :1], 1 - f[..., 1:]
            delta = (field[b, a] * left + field[b, a + 1] * (1 - left)) * top
            delta += (field[b + 1, a] * left + field[b + 1, a + 1] * (1 - left)) * (1 - top)
            updated = cv2.perspectiveTransform(dst - delta, inv)
            change = np.max(abs(updated - xy))
            xy = updated
            if change < 0.02:
                break
    # Pixel-center resize alignment for a factor of four requires a half-step shift.
    # Sample the lattice at integer pixel centers with an explicit remap instead.
    axis = np.arange(max(w, h), dtype="f") / step + 1
    mx, my = np.meshgrid(axis[:w], axis[:h])
    return cv2.remap(xy.astype("f"), mx, my, cv2.INTER_LINEAR)


def warp(path, shape, H, field, size):
    xy = inverse_map(H, field, shape, size)
    mask = cv2.inRange(xy, (-0.5, -0.5), (float(shape[1]) - 0.5, float(shape[0]) - 0.5))
    image = read(path, cv2.IMREAD_COLOR)
    if tuple(image.shape[:2]) != tuple(shape):
        raise ValueError(f"Image changed after registration: {path}")
    # Pre-filter only for substantial minification.
    ratio = min(
        1.0,
        1.5
        * np.sqrt(
            abs(np.linalg.det(H)) / abs(H[2, :2] @ (np.array(shape[::-1]) / 2) + H[2, 2]) ** 3
        ),
    )
    if ratio < 0.9:
        target = np.maximum(1, np.rint(np.array(shape[::-1]) * ratio)).astype(int)
        image = cv2.resize(image, tuple(target), interpolation=cv2.INTER_AREA)
        xy = (xy + 0.5) * (target / np.array(shape[::-1])).astype("f") - 0.5
    return cv2.remap(image, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), mask


def balance(old, new, overlap, gain):
    """Low-frequency color offset, normalized by true overlap near boundaries."""
    h, w = overlap.shape
    ratio = min(1.0, 192 / max(h, w))
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    weight = cv2.resize(overlap, size, interpolation=cv2.INTER_AREA).astype("f") / 255
    original = cv2.resize(old, size, interpolation=cv2.INTER_AREA).astype("f")
    candidate = cv2.resize(new, size, interpolation=cv2.INTER_AREA).astype("f") * gain
    # Only use fully covered samples to avoid dark edge contamination.
    weight = (weight > 0.995).astype("f")
    diff = np.clip(original - candidate, -46, 46) * weight[..., None]
    sigma = max(1.0, max(size) * 0.035)
    norm = cv2.GaussianBlur(weight, (0, 0), sigma)
    shift = cv2.GaussianBlur(diff, (0, 0), sigma) / np.maximum(norm[..., None], 0.18)
    shift = cv2.resize(shift, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(new, gain, shift, 1.0, 0.0, dtype=cv2.CV_8U)


def highlights(old, new, overlap):
    """Prefer a darker observation only for broad, strong highlight disagreements."""
    h, w = overlap.shape
    ratio = min(1.0, 320 / max(h, w))
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    a, b = [
        cv2.cvtColor(cv2.resize(im, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(
            "f"
        )
        for im in (old, new)
    ]
    covered = cv2.resize(overlap, size, interpolation=cv2.INTER_AREA) == 255
    masks = []
    for bright, dark in [(a, b), (b, a)]:
        seed = ((bright > 172) & (bright - dark > 75) & covered).astype("uint8")
        dense = cv2.boxFilter(seed, cv2.CV_32F, (9, 9)) > 0.48
        if np.count_nonzero(dense) < 20:
            masks.append(None)
            continue
        region = cv2.dilate(dense.astype("uint8"), np.ones((29, 29), "uint8"))
        masks.append(cv2.resize(region, (w, h), interpolation=cv2.INTER_NEAREST) > 0)
    return masks


def merge(old, valid, new, mask, seam_pixels):
    overlap = valid & mask
    if cv2.countNonZero(overlap) < 64:
        cv2.copyTo(new, mask, old)
        valid |= mask
        return 1.0
    prefer_new, prefer_old = highlights(old, new, overlap)
    if prefer_new is None and not cv2.countNonZero(mask & ~valid):
        return 1.0
    # Use overlap medians of paired brightness ratios. Keep colors coupled.
    sample = overlap[::5, ::5] > 0
    a = cv2.cvtColor(old[::5, ::5], cv2.COLOR_BGR2GRAY)[sample].astype("f")
    b = cv2.cvtColor(new[::5, ::5], cv2.COLOR_BGR2GRAY)[sample].astype("f")
    ok = (a > 15) & (b > 15) & (a < 240) & (b < 240)
    gain = float(np.clip(np.median(a[ok] / b[ok]) ** 0.55, 0.84, 1.18)) if ok.sum() > 100 else 1.0
    new = balance(old, new, overlap, gain)
    ratio = min(1.0, np.sqrt(seam_pixels / valid.size))
    size = tuple(np.maximum(1, np.rint(np.array(valid.shape[::-1]) * ratio)).astype(int))
    imgs = [
        cv2.UMat(cv2.resize(x, size, interpolation=cv2.INTER_AREA).astype("f")) for x in (old, new)
    ]
    masks = [cv2.UMat(cv2.resize(x, size, interpolation=cv2.INTER_NEAREST)) for x in (valid, mask)]
    finder = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
    out = finder.find(imgs, [(0, 0), (0, 0)], masks)
    seam = (out if out is not None else masks)[1]
    seam = seam.get() if hasattr(seam, "get") else seam
    seam = cv2.resize(seam, valid.shape[::-1], interpolation=cv2.INTER_NEAREST)
    if prefer_new is not None:
        seam[prefer_new] = 255
    if prefer_old is not None:
        seam[prefer_old] = 0
    take = (seam | ~valid) & mask
    # Smooth only near seams so that high-frequency detail stays sharp.
    alpha = cv2.GaussianBlur(take, (9, 9), 1.6)
    alpha = (alpha & mask) | (mask & ~valid)
    mix = alpha.astype("f") / 255
    cv2.blendLinear(old, new, 1 - mix, mix, dst=old)
    valid |= mask
    return gain


def render(paths, shapes, H, field, output, megapixels=40, seam_pixels=120000, reverse=False):
    lo, hi = bounds(H, shapes, field)
    origin = lo.min(axis=0)
    extent = hi.max(axis=0) - origin + 1
    scale = min(1.0, np.sqrt(megapixels * 1e6 / np.prod(extent)), 30000 / max(extent))
    w, h = np.ceil(scale * extent).astype(int) + 2
    canvas = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    gains = [1.0] * len(paths)
    order = range(len(paths))
    for count, k in enumerate(reversed(order) if reverse else order, 1):
        path = paths[k]
        x0, y0 = np.maximum(0, np.floor((lo[k] - origin) * scale).astype(int) - 12)
        x1, y1 = np.minimum([w, h], np.ceil((hi[k] - origin) * scale).astype(int) + 14)
        view = np.array(
            [
                [scale, 0.0, -origin[0] * scale - x0],
                [0.0, scale, -origin[1] * scale - y0],
                [0.0, 0.0, 1.0],
            ]
        )
        image, valid = warp(path, shapes[k], view @ H[k], field[k] * scale, (x1 - x0, y1 - y0))
        gains[k] = merge(canvas[y0:y1, x0:x1], mask[y0:y1, x0:x1], image, valid, seam_pixels)
        if count % 20 == 0:
            print(f"Rendered {count}/{len(paths)}", flush=True)
    write_image(output / "mosaic.png", canvas)
    write_image(output / "mask.png", mask)
    ratio = min(1.0, 1600 / max(w, h))
    write_image(
        output / "preview.jpg",
        cv2.resize(canvas, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA),
    )
    return dict(
        scale=float(scale),
        origin=origin.tolist(),
        width=int(w),
        height=int(h),
        gains=gains,
        reverse=reverse,
        covered_pixels=cv2.countNonZero(mask),
    )
