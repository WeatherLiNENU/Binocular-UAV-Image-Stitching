"""Local virtual views for seams crossing multiple depth layers."""

import cv2
import numpy as np

from . import audit, mosaic
from .layers import agree, zero_plane
from .surface import project_grid


def cloud(sc, maps, i, j, pitch):
    """Cross-check depth in j, then project accepted samples onto a virtual view."""
    _, C, _, _, shape, step, terrain, origin = sc
    low, depth, conf = maps[i]
    s = max(shape) / pitch
    y, x = np.nonzero(conf >= 0.47)
    h = depth[y, x]
    zero = origin + (low + np.column_stack([x, y])) / s
    pts = C[i, :2] + (zero - C[i, :2]) * (1 - h[:, None] / C[i, 2])
    at = zero_plane(pts, h, C[j])
    start, other, quality = maps[j]
    u, v = np.rint((at - origin) * s - start).astype(int).T
    ok = (u >= 0) & (v >= 0) & (u < other.shape[1]) & (v < other.shape[0])
    u, v = u[ok], v[ok]
    keep = agree(h[ok], conf[y, x][ok], other[v, u], quality[v, u])
    P, h = pts[ok][keep], h[ok][keep]
    V = 0.5 * (C[i] + C[j])
    direction = (P - V[:2]) / (h[:, None] - V[2])
    g = np.zeros(len(h))
    for _ in range(4):
        dst = (V[:2] - origin + (g[:, None] - V[2]) * direction) * s
        g = audit.heights(terrain, dst * pitch / step)
    return dst, g - h


def bounds(points, size, margin):
    low = np.maximum(0, points.min(0) - margin)
    high = np.minimum(size[::-1], points.max(0) + margin + 1)
    return (slice(low[1], high[1]), slice(low[0], high[0])), low


def ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def distance(mask):
    return cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)


def field(sc, maps, pair, pts, labels, pitch):
    """Construct a common depth at the midpoint of the two camera centers."""
    i, j = pair
    _, C, _, _, shape, _, _, _ = sc
    s = max(shape) / pitch
    xy, dz = cloud(sc, maps, i, j, pitch)
    high = dz > 0.052
    if high.sum() < 50:
        return
    scale = s * np.linalg.norm(C[i] - C[j]) * np.percentile(dz[high], 97)
    extent = int(max(90, 6 * scale))
    box, low = bounds(pts, labels.shape, extent + 5)
    lab = labels[box]
    edge = np.zeros(lab.shape, "uint8")
    u, v = (pts - low).T
    edge[v, u] = 1
    ix, iy = np.rint(xy - low).astype(int).T
    ok = (ix >= 0) & (ix < lab.shape[1]) & (iy >= 0) & (iy < lab.shape[0])
    if not np.any(ok):
        return
    # Resolve collisions by retaining the frontmost supported surface.
    height = np.full(lab.shape, -1, "f")
    np.maximum.at(height, (iy[ok], ix[ok]), dz[ok])
    supported = height >= -0.02
    height = np.maximum(height, 0)
    active = (edge > 0) & (cv2.dilate(height, np.ones((13, 13), "uint8")) > 0.072)
    _, components, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(active.astype("uint8"), np.ones((11, 11), "uint8"))
    )
    active &= stats[components, 4] > 570
    if active.sum() < 20:
        return
    # Decay towards unchanged labels outside the overlap, including triple junctions.
    inside = (lab == i) | (lab == j)
    from_edge = distance(~active)
    from_other = distance(inside)
    _, near = cv2.distanceTransformWithLabels(
        (~supported).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    dense = height[supported][near - 1]
    # A small closing extends a roof across gaps in repetitive tile texture.
    dense = cv2.morphologyEx(dense, cv2.MORPH_CLOSE, np.ones((17, 17), "uint8"))
    # Fit a level roof across repeated tiles, keeping the shallower façade
    # and ground hypotheses at the sides of the structure.
    roof = np.percentile(dense[active], 72)

    def smooth(values, sigma, falloff, margin):
        alpha = ramp((extent - from_edge) / (extent * falloff)) * ramp(
            (from_other - 4) / (extent * margin)
        )
        delta = cv2.GaussianBlur(values * alpha, (0, 0), sigma)
        delta *= ramp((from_other - 3) / max(10, scale))
        delta[delta < 1e-6] = 0
        return delta

    choices = {"depth": smooth(dense, max(6, 0.40 * scale), 0.80, 0.50)}
    if roof >= 0.06:
        sigma = max(6, 0.40 * scale)
        r = int(np.ceil(sigma * 1.3))
        expanded = cv2.dilate(np.minimum(dense, roof), np.ones((2 * r + 1,) * 2, "uint8"))
        plateau = np.maximum(dense, expanded * ramp((expanded / roof - 0.6) / 0.25))
        flat = np.minimum(roof, 0.8 * plateau + 0.2 * dense)
        choices["roof"] = smooth(flat, sigma, 0.72, 0.39)
    return box, choices, active


def pair_coords(sc, pair, box, pitch, delta):
    """Reproject a common 3D sample into both sources, keeping the terrain at zero weight."""
    _, C, R, K, shape, step, ground, origin = sc
    y, x = box
    u, v = np.meshgrid(
        np.arange(x.start, x.stop, dtype="f") * pitch, np.arange(y.start, y.stop, dtype="f") * pitch
    )
    g = cv2.remap(ground, u / step, v / step, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    V = C[list(pair)].mean(0)
    t = delta / (g - V[2])
    X = origin[0] + u / max(shape)
    Y = origin[1] + v / max(shape)
    coords = []
    for k in pair:
        xy, cost = mosaic.sampled(sc, k, box, pitch)
        corrected = project_grid(
            X + (V[0] - X) * t, Y + (V[1] - Y) * t, g - delta, C[k], R[k], K, shape
        )
        coords.append((xy, corrected, np.isfinite(cost)))
    return coords


def pairs(labels, pitch, maps):
    uv, keys = audit.interfaces(labels, pitch)
    keys.sort(axis=1)
    for i, j in np.unique(keys, axis=0):
        if i not in maps or j not in maps:
            continue
        pts = np.floor(uv[(keys[:, 0] == i) & (keys[:, 1] == j)] / pitch).astype(int)
        if len(pts) >= 20:
            yield (int(i), int(j)), pts


def jacobian_limits(old, new, changed):
    """Check each corner of each bilinear cell, relative to the base projection."""

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    def edges(xy):
        dx, dy = np.diff(xy, axis=1), np.diff(xy, axis=0)
        for a in (dx[:-1], dx[1:]):
            for b in (dy[:, :-1], dy[:, 1:]):
                yield cross(a, b)

    check = cv2.dilate(changed.astype("uint8"), np.ones((3, 3), "uint8"))[:-1, :-1] > 0
    if not check.any():
        return 1.0, 1.0
    lo, hi = 1.0, 1.0
    for a, b in zip(edges(old), edges(new)):
        if (a[check] <= 0).any() or not np.isfinite(b[check]).all():
            return 0.0, np.inf
        ratio = b[check] / a[check]
        lo = min(lo, float(ratio.min()))
        hi = max(hi, float(ratio.max()))
    return lo, hi


def candidate(sc, pair, box, pitch, delta, active, lab):
    """Reject foldovers, unsupported pixels and changes that fail on a fixed seam band."""
    coords = pair_coords(sc, pair, box, pitch, delta)
    return check_maps(sc, pair, coords, delta > 0, active, lab)


def check_maps(sc, pair, coords, use, active, lab):
    """Apply the same safety tests and local cut to any proposed pair of maps."""
    files, _, _, _, shape, *_ = sc
    i, j = pair
    lo, hi = 1.0, 1.0
    for k, (before, after, valid) in zip(pair, coords):
        needed = cv2.dilate((lab == k).astype("uint8"), np.ones((19, 19), "uint8")) > 0
        invalid = ((after < 1) | (after > shape[::-1] - 2)).any(2) | ~np.isfinite(after).all(2)
        if np.any(invalid & use & needed):
            return {"reason": "bounds"}, None
        a, b = jacobian_limits(before, after, use & needed)
        lo, hi = min(lo, a), max(hi, b)
    if not np.isfinite(hi):
        return {"reason": "fold"}, None
    stats = dict(min_jacobian=lo, max_jacobian=hi, sites=int(active.sum()))
    if lo < 0.48 or hi > 1.65:
        return dict(stats, reason="distortion"), None
    band = cv2.dilate(active.astype("uint8"), np.ones((9, 9), "uint8")).astype(bool)
    band &= coords[0][2] & coords[1][2]
    if band.sum() < 50:
        return dict(stats, reason="support"), None
    colors = []
    for k, (before, after, _) in zip(pair, coords):
        colors.append(mosaic.edge_samples(files[k], np.vstack((before, after)), shape))
    u, v = [np.split(c, 2) for c in colors]
    for name, a, b in zip(("before", "after"), u, v):
        diff = np.abs(a[band].astype("f") - b[band]).mean(axis=-1)
        stats[name] = float(np.minimum(diff, 80).mean())
    if stats["after"] >= 0.90 * stats["before"]:
        return dict(stats, reason="appearance"), None
    valid = coords[0][2] & coords[1][2] & ((lab == i) | (lab == j))
    # Fix all labels outside the affected strip, including triple junctions.
    valid &= cv2.dilate(active.astype("uint8"), np.ones((35, 35), "uint8")) > 0
    changed = mosaic.boundary_cut(u[1], v[1], (lab == j).astype("uint8"), coords[1][2], valid, 7)
    lab[valid] = np.where(changed[valid], j, i)
    return dict(stats, reason="accepted"), [b - a for a, b, _ in coords]


def plan(sc, maps, initial, pitch, observations=None):
    labels = initial.copy()
    occupied = np.zeros(labels.shape, bool)
    patches = {}
    decisions = []
    for pair, pts in pairs(initial, pitch, maps):
        f = field(sc, maps, pair, pts, initial, pitch)
        if f is None:
            continue
        box, choices, active = f
        if observations is not None:
            from .structure import propose

            record, solution = propose(
                sc,
                pair,
                box,
                pitch,
                active,
                labels[box],
                observations,
                occupied[box],
                choices["depth"],
            )
            decisions.append(dict(pair=pair, **record))
            if solution is not None:
                trial, offsets, use, updated = solution
                observations = (*observations[:2], updated)
                labels[box] = trial
                occupied[box] |= use
                for k, d in zip(pair, offsets):
                    patches.setdefault(k, []).append((box, d))
            continue
        record = dict(pair=pair, selected="terrain", candidates={})
        decisions.append(record)
        best = np.inf
        for name, delta in choices.items():
            if (occupied[box] & (delta > 0)).any():
                record["candidates"][name] = {"reason": "overlap"}
                continue
            trial = labels[box].copy()
            stats, change = candidate(sc, pair, box, pitch, delta, active, trial)
            record["candidates"][name] = stats
            if change is None:
                continue
            distortion = max(np.log(stats["max_jacobian"]), -np.log(stats["min_jacobian"]))
            cost = stats["after"] / stats["before"] + 0.5 * distortion
            stats["cost"] = float(cost)
            if cost < best:
                best, winner, offsets = cost, trial, change
                record["selected"] = name
        if not np.isfinite(best):
            continue
        labels[box] = winner
        chosen = choices[record["selected"]] > 0
        occupied[box] |= chosen
        for k, d in zip(pair, offsets):
            d[~chosen] = 0
            patches.setdefault(k, []).append((box, d))
    return labels, patches, decisions
