"""Separate depth transfer diagnostics from the geometry actually used at seams."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..quality.matching import read
from . import audit, bundle, evaluate, layered, layers
from .surface import project_grid


def hypotheses(sc, maps, obs, pitch, minimum=1):
    """Project source-ray hypotheses. No target track pixel participates in its prediction."""
    _, C, R, K, shape, step, z, origin = sc
    i, t, xy = obs
    L = max(shape)
    centers, b = bundle.rays(i, xy, C, R, K)
    a = centers[:, :2] - centers[:, 2:] * b
    h0 = np.zeros(len(i))
    for _ in range(5):
        h0 = audit.heights(z, (a + h0[:, None] * b - origin) * (L / step))
    height = np.zeros(len(i))
    used = np.zeros(len(i), bool)
    for k, model in maps.items():
        sel = i == k
        if not np.any(sel):
            continue
        h, q = layers.sample(model, (a[sel] - origin) * (L / pitch))
        pts = a[sel] + h[:, None] * b[sel]
        votes = np.zeros(len(h), int)
        for j, other in maps.items():
            if j == k:
                continue
            zero = layers.zero_plane(pts, h, C[j])
            z2, q2 = layers.sample(other, (zero - origin) * (L / pitch))
            votes += layers.agree(h, q, z2, q2)
        ok = (h0[sel] - h > 0.052) & (votes >= minimum)
        height[sel] = np.where(ok, h, 0)
        used[sel] = ok
    # Subtract the target observation before combining source heights and rays.
    n = np.bincount(t, weights=used)[t] - used
    h = (np.bincount(t, weights=height)[t] - height) / np.maximum(n, 1)
    pos = evaluate.rest(t, a) + h[:, None] * evaluate.rest(t, b)
    cam = (R[i] @ (np.column_stack((pos, h)) - centers)[:, :, None])[:, :, 0]
    valid = (n > 0) & (cam[:, 2] > 0.05)
    baseline = evaluate.terrain_prediction(obs, C, R, K, z, origin, L / step)
    pred = baseline.copy()
    pred[valid] = bundle.distort(cam[valid, :2] / cam[valid, 2:], K)
    return baseline, pred, valid


def geometry(root, sc, maps, pitch, regions):
    with np.load(root / "tracks.npz") as data:
        obs = bundle.observations(data, True)
    _, C, R, K, shape, step, _, origin = sc
    L = max(shape)
    before, after, applied = hypotheses(sc, maps, obs, pitch)
    old, new = [np.linalg.norm(pred - obs[2], axis=1) * L for pred in (before, after)]
    P = evaluate.predict(obs, C, R, K)[1]
    x, y = ((P[:, :2] - origin) * (L / step)).T
    groups = {k: (x >= a) & (x < c) & (y >= b) & (y < d) for k, (a, b, c, d) in regions.items()}
    groups["elevated"] = (P[:, 2] < -0.11) & (P[:, 2] > -0.30)
    groups["all"] = np.ones(len(new), bool)
    result = {}
    for name, g in groups.items():
        if g.any():
            result[name] = dict(
                tracks=int(np.unique(obs[1][g]).size),
                active=int(applied[g].sum()),
                old=evaluate.summary(old[g]),
                new=evaluate.summary(new[g]),
                saved20=int((g & (old > 20) & (new <= 20)).sum()),
                added20=int((g & (old <= 20) & (new > 20)).sum()),
            )
    return result


def offsets(dest):
    patches = {}
    with np.load(dest / "offsets.npz") as data:
        for name in data.files:
            k, y, x = map(int, name.split("_")[:3])
            patches.setdefault(k, []).append((x, y, data[name]))
    return patches


def sample_grid(sc, uv, key, pitch, patches):
    """Bilinearly interpolate the actual fine-grid camera maps, including local shifts."""
    _, C, R, K, shape, step, z, origin = sc
    points = np.zeros((*key.shape, 2), "f")
    base = np.floor(uv).astype(int)
    frac = uv - base
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        node = base + [dx, dy]
        w = np.prod(np.where([dx, dy], frac, 1 - frac), axis=1)
        height = audit.heights(z, node * pitch / step)
        pos = origin + node.astype("f") * pitch / max(shape)
        for k in np.unique(key):
            rows, cols = np.nonzero(key == k)
            xy = project_grid(*pos[rows].T, height[rows], C[k], R[k], K, shape)
            for left, top, patch in patches.get(k, []):
                x, y = (node[rows] - [left, top]).T
                inside = (x >= 0) & (y >= 0) & (x < patch.shape[1]) & (y < patch.shape[0])
                xy[inside] += patch[y[inside], x[inside]]
            points[rows, cols] += xy * w[rows, None]
    return points


def seams(sc, prev, current, pitch, patches, accepted):
    cases = {}
    for name, labels, deform in (
        ("previous", prev, {}),
        ("fixed", prev, patches),
        ("new", current, patches),
    ):
        uv, key = audit.interfaces(labels, 1)
        near = np.zeros(len(key), bool)
        for pair in accepted:
            near |= np.all(np.sort(key, axis=1) == pair, axis=1)
        for postfix, amount in (("", 0), ("_flanks", 1 / 3)):
            normal = np.isclose(uv % 1, 0.5)
            loc = np.vstack((uv - amount * normal, uv + amount * normal)) if amount else uv
            ids = np.tile(key, (2, 1)) if amount else key
            sel = np.tile(near, 2) if amount else near
            pts = sample_grid(sc, loc, ids, pitch, deform)
            spacing = pitch / (2 if amount else 1)
            cases[name + postfix] = (pts, ids, spacing)
            if sel.any():
                cases[name + postfix + "_pairs"] = (pts[sel], ids[sel], spacing)
    return audit.audit(sc, cases)


def invert(sc, pitch, keys, initial, measured, deform):
    uv = initial.copy()

    def project(p):
        return sample_grid(sc, p, keys, pitch, deform)[:, 0].astype(float)

    for _ in range(12):
        at = project(uv)
        if np.max(abs(at - measured)) < 0.005:
            break
        jac = np.stack([project(uv + d) - at for d in np.eye(2) * 0.1], axis=2) * 10
        uv += np.linalg.solve(jac, (measured - at)[..., None])[..., 0]
    residual = np.linalg.norm(project(uv) - measured, axis=1)
    if not np.isfinite(residual).all() or np.max(residual) > 0.05:
        raise RuntimeError("Unresolved canvas inverse in matched tracks")
    return uv * pitch


def correspondences(root, sc, pitch, accepted, variants):
    """Invert the same held-out observations in each version of the renderer."""
    _, C, R, K, shape, step, z, origin = sc
    with np.load(root / "tracks.npz") as data:
        i, t, xy = bundle.observations(data, True)
    L = max(shape)
    for p, q in accepted:
        left, right = np.flatnonzero(i == p), np.flatnonzero(i == q)
        tracks, a, b = np.intersect1d(t[left], t[right], return_indices=True)
        if not len(tracks):
            continue
        ix = np.column_stack([left[a], right[b]]).ravel()
        keys = i[ix, None]
        c, slope = bundle.rays(i[ix], xy[ix], C, R, K)
        measured = xy[ix] * L + (shape[::-1] - 1) * 0.5
        h = np.zeros(len(c))
        for _ in range(6):
            initial = (c[:, :2] + slope * (h[:, None] - c[:, 2:]) - origin) * (L / pitch)
            h = audit.heights(z, initial * pitch / step)

        yield (
            (p, q),
            [
                invert(sc, pitch, keys, initial, measured, patch).reshape(-1, 2, 2)
                for patch in variants
            ],
        )


def canvas_errors(root, sc, pitch, patches, accepted):
    """Invert both camera maps on shared test tracks. Use no depth predictions."""
    out = {}
    for (p, q), (old, new) in correspondences(root, sc, pitch, accepted, [{}, patches]):
        e0, e1 = [np.linalg.norm(u[:, 0] - u[:, 1], axis=1) for u in (old, new)]
        moved = np.linalg.norm(old - new, axis=2).max(1) > 1
        stats = {}
        for name, sel in (("all", np.ones(len(old), bool)), ("moved", moved)):
            if np.any(sel):
                stats[name] = dict(
                    old=evaluate.summary(e0[sel]),
                    new=evaluate.summary(e1[sel]),
                    improved1=int((e1[sel] < e0[sel] - 1).sum()),
                    worse1=int((e1[sel] > e0[sel] + 1).sum()),
                )
        out[f"{p}-{q}"] = stats
    return out


def check(output, regions):
    dest = output / "mosaic"
    meta = json.loads((dest / "render.json").read_text())
    base = Path(meta["base"])
    root, sc, pitch = layered.load(base)
    before = json.loads((base / "render.json").read_text())
    if any(meta[k] != before[k] for k in ("origin", "width", "height", "pitch")):
        raise ValueError("Mismatched canvas")
    a = read(base / "mask.png", cv2.IMREAD_GRAYSCALE)
    b = read(dest / "mask.png", cv2.IMREAD_GRAYSCALE)
    report = dict(
        lost=int((a > b).sum()), gained=int((a < b).sum()), covered=int(np.count_nonzero(b))
    )
    del a, b
    report["depth_prediction"] = geometry(
        root, sc, layers.read_maps(output / "layers"), pitch, regions
    )
    accepted = [v["pair"] for v in meta["decisions"] if v["selected"] != "terrain"]
    old = np.load(base / "labels.npy")
    new = np.load(dest / "labels.npy")
    report["changed_labels"] = int((new != old).sum())
    patches = offsets(dest)
    report["canvas"] = canvas_errors(root, sc, pitch, patches, accepted)
    report["seams"] = seams(sc, old, new, pitch, patches, accepted)
    (output / "comparison.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--regions", type=Path)
    args = parser.parse_args()
    regions = json.loads(args.regions.read_text(encoding="utf8")) if args.regions else {}
    print(json.dumps(check(args.output, regions), indent=2))
