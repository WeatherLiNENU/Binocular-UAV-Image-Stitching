"""Compare a layered run and a joint run on identical canvas observations and lines."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from stereo_uav.quality.matching import read
from stereo_uav.relief import layer_check, layer_warp, layered, layers, mosaic, structure


def summary(values):
    return dict(
        count=len(values),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        worst=float(np.max(values)),
    )


def compare(points):
    distances = [np.linalg.norm(u[:, 0] - u[:, 1], axis=1) for u in points]
    moved = np.maximum.reduce([np.linalg.norm(u - points[0], axis=2).max(1) for u in points[1:]])
    result = {}
    for name, mask in (("all", np.ones(len(moved), bool)), ("union", moved > 1)):
        if not np.any(mask):
            continue
        a, b, c = [d[mask] for d in distances]
        result[name] = dict(
            adaptive=summary(a),
            layered=summary(b),
            joint=summary(c),
            improved1=int((c < b - 1).sum()),
            worse1=int((c > b + 1).sum()),
        )
    return result


def deviation(points):
    """Maximum normal distance from the line through the deformed endpoints."""
    chord = points[:, -1] - points[:, 0]
    normal = chord[:, ::-1] * [-1, 1] / np.linalg.norm(chord, axis=1)[:, None]
    return np.abs(((points - points[:, :1]) * normal[:, None]).sum(2)).max(1)


def straightness(sc, pitch, pair, box, active, labels, variants):
    # Detect at 3 samples per fine cell instead of 2, sample 17 points instead of 9.
    # Freeze the selection in the base view, even when the graph cut changes.
    spacing = max(6, round(0.026 * max(sc[4]) / pitch))
    low = np.array([box[1].start, box[0].start])
    near = layer_warp.distance(~active)
    values = []
    for k in pair:
        coords, cost = mosaic.sampled(sc, k, box, pitch)
        lines = structure.lines(sc[0][k], sc[4], coords, np.isfinite(cost), 3, spacing)
        t = np.linspace(0, 1, 17)[None, :, None]
        pts = lines[:, :1] * (1 - t) + lines[:, 1:] * t
        x, y = np.rint(pts).astype(int).transpose(2, 0, 1)
        keep = (near[y, x].min(1) < 3 * spacing) & ((labels[box][y, x] == k).mean(1) >= 0.5)
        if not np.any(keep):
            continue
        uv = pts[keep].reshape(-1, 2) + low
        key = np.full((len(uv), 1), k)
        source = layer_check.sample_grid(sc, uv, key, pitch, {})[:, 0]
        errors = []
        for patches in variants:
            mapped = layer_check.invert(sc, pitch, key, uv, source, patches)
            errors.append(deviation(mapped.reshape(-1, 17, 2)))
        values.append(np.column_stack(errors))
    return np.vstack(values) if values else np.empty((0, 2))


def check(previous, current):
    cv2.setNumThreads(1)
    dirs = [run / "mosaic" for run in (previous, current)]
    meta = [json.loads((d / "render.json").read_text()) for d in dirs]
    base = Path(meta[0]["base"])
    if meta[0].get("joint") or not meta[1].get("joint"):
        raise ValueError("Expected layered result first and joint result second")
    if any(
        meta[0][k] != meta[1][k] for k in ("base", "source", "pitch", "origin", "width", "height")
    ):
        raise ValueError("Need two renders of the same adaptive mosaic")
    root, sc, pitch = layered.load(base)
    labels = np.load(base / "labels.npy")
    variants = [layer_check.offsets(d) for d in dirs]
    pairs = sorted(
        {tuple(v["pair"]) for m in meta for v in m["decisions"] if v["selected"] != "terrain"}
    )
    a, b = [read(d / "mask.png", cv2.IMREAD_GRAYSCALE) for d in dirs]
    report = dict(lost=int((a > b).sum()), gained=int((a < b).sum()), covered=int((b > 0).sum()))
    del a, b
    shared = list(layer_check.correspondences(root, sc, pitch, pairs, [{}, *variants]))
    report["canvas"] = {f"{p}-{q}": compare(pts) for (p, q), pts in shared}
    if shared:
        grouped = zip(*(points for _, points in shared))
        report["canvas"]["pooled"] = compare([np.vstack(v) for v in grouped])
    maps = layers.read_maps(current / "layers")
    curves = {}
    for pair, pts in layer_warp.pairs(labels, pitch, maps):
        if pair not in pairs:
            continue
        field = layer_warp.field(sc, maps, pair, pts, labels, pitch)
        if field is None:
            raise ValueError(f"Cannot reconstruct seam region for {pair}")
        box, _, active = field
        errors = straightness(sc, pitch, pair, box, active, labels, variants)
        if len(errors):
            curves["%s-%s" % pair] = errors
    if curves:
        curves["pooled"] = np.vstack(list(curves.values()))
    report["lines"] = {
        key: dict(layered=summary(v[:, 0]), joint=summary(v[:, 1])) for key, v in curves.items()
    }
    for key, directory, offsets in zip(("layered", "joint"), dirs, variants):
        current_labels = np.load(directory / "labels.npy")
        data = layer_check.seams(sc, labels, current_labels, pitch, offsets, pairs)
        report[key] = {k: v for k, v in data.items() if k.startswith("new")}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layered", type=Path)
    parser.add_argument("joint", type=Path)
    args = parser.parse_args()
    report = check(args.layered, args.joint)
    dest = args.joint / "structure.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(dest)
