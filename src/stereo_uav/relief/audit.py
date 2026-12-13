"""Compare raw color disagreement at actual selected label boundaries."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..quality.matching import read
from ..quality.mesh import basis
from ..quality.solve import project
from .bundle import rays
from .mosaic import scene
from .surface import project_grid


def interfaces(labels, step, subdivide=1):
    coords = []
    pairs = []
    for axis in range(2):
        nbr = np.roll(labels, -1, axis)
        valid = (labels >= 0) & (nbr >= 0) & (nbr != labels)
        if axis == 0:
            valid[-1] = False
        else:
            valid[:, -1] = False
        y, x = np.nonzero(valid)
        for offset in (np.arange(subdivide) + 0.5) / subdivide - 0.5:
            coords.append(
                np.column_stack(
                    [x + 0.5 * axis + offset * (1 - axis), y + 0.5 * (1 - axis) + offset * axis]
                )
                * step
            )
            pairs.append(np.column_stack([labels[valid], nbr[valid]]))
    return np.vstack(coords).astype("f"), np.vstack(pairs)


def old_coords(source, base):
    meta = json.loads((source / "report.json").read_text(encoding="utf8"))["components"][0]
    if meta["files"] != [str(f) for f in base[0]]:
        raise ValueError("Frame order mismatch")
    canvas = meta["canvas"]
    with np.load(source / "component_000/geometry.npz") as z:
        H, D, shapes = z["H"], z["field"], z["shapes"]
    labels = np.load(source / "optimized/labels.npy")
    step = json.loads((source / "optimized/render.json").read_text())["step"]
    subdivisions = max(1, round(step / canvas["scale"] * 2 / base[5]))
    uv, key = interfaces(labels, step, subdivisions)
    dst = uv / canvas["scale"] + np.array(canvas["origin"])
    ids = key.ravel()
    inverse = np.linalg.inv(H)
    dst = np.repeat(dst, 2, axis=0)
    points = project(inverse, ids, dst)
    for _ in range(10):
        offset = basis(shapes, ids, points, D.shape[1:3]) @ D.reshape(-1, 2)
        points = project(inverse, ids, dst - offset)
    return points.reshape(-1, 2, 2), key, step / canvas["scale"] / subdivisions


def heights(z, points):
    if not len(points):
        return np.empty(0, "f")
    return np.concatenate(
        [
            cv2.remap(
                z,
                chunk.astype("f").reshape(-1, 1, 2),
                None,
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            ).ravel()
            for chunk in np.array_split(points, 1 + len(points) // 30000)
        ]
    )


def coords(base, labels, pitch, flank=0):
    files, C, R, K, shape, step, z, origin = base
    subdivisions = max(1, round(pitch * 2 / step))
    uv, key = interfaces(labels, pitch, subdivisions)
    if flank:
        if subdivisions != 1:
            raise ValueError("Flank sampling requires fine labels")
        normal = np.isclose(uv / pitch % 1, 0.5)
        uv = np.vstack([uv - normal * flank, uv + normal * flank])
        key = np.tile(key, (2, 1))
        subdivisions = 2
    height = heights(z, uv / step)
    pos = origin + uv / max(shape)
    points = np.zeros((*key.shape, 2), "f")
    for k in np.unique(key):
        row, col = np.nonzero(key == k)
        x, y = pos[row].T
        points[row, col] = project_grid(x, y, height[row], C[k], R[k], K, shape)
    return points, key, pitch / subdivisions


def locations(base, points, key):
    """Locate seam samples in shared surface-grid coordinates for regional summaries."""
    _, C, R, K, shape, step, z, origin = base
    xy = (points.reshape(-1, 2) - (shape[::-1] - 1) / 2) / max(shape)
    c, b = rays(key.ravel(), xy, C, R, K)
    h = np.zeros(len(c))
    for _ in range(4):
        pos = (c[:, :2] + (h[:, None] - c[:, 2:]) * b - origin) * (max(shape) / step)
        h = heights(z, pos)
    return pos.reshape(-1, 2, 2).mean(1)


def summarize(change, step):
    if len(change) == 0:
        return dict(samples=0, grid_length=0.0)
    return dict(
        samples=len(change),
        grid_length=float(len(change) * step),
        mean=float(np.mean(change)),
        median=float(np.median(change)),
        p95=float(np.percentile(change, 95)),
        above30=float(np.mean(change > 30)),
    )


def audit(base, items, regions=None):
    traces = {}
    for name, (points, key, step) in items.items():
        traces[name] = np.empty((*key.shape, 3), "uint8")
    files, _, _, _, shape, *_ = base
    for k, path in enumerate(files):
        todo = [name for name, (_, key, _) in items.items() if (key == k).any()]
        if not todo:
            continue
        frame = read(
            path,
            cv2.IMREAD_REDUCED_COLOR_2
            if path.suffix.lower() in (".jpg", ".jpeg")
            else cv2.IMREAD_COLOR,
        )
        ratio = np.array(frame.shape[:2][::-1]) / shape[::-1]
        for name in todo:
            points, key, _ = items[name]
            which = key == k
            xy = ((points[which] + 0.5) * ratio - 0.5).astype("f")
            traces[name][which] = np.vstack(
                [
                    cv2.remap(
                        frame,
                        chunk.reshape(-1, 1, 2),
                        None,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    ).reshape(-1, 3)
                    for chunk in np.array_split(xy, 1 + len(xy) // 30000)
                ]
            )
    report = {}
    for name, colors in traces.items():
        change = np.abs(colors[:, 0].astype(float) - colors[:, 1]).mean(1)
        points, key, step = items[name]
        report[name] = summarize(change, step)
        if regions and len(key):
            x, y = locations(base, points, key).T
            report[name]["regions"] = {
                label: summarize(change[(x >= x0) & (x < x1) & (y >= y0) & (y < y1)], step)
                for label, (x0, y0, x1, y1) in regions.items()
            }
    return report


def compare(root, dest, reference=None, regions=None):
    model = scene(root)
    if (dest / "projection.npz").exists():
        with np.load(dest / "projection.npz") as projection:
            model = (*model[:6], projection["z"], model[7])
    cases = {
        "coarse": coords(model, np.load(dest / "coarse.npy"), model[5] * 2),
        "fine": coords(model, np.load(dest / "labels.npy"), model[5] / 2),
    }
    if reference:
        cases["previous"] = old_coords(reference, model)
    result = audit(model, cases, regions)
    (dest / "seams.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--regions", type=Path, help="JSON of [x0,y0,x1,y1] boxes in height.png")
    args = parser.parse_args()
    regions = json.loads(args.regions.read_text(encoding="utf8")) if args.regions else None
    result = compare(args.run, args.result, args.reference, regions)
    print(json.dumps(result, indent=2))
