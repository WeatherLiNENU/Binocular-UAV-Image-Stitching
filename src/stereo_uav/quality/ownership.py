"""Choose source images jointly by graph cuts on a downsampled output lattice."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import maxflow
import numpy as np

from ..visual_graph.features import write_image
from .matching import read
from .render import bounds, inverse_map, warp


@dataclass
class View:
    box: tuple
    image: np.ndarray
    cost: np.ndarray


def low_view(path, shape, H, D, box, step):
    y, x = box
    shift = np.array([[1 / step, 0, -x.start], [0, 1 / step, -y.start], [0, 0, 1.0]])
    xy = inverse_map(shift @ H, D / step, shape, (x.stop - x.start, y.stop - y.start))
    uv = abs((xy + 0.5) / shape[::-1] * 2 - 1)
    radius2 = (uv**2).sum(axis=2)
    # Avoid peripheral shadows and radial lens effects, even in sunlit scenes.
    cost = radius2 + 6 * np.maximum(0, radius2 - 1.0) ** 2
    cost[(uv.max(axis=2) > 0.993) | (radius2 > 1.72)] = np.inf
    im = read(
        path,
        cv2.IMREAD_REDUCED_COLOR_4
        if path.suffix.lower() in (".jpg", ".jpeg")
        else cv2.IMREAD_COLOR,
    )
    if max(im.shape[:2]) > 2 * max(x.stop - x.start, y.stop - y.start):
        im = cv2.resize(im, (x.stop - x.start, y.stop - y.start), interpolation=cv2.INTER_AREA)
    m = (xy + 0.5) * (np.array(im.shape[:2][::-1]) / shape[::-1]).astype("f") - 0.5
    image = cv2.remap(im, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return View(box, image, cost.astype("f"))


def expand(labels, energy, weight, k, cost):
    """Binary alpha-expansion move for a spatially weighted Potts objective."""
    valid = np.isfinite(cost)
    if not np.any(valid & (labels != k)):
        return
    # Source side keeps its label. Sink side takes k.
    graph = maxflow.Graph[float](cost.size, 2 * cost.size)
    nodes = graph.add_grid_nodes(cost.shape)
    unary = np.where(valid, cost, 0.0) - np.where(valid, energy, 0.0)
    for axis in (0, 1):
        a, b = (
            (slice(None, -1), slice(1, None))
            if axis == 0
            else ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))
        )
        w = 0.5 * (weight[a] + weight[b])
        w[(labels[a] < 0) | (labels[b] < 0)] = 0
        # Different old labels give binary costs (w,w,w,0).
        reward = 0.5 * w * (labels[a] != labels[b])
        unary[a] -= reward
        unary[b] -= reward
        cap = np.zeros(cost.shape, "f")
        cap[a] = w - reward
        structure = np.zeros((3, 3), int)
        structure[2 - axis, 1 + axis] = 1
        graph.add_grid_edges(nodes, weights=cap, structure=structure, symmetric=True)
    unary[~valid] = 1e6
    unary[labels == k] = -1e6
    graph.add_grid_tedges(nodes, np.maximum(unary, 0), np.maximum(-unary, 0))
    graph.maxflow()
    select = graph.get_grid_segments(nodes) & valid
    labels[select] = k
    energy[select] = cost[select]


def choose(views, size, strength):
    labels = np.full(size, -1, "i")
    energy = np.full(size, np.inf, "f")
    count = np.zeros(size, "f")
    avg = np.zeros((*size, 3), "f")
    second = np.zeros(size, "f")
    for k, v in enumerate(views):
        ix = v.box
        preferred = v.cost < energy[ix]
        labels[ix][preferred] = k
        energy[ix][preferred] = v.cost[preferred]
        valid = np.isfinite(v.cost)
        im = v.image.astype("f") * valid[:, :, None]
        avg[ix] += im
        second[ix] += (im**2).mean(axis=2)
        count[ix] += valid
    count = np.maximum(count, 1.0)
    avg /= count[..., None]
    sigma = np.sqrt(np.maximum(0, second / count - (avg**2).mean(axis=2)))
    # High inter-view disagreement is common at roofs, facades and moving objects.
    spread = cv2.GaussianBlur(sigma, (0, 0), 2.2)
    weight = strength * (4.0 + 0.035 * spread**2)
    for order in (range(len(views)), reversed(range(len(views)))):
        for k in order:
            v = views[k]
            expand(labels[v.box], energy[v.box], weight[v.box], k, v.cost)
    return labels


def preview(views, labels):
    image = np.zeros((*labels.shape, 3), "uint8")
    for k, v in enumerate(views):
        mask = labels[v.box] == k
        image[v.box][mask] = v.image[mask]
    return image


def prepare(source, step):
    report = json.loads((source / "report.json").read_text(encoding="utf8"))
    if len(report["components"]) != 1:
        raise ValueError("This renderer expects one connected flight")
    component = report["components"][0]
    files = list(map(Path, component["files"]))
    with np.load(source / "component_000/geometry.npz") as geom:
        shapes, H, F = geom["shapes"], geom["H"], geom["field"]
    c = component["canvas"]
    scale, origin = c["scale"], np.array(c["origin"])
    size = (c["height"], c["width"])
    low = tuple((d + step - 1) // step for d in size)
    lo, hi = bounds(H, shapes, F)
    V = np.array([[scale, 0, -origin[0] * scale], [0, scale, -origin[1] * scale], [0, 0, 1.0]])
    H = V @ H
    F = F * scale

    def load(k):
        a = np.maximum(0, np.floor((lo[k] - origin) * scale / step).astype(int) - 3)
        b = np.minimum(low[::-1], np.ceil((hi[k] - origin) * scale / step).astype(int) + 4)
        box = slice(a[1], b[1]), slice(a[0], b[0])
        return low_view(files[k], shapes[k], H[k], F[k], box, step)

    with ThreadPoolExecutor(4) as pool:
        views = list(pool.map(load, range(len(files))))
    return views, low, size, files, shapes, H, F


def compose(labels, size, files, shapes, H, field, step, dest):
    """Resample selected full-resolution regions only. Mix within a narrow seam."""
    accum = np.zeros((*size, 3), "f")
    norm = np.zeros(size, "f")
    used = []
    for k, path in enumerate(files):
        selected = (labels == k).astype("uint8")
        x, y, w, h = cv2.boundingRect(selected)
        if not w:
            continue
        used.append(k)
        x0, y0 = max(0, (x - 2) * step), max(0, (y - 2) * step)
        x1, y1 = min(size[1], (x + w + 2) * step), min(size[0], (y + h + 2) * step)
        shift = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
        image, valid = warp(path, shapes[k], shift @ H[k], field[k], (x1 - x0, y1 - y0))
        u, v = np.meshgrid(np.arange(x0, x1, dtype="f") / step, np.arange(y0, y1, dtype="f") / step)
        weights = cv2.remap(
            selected.astype("f"), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        weights = np.clip(2 * weights - 0.5, 0, 1)
        weights = cv2.GaussianBlur(weights, (7, 7), 1.1)
        weights[valid == 0] = 0
        roi = np.s_[y0:y1, x0:x1]
        norm[roi] += weights
        accum[roi] += weights[..., None] * image
    mask = (norm > 0.5).astype("uint8") * 255
    canvas = np.empty_like(accum, dtype="uint8")
    for start in range(0, size[0], 256):
        rows = slice(start, start + 256)
        a = accum[rows] / np.maximum(norm[rows, :, None], 1e-6)
        a[mask[rows] == 0] = 0
        canvas[rows] = np.clip(np.rint(a), 0, 255).astype("uint8")
    write_image(dest / "mosaic.png", canvas)
    write_image(dest / "mask.png", mask)
    ratio = min(1.0, 1600 / max(size))
    write_image(
        dest / "preview.jpg",
        cv2.resize(canvas, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA),
    )
    np.save(dest / "labels.npy", labels)
    return dict(used_indices=used, covered_pixels=cv2.countNonZero(mask))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=int, default=12)
    parser.add_argument("--strength", type=float, default=0.4)
    args = parser.parse_args()
    if args.step < 1 or not np.isfinite(args.strength) or args.strength <= 0:
        parser.error("Expected positive step and strength")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    start = time.perf_counter()
    views, low, size, files, shapes, H, F = prepare(args.source, args.step)
    labels = choose(views, low, args.strength)
    print(f"Selected {len(np.unique(labels[labels >= 0]))} views", flush=True)
    result = compose(labels, size, files, shapes, H, F, args.step, args.output)
    result.update(
        source=str(args.source.resolve()),
        step=args.step,
        strength=args.strength,
        height=size[0],
        width=size[1],
        seconds=time.perf_counter() - start,
    )
    (args.output / "render.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(f"Finished in {result['seconds']:.2f} seconds")


if __name__ == "__main__":
    main()
