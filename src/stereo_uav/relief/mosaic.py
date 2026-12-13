"""Compose an unreferenced, terrain-compensated mosaic from an adjusted flight."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import maxflow
import numpy as np

from ..quality.matching import read
from ..quality.ownership import View
from ..visual_graph.features import write_image
from .seams import select
from .surface import layout, project_grid
from .terrain import terrain


def scene(root):
    with (
        np.load(root / "tracks.npz") as data,
        np.load(root / "bundle.npz") as b,
        np.load(root / "surface.npz") as s,
    ):
        files = list(map(Path, data["files"]))
        C, R, K = b["C"], b["R"], b["K"]
        shape = data["shape"]
        step = int(s["step"])
        z = terrain(s["depth"], s["confidence"], max(4, round(max(shape) / step * 0.045)))
        origin = s["origin"]
    return files, C, R, K, shape, step, z, origin


def sampled(scene, k, box, pitch):
    files, C, R, K, shape, step, z, origin = scene
    y, x = box
    u = np.arange(x.start, x.stop, dtype="f") * pitch
    v = np.arange(y.start, y.stop, dtype="f") * pitch
    mx, my = np.meshgrid(u / step, v / step)
    h = cv2.remap(z, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    L = max(shape)
    pos = origin[0] + u / L
    row = origin[1] + v[:, None] / L
    coords = project_grid(pos, row, h, C[k], R[k], K, shape)
    norm = abs((coords + 0.5) / shape[::-1] * 2 - 1)
    r2 = (norm**2).sum(axis=2)
    # Never use the outer branch of the radial polynomial far outside the sensor.
    distance2 = (pos - C[k, 0]) ** 2 + (row - C[k, 1]) ** 2
    cost = r2 + 6 * np.maximum(0, r2 - 1.0) ** 2
    invalid = (norm.max(axis=2) > 0.990) | (r2 > 1.70) | (distance2 > (h - C[k, 2]) ** 2)
    cost[invalid] = np.inf
    return coords, cost.astype("f")


def thumbnail(path, coords, pitch, shape):
    mode = (
        cv2.IMREAD_REDUCED_COLOR_4 if path.suffix.lower() in (".jpg", ".jpeg") else cv2.IMREAD_COLOR
    )
    im = read(path, mode)
    scale = (np.array(im.shape[:2][::-1]) / shape[::-1]).astype("f")
    ratio = pitch * scale.mean()
    if ratio > 1.2:
        im = cv2.GaussianBlur(im, (0, 0), ratio * 0.34)
    return cv2.remap(
        im, (coords + 0.5) * scale - 0.5, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def prefer_single_view(views, scene, depth, confidence, protect=False):
    """Keep the core of each tall, elongated structure in one perspective."""
    _, C, _, _, shape, step, z, origin = scene
    s = max(shape) / step
    raised = ((z - depth > 0.115) & (confidence > 0.07)).astype("uint8")
    width = 2 * round(0.013 * s) + 1
    raised = cv2.morphologyEx(raised, cv2.MORPH_CLOSE, np.ones((width, width), np.uint8))
    _, pieces, stats, centers = cv2.connectedComponentsWithStats(raised)
    anchors = []
    for label in np.flatnonzero(stats[:, 4] > 0.02 * s * s):
        if not label:
            continue
        mask = pieces == label
        y, x = np.nonzero(mask)
        values, vectors = np.linalg.eigh(np.cov([x, y]))
        if np.sqrt(values[-1]) < 0.18 * s or values[-1] < 6 * values[0]:
            continue
        center = origin + centers[label] / s
        # Project the elevated component through its nearest camera back
        # onto the terrain. This footprint supplies a preference, not a warp.
        k = int(np.argmin(np.linalg.norm(C[:, :2] - center, axis=1)))
        h = float(np.median(depth[mask]))
        yy, xx = np.mgrid[: z.shape[0] : 2, : z.shape[1] : 2]
        points = origin + np.dstack([xx, yy]) / s
        pos = C[k, :2] + (points - C[k, :2]) * (h - C[k, 2]) / (z[::2, ::2, None] - C[k, 2])
        src = ((pos - origin) * s).astype("f")
        hint = cv2.remap(mask.astype("uint8"), src, None, cv2.INTER_NEAREST)
        radius = max(1, round(s * 0.011))
        hint = cv2.dilate(hint, np.ones((2 * radius + 1,) * 2, np.uint8))
        hint = cv2.GaussianBlur(hint.astype("f"), (0, 0), radius)
        along = (points - center) @ vectors[:, -1]
        if protect:
            # Limit perspective changes when the anchor cannot cover the whole roof.
            # Project the same roof point onto the ground from every camera.
            ground = float(np.median(z[mask]))
            footprint = center + (ground - h) * (center - C[:, :2]) / np.maximum(h - C[:, 2:], 0.05)
            shift = np.linalg.norm(footprint - footprint[k], axis=1)
            radius = max(1, round(0.021 * s))
            fringe = cv2.dilate(hint, np.ones((2 * radius + 1,) * 2, np.uint8))
            for i, v in enumerate(views):
                if shift[i] < 0.04:
                    v.cost -= 2 * fringe[v.box]
        hint *= np.exp(-((along / (0.25 if protect else 0.227)) ** 4))
        for i, v in enumerate(views):
            weight = 2.0 if protect else 1.5
            v.cost -= weight * hint[v.box] * np.exp(-np.sum((C[i, :2] - C[k, :2]) ** 2) / 0.016)
        anchors.append(k)
    return anchors


def coarse(scene, strength, evidence=None, protect=False):
    files, C, R, K, shape, step, z, origin = scene
    _, _, lo, hi = layout(C, R, K, shape, step)
    pitch = step * 2
    s = max(shape) / pitch
    size = z[::2, ::2].shape

    def load(k):
        # Enlarge the zero-plane bounding box for the observed elevation range.
        margin = round(s * (0.04 + max(0, float(z.max()))))
        a = np.maximum(0, np.floor((lo[k] - origin) * s).astype(int) - margin)
        b = np.minimum(size[::-1], np.ceil((hi[k] - origin) * s).astype(int) + margin)
        box = slice(a[1], b[1]), slice(a[0], b[0])
        xy, cost = sampled(scene, k, box, pitch)
        return View(box, thumbnail(files[k], xy, pitch, shape), cost)

    with ThreadPoolExecutor(4) as pool:
        views = list(pool.map(load, range(len(C))))
    if evidence is not None:
        anchors = prefer_single_view(
            views, scene, evidence["depth"], evidence["confidence"], protect
        )
        print("Elongated structure anchors", anchors)
    labels = select(views, size, strength)
    return labels


def box_for(mask, pad):
    x, y, w, h = cv2.boundingRect(mask)
    return (
        slice(max(0, y - pad), min(mask.shape[0], y + h + pad)),
        slice(max(0, x - pad), min(mask.shape[1], x + w + pad)),
    )


def edge_samples(path, coords, shape):
    """Colors at fine nodes and at the actual down/right cuts of the renderer."""
    mode = (
        cv2.IMREAD_REDUCED_COLOR_2 if path.suffix.lower() in (".jpg", ".jpeg") else cv2.IMREAD_COLOR
    )
    im = read(path, mode)
    scale = (np.array(im.shape[:2][::-1]) / shape[::-1]).astype("f")
    xy = (coords + 0.5) * scale - 0.5

    def sample(points):
        return cv2.remap(im, points, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return np.stack([sample(xy)] + [sample((xy + np.roll(xy, -1, a)) / 2) for a in (0, 1)], axis=2)


def boundary_cut(old, new, inside, valid, covered, band):
    """Binary cut in a narrow band. The original assignment fixes the two sides."""
    dilate = cv2.dilate(inside, np.ones((2 * band + 1,) * 2, np.uint8))
    erode = cv2.erode(inside, np.ones((2 * band + 1,) * 2, np.uint8))
    active = (dilate > 0) & (erode == 0) & covered
    if not np.any(active):
        return inside.astype(bool)
    mismatch = cv2.absdiff(new, old).astype("f").mean(-1)
    edges = None
    if mismatch.ndim == 3:
        edges, mismatch = mismatch[..., 1:], mismatch[..., 0]
    mismatch = cv2.GaussianBlur(np.minimum(mismatch, 100), (3, 3), 0.75)
    # Both arguments are original warped views, including their common footprint.
    graph = maxflow.Graph[float](inside.size, 2 * inside.size)
    nodes = graph.add_grid_nodes(inside.shape)
    bias = np.where(inside, -0.7, 0.7)
    bias[~active] = np.where(inside[~active], -1.0e6, 1.0e6)
    bias[~valid] = 1.0e6
    graph.add_grid_tedges(nodes, np.maximum(0, bias), np.maximum(0, -bias))
    for axis in (0, 1):
        cap = 1.5 + (mismatch + np.roll(mismatch, -1, axis)) * 0.5
        if edges is not None:
            cap = 0.35 * cap + 0.65 * (1.5 + edges[..., axis])
        cap *= covered & np.roll(covered, -1, axis)
        cap *= active | np.roll(active, -1, axis)
        stencil = np.zeros((3, 3), int)
        stencil[2 - axis, 1 + axis] = 1
        graph.add_grid_edges(nodes, weights=cap, structure=stencil, symmetric=True)
    graph.maxflow()
    return graph.get_grid_segments(nodes) & valid


def restore_coverage(labels, images, reach):
    """Trim invalid blocks and cover nearby gaps only with real projected samples."""
    for k, (ix, _, valid) in images.items():
        labels[ix][(labels[ix] == k) & ~valid] = -1
    # Find the closest valid neighboring assignment, not a synthetic image color.
    best = np.full(labels.shape, reach + 1, dtype="f")
    free = labels < 0
    for k, (ix, _, valid) in images.items():
        need = free[ix] & valid
        if not need.any():
            continue
        dist = cv2.distanceTransform((labels[ix] != k).astype("uint8"), cv2.DIST_L2, 5)
        pick = need & (dist <= reach) & (dist < best[ix])
        best[ix][pick] = dist[pick]
        labels[ix][pick] = k


def refine(scene, labels, pitch, use_edges=False):
    """Optimize neighboring label pairs on a finer grid, with other labels fixed."""
    files, _, _, _, shape, step, _, _ = scene
    factor = int(round(2 * step / pitch))
    labels = cv2.resize(labels, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)
    # Coarse and fine pixel centers share the same world origin.
    shift = factor // 2
    if shift:
        labels = np.pad(labels[shift:, shift:], ((0, shift), (0, shift)), constant_values=-1)
    images = {}

    def view(k):
        mask = (labels == k).astype(np.uint8)
        box = box_for(mask, 24)
        xy, cost = sampled(scene, k, box, pitch)
        if use_edges:
            return box, edge_samples(files[k], xy, shape), np.isfinite(cost)
        return box, thumbnail(files[k], xy, pitch, shape), np.isfinite(cost)

    keys = [int(k) for k in np.unique(labels) if k >= 0]
    with ThreadPoolExecutor(4) as pool:
        images.update(zip(keys, pool.map(view, keys)))
    restore_coverage(labels, images, factor + 1)
    # Cache adjacency including the bounding box of each shared boundary.
    contacts = {}
    for axis in (0, 1):
        nbr = np.roll(labels, -1, axis)
        mask = (labels != nbr) & (labels >= 0) & (nbr >= 0)
        if axis == 0:
            mask[-1] = False
        else:
            mask[:, -1] = False
        yy, xx = np.nonzero(mask)
        for y, x, a, b in zip(yy, xx, labels[mask], nbr[mask]):
            pair = tuple(sorted((int(a), int(b))))
            contacts.setdefault(pair, []).append((y, x))
    for i, j in sorted(contacts, key=lambda p: -len(contacts[p])):
        if len(contacts[i, j]) < 3:
            continue
        (yi, xi), a, vi = images[i]
        (yj, xj), b, vj = images[j]
        y, x = np.array(contacts[i, j]).T
        y0 = max(yi.start, yj.start, y.min() - 12)
        x0 = max(xi.start, xj.start, x.min() - 12)
        y1 = min(yi.stop, yj.stop, y.max() + 13)
        x1 = min(xi.stop, xj.stop, x.max() + 13)
        p = np.s_[y0 - yi.start : y1 - yi.start, x0 - xi.start : x1 - xi.start]
        q = np.s_[y0 - yj.start : y1 - yj.start, x0 - xj.start : x1 - xj.start]
        region = labels[y0:y1, x0:x1]
        # Anchor pixels of a third label by excluding them from this swap.
        keep = (region == i) | (region == j)
        new = boundary_cut(
            a[p], b[q], (region == j).astype("uint8"), vj[q], keep & vi[p] & vj[q], 7
        )
        region[keep & vi[p] & vj[q]] = np.where(new[keep & vi[p] & vj[q]], j, i)
    return labels


def ordered_tiles(project, used, workers=3):
    """Overlap JPEG decoding and projection but bound memory and fix summation order."""
    with ThreadPoolExecutor(workers) as pool:
        pending = [pool.submit(project, k) for k in used[:workers]]
        for j in range(len(used)):
            yield pending.pop(0).result()
            if j + workers < len(used):
                pending.append(pool.submit(project, used[j + workers]))


def full_resolution(scene, labels, pitch, dest, patches=None):
    """Sample the original photographs. Keep thin seams and a distinct coverage mask."""
    files, C, R, K, shape, step, z, origin = scene
    if pitch != int(pitch) or pitch < 1:
        raise ValueError("Use a positive even surface step")
    pitch = int(pitch)
    mask = (labels >= 0).astype("uint8")
    roi = box_for(mask, 2)
    offset = np.array([roi[1].start, roi[0].start])
    local = labels[roi]
    h, w = np.array(local.shape) * pitch
    if max(h, w) >= 32767:
        raise ValueError("Mosaic too large for this renderer")
    # In output coordinates each coarse sample sits at the center of a pitch-square.
    canvas = np.zeros((h, w, 3), "f")
    weight = np.zeros((h, w), "f")
    used = np.unique(local[local >= 0])
    if not len(used):
        raise ValueError("No image covers the output")

    def project_tile(k):
        sel = (local == k).astype("uint8")
        y, x = box_for(sel, 3)
        box = (
            slice(y.start + offset[1], y.stop + offset[1]),
            slice(x.start + offset[0], x.stop + offset[0]),
        )
        coords, valid = sampled(scene, k, box, pitch)
        if patches:
            for (py, px), shift in patches.get(k, []):
                top, left = max(box[0].start, py.start), max(box[1].start, px.start)
                bottom, right = min(box[0].stop, py.stop), min(box[1].stop, px.stop)
                if bottom > top and right > left:
                    coords[
                        top - box[0].start : bottom - box[0].start,
                        left - box[1].start : right - box[1].start,
                    ] += shift[
                        top - py.start : bottom - py.start, left - px.start : right - px.start
                    ]
        img = read(files[k], cv2.IMREAD_COLOR)
        if tuple(img.shape[:2]) != tuple(shape):
            raise ValueError(f"Changed image size at {files[k]}")
        size = ((x.stop - x.start) * pitch, (y.stop - y.start) * pitch)
        # The projection varies smoothly over the terrain proxy. Interpolate
        # its coordinates, never the appearance of an already resampled view.
        coords = cv2.resize(coords, size, interpolation=cv2.INTER_LINEAR)
        v = sel[y, x].astype("f")
        v[~np.isfinite(valid)] = 0
        alpha = cv2.resize(v, size, interpolation=cv2.INTER_LINEAR)
        alpha = cv2.GaussianBlur(alpha, (7, 7), 1.1)
        projected = cv2.remap(img, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        tile = np.s_[y.start * pitch : y.stop * pitch, x.start * pitch : x.stop * pitch]
        return tile, projected * alpha[:, :, None], alpha

    for index, (tile, color, alpha) in enumerate(ordered_tiles(project_tile, used)):
        canvas[tile] += color
        weight[tile] += alpha
        if (index + 1) % 20 == 0:
            print("Rendered", index + 1, "of", len(used), flush=True)
    image = np.empty((h, w, 3), np.uint8)
    valid = weight > 0.05
    for start in range(0, h, 256):
        rows = slice(start, start + 256)
        value = canvas[rows] / np.maximum(weight[rows, :, None], 1.0e-6)
        value[~valid[rows]] = 0
        image[rows] = np.clip(np.rint(value), 0, 255).astype("uint8")
    del weight, canvas
    ratio = min(1.0, 1800 / max(h, w))
    write_image(
        dest / "preview.jpg",
        cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA),
    )
    write_image(dest / "mask.png", valid.astype("uint8") * 255)
    write_image(dest / "mosaic.png", image)
    return dict(
        width=int(w),
        height=int(h),
        covered=int(valid.sum()),
        sources=used.tolist(),
        origin=(origin + (pitch * offset - (pitch - 1) / 2) / max(shape)).tolist(),
        pitch=pitch,
    )


def compose(root, dest, strength=2.1, adaptive=None):
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Expected a positive seam strength")
    dest.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    cv2.setNumThreads(1)
    sc = scene(root)
    with np.load(root / "surface.npz") as evidence:
        if adaptive:
            from .adaptive import build, training

            z, weight = build(
                sc, training(root, sc), evidence["depth"], evidence["confidence"], adaptive
            )
            np.savez(dest / "projection.npz", z=z, weight=weight)
            write_image(dest / "weight.png", np.rint(weight * 255).astype("uint8"))
            sc = (*sc[:6], z, sc[7])
        labels = coarse(sc, strength, evidence, protect=bool(adaptive))
    np.save(dest / "coarse.npy", labels)
    pitch = sc[5] / 2
    labels = refine(sc, labels, pitch, use_edges=bool(adaptive))
    np.save(dest / "labels.npy", labels)
    seam_seconds = perf_counter() - start
    print("Seams", seam_seconds, flush=True)
    cv2.setNumThreads(4)
    info = full_resolution(sc, labels, pitch, dest)
    if adaptive:
        info["adaptive"] = adaptive
    info.update(
        strength=strength,
        source=str(root.resolve()),
        seam_seconds=seam_seconds,
        seconds=perf_counter() - start,
    )
    (dest / "render.json").write_text(json.dumps(info, indent=2))
    print(info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--strength", type=float, default=2.1)
    parser.add_argument("--adaptive", choices=("consistent", "joint", "stable", "unchecked"))
    args = parser.parse_args()
    compose(args.run, args.dest, args.strength, args.adaptive)
