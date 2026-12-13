"""Build multiview tracks without constraining matches to a single ground plane."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy import sparse

from ..quality.matching import extract, inputs, proposals


def link(f, g):
    if f.index is None or g.index is None:
        return None
    a, d = g.index.knnSearch(f.desc, 2, params=dict(checks=64))
    i = np.flatnonzero(d[:, 0] < 0.79**2 * d[:, 1])
    if len(i) < 25:
        return None
    j = a[i, 0]
    b, e = f.index.knnSearch(g.desc[j], 2, params=dict(checks=64))
    ok = (i == b[:, 0]) & (e[:, 0] < 0.84**2 * e[:, 1])
    i, j = i[ok], j[ok]
    if len(i) < 25:
        return None
    x, y = f.xy[i], g.xy[j]
    L = max(f.shape)
    T, mask = cv2.estimateAffinePartial2D(x, y, ransacReprojThreshold=0.012 * L)
    if (
        T is None
        or mask.sum() < max(0.30 * len(i), 20)
        or not 0.55 < np.linalg.det(T[:, :2]) < 1.75
    ):
        return None
    keep = np.linalg.norm(x @ T[:, :2].T + T[:, 2] - y, axis=1) < 0.09 * L
    return i[keep], j[keep]


def connect(cameras, xy, links):
    graph = sparse.coo_matrix((np.ones(len(links), np.uint8), links.T), shape=(len(xy),) * 2)
    count, group = sparse.csgraph.connected_components(graph, directed=False)
    sizes = np.bincount(group)
    pair = group.astype(np.int64) * (int(max(cameras)) + 1) + cameras
    # Reject ambiguous tracks that use two keypoints in any one camera.
    key, rep = np.unique(pair, return_counts=True)
    sizes[key[rep > 1] // (int(max(cameras)) + 1)] = 0
    valid = sizes[group] >= 3
    order = np.flatnonzero(valid)[np.argsort(group[valid], kind="stable")]
    ids, track = np.unique(group[order], return_inverse=True)
    return cameras[order], xy[order], track, sizes[ids]


def build(paths, side, workers):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with ThreadPoolExecutor(workers) as pool:
        feats = list(pool.map(lambda p: extract(p, side), paths))
        if len({f.shape for f in feats}) != 1:
            raise ValueError("All frames must share the same resolution and intrinsics")
        pairs = proposals(feats, 1, top=8)
        print(len(pairs), "proposals", flush=True)
        n = [len(f.xy) for f in feats]
        offsets = np.cumsum([0] + n)

        def check(pair):
            i, j = pair
            ix = link(feats[i], feats[j])
            if ix is not None:
                return np.column_stack((ix[0] + offsets[i], ix[1] + offsets[j]))

        edges = [a for a in pool.map(check, pairs) if a is not None]
    if not edges:
        raise ValueError("No overlapping photographs verified")
    cameras, xy, tr, length = connect(
        np.repeat(np.arange(len(paths)), n), np.vstack([f.xy for f in feats]), np.vstack(edges)
    )
    if len(length) < 50:
        raise ValueError("Insufficient multi-view tracks")
    # Reserve complete tracks. No keypoint of these tracks enters either solve.
    test = np.zeros(len(length), bool)
    test[np.random.default_rng(827).permutation(len(test))[: len(test) // 5]] = True
    return dict(
        cameras=cameras,
        xy=xy,
        track=tr,
        length=length,
        test=test,
        shape=feats[0].shape,
        files=np.array([str(p.resolve()) for p in paths]),
        side=side,
        proposed=len(pairs),
        verified=len(edges),
    )


def prepare(folder, root, side=2500, workers=4):
    paths, _ = inputs(folder)
    if len(paths) < 3 or side < 128 or workers < 1:
        raise ValueError("Need >=3 photos, feature side >=128, and at least one worker")
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    obs = build(paths, side, workers)
    np.savez(root / "tracks.npz", **obs)
    info = dict(
        images=len(paths),
        observations=len(obs["xy"]),
        tracks=len(obs["test"]),
        test=int(obs["test"].sum()),
        proposed=obs["proposed"],
        verified=obs["verified"],
        seconds=perf_counter() - start,
    )
    (root / "matches.json").write_text(json.dumps(info, indent=2))
    print(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", type=int, default=2500)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.input, args.output, args.side, args.workers)


if __name__ == "__main__":
    main()
