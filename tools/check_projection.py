"""Compare an adaptive rerender with its original terrain mosaic on the same grid."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from stereo_uav.quality.matching import read
from stereo_uav.relief import adaptive, audit, evaluate, mosaic
from stereo_uav.relief.bundle import observations


def check(root, dest, regions):
    cv2.setNumThreads(1)
    sc = mosaic.scene(root)
    _, C, R, K, shape, step, ground, origin = sc
    L = max(shape)
    meta = json.loads((dest / "render.json").read_text())
    if Path(meta["source"]).resolve() != root.resolve():
        raise ValueError("The two runs must share a camera solution")
    with np.load(dest / "projection.npz") as d:
        z, weight = d["z"], d["weight"]
    current = (*sc[:6], z, origin)
    train = adaptive.training(root, sc)
    surfaces = {"terrain": ground}
    weights = {}
    with np.load(root / "surface.npz") as evidence:
        for policy in ("unchecked", "stable", "consistent", "joint"):
            surface, weights[policy] = adaptive.build(
                sc, train, evidence["depth"], evidence["confidence"], policy
            )
            surfaces[policy] = surface
    np.testing.assert_array_equal(z, surfaces[meta["adaptive"]])
    with np.load(root / "tracks.npz") as data:
        obs = observations(data, True)
    _, points = evaluate.predict(obs, C, R, K)
    x, y = ((points[:, :2] - origin) * (L / step)).T

    def sample(field):
        xy = np.column_stack([x, y]).astype("f")
        return np.concatenate(
            [
                cv2.remap(field, block[:, None], None, cv2.INTER_LINEAR).ravel()
                for block in np.array_split(xy, 1 + len(xy) // 30000)
            ]
        )

    blend = sample(weight)
    groups = {k: (x >= a) & (x < c) & (y >= b) & (y < d) for k, (a, b, c, d) in regions.items()}
    groups["local"] = blend >= 0.5
    groups["downweighted"] = (blend < 0.5) & (sample(weights["unchecked"]) >= 0.5)
    groups["elevated"] = (points[:, 2] < -0.11) & (points[:, 2] > -0.30)
    report = {"tracks": int(np.unique(obs[1]).size), "methods": {}}
    for name, height in surfaces.items():
        pred = evaluate.terrain_prediction(obs, C, R, K, height, origin, L / step)
        err = np.linalg.norm(pred - obs[2], axis=1) * L
        if name == "terrain":
            base = err
        result = evaluate.summary(err)
        result["corrected20"] = int(((base > 20) & (err <= 20)).sum())
        result["added20"] = int(((base <= 20) & (err > 20)).sum())
        result["regions"] = {
            k: dict(
                **evaluate.summary(err[v]),
                worse3=int(np.sum(err[v] > base[v] + 3)),
                better3=int(np.sum(err[v] < base[v] - 3)),
            )
            for k, v in groups.items()
            if v.any()
        }
        report["methods"][name] = result
        print(name, {k: v for k, v in result.items() if k != "regions"})
    old = root / "mosaic"
    baseline = json.loads((old / "render.json").read_text())
    if meta["origin"] != baseline["origin"] or meta["pitch"] != baseline["pitch"]:
        raise ValueError("Coverage comparison requires identical origin and pitch")
    mask = read(dest / "mask.png", cv2.IMREAD_GRAYSCALE)
    prev = read(old / "mask.png", cv2.IMREAD_GRAYSCALE)
    if mask.shape != prev.shape:
        raise ValueError("Coverage comparison requires identical canvas dimensions")
    background = cv2.connectedComponents((mask == 0).astype("uint8"), connectivity=4)[1]
    exterior = np.unique(
        np.r_[background[0], background[-1], background[:, 0], background[:, -1], 0]
    )
    holes = int(background.max() + 1 - len(exterior))
    del background
    labels = np.load(dest / "labels.npy")
    before = np.load(old / "labels.npy")
    pitch = meta["pitch"]
    valid = labels >= 0
    # Sample the effective blend weight at fine label centers.
    yy, xx = np.indices(valid.shape, dtype="f")
    w = cv2.remap(weight, xx * (pitch / step), yy * (pitch / step), cv2.INTER_LINEAR)[valid]
    del yy, xx
    report["coverage"] = dict(
        lost=int(np.sum(prev > mask)),
        gained=int(np.sum(prev < mask)),
        holes=holes,
        covered=int(np.count_nonzero(mask)),
        grid_nodes=len(w),
        local=float(np.mean(w >= 0.5)),
        transition=float(np.mean((w > 0) & (w < 0.5))),
        fallback=float(np.mean(w == 0)),
    )
    print(report["coverage"])
    edge_only = mosaic.refine(sc, np.load(old / "coarse.npy"), pitch, use_edges=True)
    cases = {
        "terrain": audit.coords(sc, before, pitch),
        "fixed_seams": audit.coords(current, before, pitch),
        "terrain_edge_refine": audit.coords(sc, edge_only, pitch),
        "adaptive": audit.coords(current, labels, pitch),
    }
    # Check both flanks, which the edge cost did not sample directly.
    for name, model, lab in (
        ("terrain", sc, before),
        ("terrain_edge_refine", sc, edge_only),
        ("adaptive", current, labels),
    ):
        cases[name + "_flanks"] = audit.coords(model, lab, pitch, flank=pitch / 3)
    # A single base for region lookup keeps the reporting convention fixed.
    report["seams"] = audit.audit(sc, cases, regions)
    for k, v in report["seams"].items():
        print(k, {name: item for name, item in v.items() if name != "regions"})
    (dest / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--regions", type=Path)
    args = parser.parse_args()
    check(
        args.run,
        args.dest,
        json.loads(args.regions.read_text(encoding="utf8")) if args.regions else {},
    )
