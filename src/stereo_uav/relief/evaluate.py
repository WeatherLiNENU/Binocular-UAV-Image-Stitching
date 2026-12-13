"""Leave-one-image-out prediction on whole tracks withheld before camera fitting."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..quality.mesh import basis
from ..quality.solve import project
from .bundle import distort, means, observations, rays
from .terrain import terrain


def rest(t, values):
    n = np.bincount(t)[t, None]
    return (means(t, values)[t] * n - values) / (n - 1)


def predict(obs, C, R, K):
    i, t, xy = obs
    centers, b = rays(i, xy, C, R, K)
    a = centers[:, :2] - centers[:, 2:] * b
    am, bm = rest(t, a), rest(t, b)
    var = rest(t, (b * b).sum(1, keepdims=True)) - (bm * bm).sum(1, keepdims=True)
    z = ((am * bm).sum(1, keepdims=True) - rest(t, (a * b).sum(1, keepdims=True))) / np.maximum(
        var, 1.0e-12
    )
    # No ray of the target observation enters these means.
    P = np.column_stack([am + bm * z, z])
    q = (R[i] @ (P - C[i])[:, :, None])[:, :, 0]
    valid = (q[:, 2] > 0.05) & (var[:, 0] > 1.0e-10)
    result = np.full_like(xy, np.inf)
    result[valid] = distort(q[valid, :2] / q[valid, 2:], K)
    return result, P


def plane_prediction(obs, shape, H, F):
    i, t, xy = obs
    L = max(shape)
    native = xy * L + (shape[::-1] - 1) / 2
    sizes = np.tile(shape, (len(H), 1))

    def delta(points):
        return basis(sizes, i, points, F.shape[1:3]) @ F.reshape(-1, 2)

    target = rest(t, project(H, i, native) + delta(native))
    inverse = np.linalg.inv(H)
    pred = project(inverse, i, target)
    for _ in range(12):
        pred = project(inverse, i, target - delta(pred))
    return (pred - (shape[::-1] - 1) / 2) / L


def summary(r):
    return dict(
        count=len(r),
        median=float(np.median(r)),
        p90=float(np.percentile(r, 90)),
        p95=float(np.percentile(r, 95)),
        p99=float(np.percentile(r, 99)),
        under3=float(np.mean(r < 3)),
        above20=int(np.sum(r > 20)),
        invalid=int(np.sum(~np.isfinite(r))),
    )


def terrain_prediction(obs, C, R, K, z, origin, scale):
    """Use the actual smooth reference surface without estimating per-track heights."""
    i, t, xy = obs
    c, slope = rays(i, xy, C, R, K)

    def height(pos):
        grid = ((pos - origin) * scale).astype("f")
        return np.concatenate(
            [
                cv2.remap(
                    z,
                    chunk.reshape(-1, 1, 2),
                    None,
                    cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                ).ravel()
                for chunk in np.array_split(grid, 1 + len(grid) // 30000)
            ]
        )

    h = np.zeros(len(c))
    for _ in range(5):
        ground = c[:, :2] + (h[:, None] - c[:, 2:]) * slope
        h = height(ground)
    dst = rest(t, ground)
    q = (R[i] @ (np.column_stack((dst, height(dst))) - c)[:, :, None])[:, :, 0]
    return distort(q[:, :2] / q[:, 2:], K)


def evaluate(root, reference=None, regions=None):
    with np.load(root / "tracks.npz") as data, np.load(root / "bundle.npz") as z:
        obs = observations(data, True)
        shape = data["shape"]
        L = max(shape)
        cameras = z["C"], z["R"], z["K"]
        pred, P = predict(obs, *cameras)
        photos = list(data["files"])
    i, t, xy = obs
    err = np.linalg.norm(pred - xy, axis=1) * L
    report = dict(tracks=int(max(t) + 1), relief=summary(err))
    arrays = dict(
        heldout_track=t, target_camera=i, observed=xy, prediction=pred, points=P, error=err
    )
    methods = {"relief": err}
    subsets = {"elevated": (P[:, 2] < -0.11) & (P[:, 2] > -0.30), "near_plane": abs(P[:, 2]) < 0.06}
    if (root / "surface.npz").exists():
        with np.load(root / "surface.npz") as s:
            scale = L / int(s["step"])
            ground = terrain(s["depth"], s["confidence"], max(4, round(scale * 0.045)))
            direct = terrain_prediction(obs, *cameras, ground, s["origin"], scale)
            x, y = ((P[:, :2] - s["origin"]) * scale).T
        methods["terrain"] = np.linalg.norm(direct - xy, axis=1) * L
        arrays["terrain_error"] = methods["terrain"]
        report["terrain"] = summary(methods["terrain"])
        for label, (x0, y0, x1, y1) in (regions or {}).items():
            subsets[label] = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    if reference is not None:
        source = json.loads((reference / "report.json").read_text(encoding="utf8"))
        if source["components"][0]["files"] != photos:
            raise ValueError("Image order differs from reference")
        with np.load(reference / "component_000/geometry.npz") as z:
            old = plane_prediction(obs, shape, z["H"], z["field"])
        previous = np.linalg.norm(old - xy, axis=1) * L
        report["previous"] = summary(previous)
        arrays.update(previous=previous)
        methods["previous"] = previous
        report["fraction_improved"] = float(np.mean(err < previous))
    # These rough regions use XYZ from other views, without semantic labels.
    report["groups"] = {
        key: {name: summary(r[subset]) for name, r in methods.items()}
        for key, subset in subsets.items()
        if np.any(subset)
    }
    np.savez(root / "heldout.npz", **arrays)
    (root / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--regions", type=Path, help="JSON of [x0,y0,x1,y1] boxes in height.png")
    args = p.parse_args()
    evaluate(
        args.run,
        args.reference,
        json.loads(args.regions.read_text(encoding="utf8")) if args.regions else None,
    )
