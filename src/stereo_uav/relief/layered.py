"""Add locally validated virtual views to an adaptive relief result."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from . import layer_warp, layers, mosaic


def load(base):
    meta = json.loads((base / "render.json").read_text())
    root = Path(meta["source"])
    sc = mosaic.scene(root)
    with np.load(base / "projection.npz") as a:
        sc = (*sc[:6], a["z"], sc[7])
    if meta["pitch"] * 2 != sc[5] or not meta.get("adaptive"):
        raise ValueError("Expected an adaptive relief result with fine labels")
    return root, sc, meta["pitch"]


def render(base, dest, sc, pitch, maps, joint=False):
    start = perf_counter()
    initial = np.load(base / "labels.npy")
    observations = None
    if joint:
        from .structure import training

        root = Path(json.loads((base / "render.json").read_text())["source"])
        observations = training(root, sc, pitch)
    labels, patches, decisions = layer_warp.plan(sc, maps, initial, pitch, observations)
    print(json.dumps(decisions, indent=2), flush=True)
    if not np.array_equal(initial >= 0, labels >= 0):
        raise RuntimeError("Changed coverage on the fine grid")
    dest.mkdir(exist_ok=False)
    np.save(dest / "labels.npy", labels)
    data = {}
    for k, tiles in patches.items():
        for index, ((y, x), shift) in enumerate(tiles):
            data[f"{k}_{y.start}_{x.start}_{index}"] = shift
    np.savez_compressed(dest / "offsets.npz", **data)
    cv2.setNumThreads(4)
    info = mosaic.full_resolution(sc, labels, pitch, dest, patches)
    info.update(
        base=str(base.resolve()),
        source=json.loads((base / "render.json").read_text())["source"],
        decisions=decisions,
        joint=joint,
        render_seconds=perf_counter() - start,
    )
    (dest / "render.json").write_text(json.dumps(info, indent=2))


def run(base, output, joint=False):
    cv2.setNumThreads(1)
    start = perf_counter()
    root, sc, pitch = load(base)
    output.mkdir(parents=True, exist_ok=False)
    cache = output / "layers"
    cache.mkdir()
    with np.load(root / "surface.npz") as ev:
        layers.estimate(sc, ev["depth"], ev["confidence"], pitch, cache)
    sweep = perf_counter() - start
    render(base, output / "mosaic", sc, pitch, layers.read_maps(cache), joint)
    times = dict(sweep=sweep, total=perf_counter() - start)
    (output / "times.json").write_text(json.dumps(times, indent=2))
    print(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Original adaptive mosaic directory")
    parser.add_argument("output", type=Path, help="New experiment folder")
    parser.add_argument(
        "--joint", action="store_true", help="Optimize lines, tracks and strain together"
    )
    args = parser.parse_args()
    run(args.base, args.output, args.joint)
