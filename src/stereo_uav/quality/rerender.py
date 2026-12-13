"""Recompose a trusted local quality run with the original unchanged image files."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .render import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--megapixels", type=float)
    parser.add_argument("--seam-pixels", type=int)
    args = parser.parse_args()
    data = json.loads((args.source / "report.json").read_text(encoding="utf-8"))
    mp = args.megapixels if args.megapixels is not None else data["settings"]["megapixels"]
    budget = args.seam_pixels if args.seam_pixels is not None else data["settings"]["seam_pixels"]
    if not np.isfinite(mp) or mp <= 0 or budget < 256:
        parser.error("Invalid render budget")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    start = perf_counter()
    canvases = []
    for i, comp in enumerate(data["components"]):
        name = f"component_{i:03d}"
        dest = args.output / name
        dest.mkdir()
        with np.load(args.source / name / "geometry.npz", allow_pickle=False) as z:
            files = [Path(f) for f in comp["files"]]
            canvases.append(
                render(files, z["shapes"], z["H"], z["field"], dest, mp, budget, args.reverse)
            )
    result = dict(
        source=str(args.source.resolve()),
        canvases=canvases,
        render_seconds=perf_counter() - start,
        megapixels=mp,
        seam_pixels=budget,
    )
    (args.output / "render.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
