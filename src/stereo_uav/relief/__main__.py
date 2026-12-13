"""Build a pure-vision relief-aware mosaic for a single near-nadir flight."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Folder of same-camera photos")
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory, never overwritten"
    )
    parser.add_argument("--reference", type=Path, help="Optional quality run with optimized labels")
    parser.add_argument("--regions", type=Path, help="Optional JSON rectangles in height.png")
    parser.add_argument("--side", type=int, default=2500, help="Long side for feature extraction")
    parser.add_argument("--strength", type=float, default=2.1, help="Coarse graph-cut weight")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new directory.")
    if not 0 < args.strength < float("inf"):
        parser.error("Expected a finite, positive strength")
    # One small camera solve per iteration. Avoid nested BLAS workers.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        from . import audit, bundle, evaluate, mosaic, surface, tracks
    except ModuleNotFoundError as error:
        if error.name == "maxflow":
            parser.error('Install the optional seams dependency with pip install -e ".[seams]"')
        raise
    root = args.output
    regions = json.loads(args.regions.read_text(encoding="utf8")) if args.regions else None
    start = perf_counter()
    tracks.prepare(args.input, root, args.side)
    bundle.solve(root)
    surface.sweep(root)
    dest = root / "mosaic"
    mosaic.compose(root, dest, args.strength)
    render_seconds = perf_counter() - start
    evaluate.evaluate(root, args.reference, regions)
    report = audit.compare(root, dest, args.reference, regions)
    print("Seams", report)
    timings = dict(through_mosaic=render_seconds, including_validation=perf_counter() - start)
    (root / "times.json").write_text(json.dumps(timings, indent=2))
    print("Seconds", timings)


if __name__ == "__main__":
    main()
