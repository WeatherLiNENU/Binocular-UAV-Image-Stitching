"""Register and blend aerial images from pixels only."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .matching import Edge, inputs, match
from .mesh import errors, fit_mesh, stats
from .render import render
from .solve import components, solve


def split(edges):
    rng = np.random.default_rng(123)
    train, test = [], []
    for e in edges:
        ids = rng.permutation(len(e.a))
        held, used = np.split(ids, [max(1, len(ids) // 5)])
        train.append(Edge(e.i, e.j, e.a[used], e.b[used]))
        test.append(Edge(e.i, e.j, e.a[held], e.b[held]))
    return train, test


def register(paths, shapes, edges, output, megapixels=40, seam_pixels=120000, reverse=False):
    start = perf_counter()
    reports, rejected = [], []
    train, test = split(edges)
    held = {(e.i, e.j): e for e in test}
    pending = list(components(len(paths), train))
    while pending:
        ids, group = pending.pop(0)
        s = shapes[ids]
        H, history = solve(s, group)
        if group:
            r = errors(s, group, H)
            chunks = np.split(r, np.cumsum([len(e.a) for e in group])[:-1])
            medians = [float(np.median(vals)) for vals in chunks]
            # Reject gross errors first. A single bad loop can otherwise
            # pull every valid link across a narrow overlap past the gate.
            gate = max(0.038 * np.median(s.max(axis=1)), 0.30 * max(medians))
            keep = []
            for e, median in zip(group, medians):
                if median > gate:
                    rejected.append([int(ids[e.i]), int(ids[e.j]), median])
                else:
                    keep.append(e)
            if len(keep) < len(group):
                print(f"Retained {len(keep)}/{len(group)} edges, gate {gate:.1f}px", flush=True)
                pending[:0] = [(ids[sub], part) for sub, part in components(len(ids), keep)]
                continue
        field = fit_mesh(H, s, group)
        directory = output / f"component_{len(reports):03d}"
        directory.mkdir(parents=True, exist_ok=False)
        files = [paths[i] for i in ids]
        report = dict(
            images=len(ids),
            edges=len(group),
            files=[str(p.resolve()) for p in files],
            optimization=history,
        )
        if group:
            validation = []
            for e in group:
                other = held[ids[e.i], ids[e.j]]
                validation.append(Edge(e.i, e.j, other.a, other.b))
            report["global_check"] = stats(errors(s, validation, H))
            report["mesh_check"] = stats(errors(s, validation, H, field))
            if report["mesh_check"]["rmse"] > report["global_check"]["rmse"]:
                field.fill(0.0)
                report["mesh_disabled"] = True
        np.savez(directory / "geometry.npz", H=H, field=field, shapes=s, ids=ids)
        print(directory, len(ids), report.get("mesh_check"), flush=True)
        render_start = perf_counter()
        report["canvas"] = render(files, s, H, field, directory, megapixels, seam_pixels, reverse)
        report["render_seconds"] = perf_counter() - render_start
        reports.append(report)
    return dict(components=reports, rejected=rejected, solve_render_seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--left", type=Path)
    parser.add_argument("--right", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-side", type=int, default=1600)
    parser.add_argument("--megapixels", type=float, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seam-pixels", type=int, default=120000)
    parser.add_argument("--reverse", action="store_true", help="Reverse composition order only")
    args = parser.parse_args()
    if (
        args.workers < 1
        or args.feature_side < 128
        or not np.isfinite(args.megapixels)
        or args.megapixels <= 0
        or args.seam_pixels < 256
    ):
        parser.error("Invalid workers, feature side, canvas size or seam budget")
    start = perf_counter()
    paths, cameras = inputs(args.input, args.left, args.right)
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty or new")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    shapes, edges = match(paths, cameras, args.feature_side, args.workers)
    front = perf_counter() - start
    cv2.setNumThreads(min(args.workers, 4))
    result = register(
        paths, shapes, edges, args.output, args.megapixels, args.seam_pixels, args.reverse
    )
    result.update(
        match_seconds=front,
        total_seconds=perf_counter() - start,
        settings=vars(args),
        images=len(paths),
        verified=len(edges),
    )
    (args.output / "report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(f"{len(result['components'])} components in {result['total_seconds']:.2f}s")
    return 0
