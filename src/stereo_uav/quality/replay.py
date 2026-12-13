"""Evaluate on the original graph's points excluded from its selected-P arrays."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .matching import Edge
from .mesh import errors, fit_mesh, stats
from .solve import components, solve


def rows(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def replay(directory):
    manifest = rows(directory / "input_manifest.csv")

    def key(row):
        return row["camera"] + ":" + row["frame"]

    index = {key(row): i for i, row in enumerate(manifest)}
    shapes = np.array([(int(row["height"]), int(row["width"])) for row in manifest])
    old = np.empty((len(index), 3, 3))
    for row in rows(directory / "global_projective_transforms.csv"):
        old[index[key(row)]] = np.array(
            [float(row["projective_final_" + c]) for c in "abcdefgh"] + [1.0]
        ).reshape(3, 3)
    train, test = [], []
    with np.load(directory / "optimization_observations.npz") as z:
        for row in rows(directory / "image_optimization_graph.csv"):
            i, j = index[row["key_i"]], index[row["key_j"]]
            prefix = "e" + row["observation_index"] + "_"
            a, b = [z[prefix + "selected_pts_" + k] for k in "ij"]
            x, y = [z[prefix + "inlier_pts_" + k] for k in "ij"]
            used = set(map(tuple, np.column_stack((a, b))))
            mask = np.array([tuple(v) not in used for v in np.column_stack((x, y))])
            train.append(Edge(i, j, a, b))
            test.append(Edge(i, j, x[mask], y[mask]))
    H = np.empty_like(old)
    field = np.empty((len(old), 7, 9, 2))
    start = perf_counter()
    for ids, edges in components(len(old), train):
        H[ids], _ = solve(shapes[ids], edges)
        field[ids] = fit_mesh(H[ids], shapes[ids], edges)
    seconds = perf_counter() - start
    return dict(
        images=len(index),
        edges=len(train),
        train=sum(len(e.a) for e in train),
        original=stats(errors(shapes, test, old)),
        global_only=stats(errors(shapes, test, H)),
        global_mesh=stats(errors(shapes, test, H, field)),
        solve_seconds=seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path("results/visual_graph/data"))
    print(json.dumps(replay(parser.parse_args().data), indent=2))
