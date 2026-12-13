"""View selection by metric alpha expansion on a common reference surface."""

import cv2
import maxflow
import numpy as np


def descriptor(image):
    # Each source supplies two samples of each grid edge, even at the seam.
    x = cv2.GaussianBlur(image, (3, 3), 0.65)
    return np.stack(
        [x, np.roll(x, -1, 0), np.roll(x, 1, 0), np.roll(x, -1, 1), np.roll(x, 1, 1)], axis=2
    )


def distance(u, v):
    return cv2.absdiff(u, v).astype("f").sum(axis=2) / 3.0


def expansion(labels, unary, features, k, cost, patch, strength):
    valid = np.isfinite(cost)
    if not np.any(valid & (labels != k)):
        return
    graph = maxflow.Graph[float](cost.size, 2 * cost.size)
    nodes = graph.add_grid_nodes(cost.shape)
    bias = np.where(valid, cost, 0.0) - np.where(valid, unary, 0.0)
    diff = distance(patch[:, :, 0], features[:, :, 0])
    for axis in (0, 1):
        a, b = (
            (slice(None, -1), slice(1, None))
            if axis == 0
            else ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))
        )
        # The label metric is an L1 distance on endpoint colors plus a Potts term.
        # Triangle inequality guarantees nonnegative binary submodular capacities.
        m, n = 1 + 2 * axis, 2 + 2 * axis
        pair = strength * ((labels[a] >= 0) & (labels[b] >= 0) & (valid[a] | valid[b]))
        cost01 = (
            pair
            * (3.0 + 0.5 * (diff[a] + distance(patch[b][:, :, 0], features[a][:, :, m])))
            * (labels[a] != k)
        )
        cost10 = (
            pair
            * (3.0 + 0.5 * (diff[b] + distance(patch[a][:, :, 0], features[b][:, :, n])))
            * (labels[b] != k)
        )
        cost00 = (
            pair
            * (
                3.0
                + 0.5
                * (
                    distance(features[a][:, :, 0], features[b][:, :, n])
                    + distance(features[a][:, :, m], features[b][:, :, 0])
                )
            )
            * (labels[a] != labels[b])
        )
        cross = 0.5 * (cost01 + cost10 - cost00)
        bias[a] += cost10 - cost00 - cross
        bias[b] += cost01 - cost00 - cross
        cap = np.zeros(cost.shape, "f")
        cap[a] = np.maximum(cross, 0)
        structure = np.zeros((3, 3), int)
        structure[2 - axis, 1 + axis] = 1
        graph.add_grid_edges(nodes, weights=cap, structure=structure, symmetric=True)
    bias[~valid] = 1e7
    bias[labels == k] = -1e7
    graph.add_grid_tedges(nodes, np.maximum(bias, 0), np.maximum(-bias, 0))
    graph.maxflow()
    replace = graph.get_grid_segments(nodes) & valid
    labels[replace] = k
    unary[replace] = cost[replace]
    features[replace] = patch[replace]


def select(views, size, strength=0.45, passes=2):
    labels = np.full(size, -1, "i")
    unary = np.full(size, np.inf, "f")
    features = np.zeros((*size, 5, 3), "uint8")
    patches = []
    for k, v in enumerate(views):
        ix = v.box
        patch = descriptor(v.image)
        patches.append(patch)
        choose = v.cost < unary[ix]
        labels[ix][choose] = k
        unary[ix][choose] = v.cost[choose]
        features[ix][choose] = patch[choose]
    for p in range(passes):
        for k in range(len(views)) if p % 2 == 0 else reversed(range(len(views))):
            v = views[k]
            ix = v.box
            expansion(labels[ix], unary[ix], features[ix], k, v.cost, patches[k], strength)
    return labels
