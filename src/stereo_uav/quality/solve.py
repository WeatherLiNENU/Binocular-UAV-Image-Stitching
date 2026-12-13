"""Centered projective bundle adjustment in units of the median long side."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .matching import Edge


def components(n, edges):
    graph = sparse.coo_matrix(
        (np.ones(len(edges)), ([e.i for e in edges], [e.j for e in edges])), shape=(n, n)
    )
    count, labels = sparse.csgraph.connected_components(graph, directed=False)
    groups = [np.flatnonzero(labels == k) for k in range(count)]
    for ids in sorted(groups, key=len, reverse=True):
        lookup = {v: i for i, v in enumerate(ids)}
        yield ids, [Edge(lookup[e.i], lookup[e.j], e.a, e.b) for e in edges if e.i in lookup]


def sample(edges, limit):
    rng = np.random.default_rng(7)
    for e in edges:
        if len(e.a) <= limit:
            yield e
        else:
            ix = rng.choice(len(e.a), limit, replace=False)
            yield Edge(e.i, e.j, e.a[ix], e.b[ix])


@dataclass
class Tracks:
    i: np.ndarray
    j: np.ndarray
    a: np.ndarray
    b: np.ndarray
    weight: np.ndarray


def tracks(edges, limit=160):
    edges = list(sample(edges, limit))
    size = np.array([len(e.a) for e in edges])
    # Sublinear influence per edge prevents a textured pair dominating a flight.
    return Tracks(
        np.repeat([e.i for e in edges], size),
        np.repeat([e.j for e in edges], size),
        np.vstack([e.a for e in edges]),
        np.vstack([e.b for e in edges]),
        np.repeat(1 / np.sqrt(np.maximum(size, 1) * max(np.median(size), 1)), size),
    )


def project(H, ids, xy):
    h = H[ids]
    q = (h[:, :, :2] @ xy[:, :, None])[:, :, 0] + h[:, :, 2]
    return q[:, :2] / q[:, 2:]


def evaluate(params, ids, points, jac=False):
    a, b, u, v, tx, ty, g, h = params[ids].T
    x, y = points.T
    w = 1 + g * x + h * y
    X, Y = x / w, y / w
    U, V = (a + u) * X + (v - b) * Y, (b + v) * X + (a - u) * Y
    xy = np.column_stack([tx + U, ty + V])
    if not jac:
        return xy
    J = np.empty((len(x), 2, 8))
    J[:, 0] = np.column_stack([X, -Y, X, Y, np.ones_like(x), np.zeros_like(x), -U * X, -U * Y])
    J[:, 1] = np.column_stack([Y, X, -Y, X, np.zeros_like(x), np.ones_like(x), -V * X, -V * Y])
    return xy, J


def matrices(params, center, length):
    result = []
    for c, (a, b, u, v, tx, ty, g, h) in zip(center, params):
        H = np.array([[a + u, v - b, 0], [b + v, a - u, 0], [g, h, 1.0]])
        H[:2] += np.outer([tx, ty], H[2])
        H[:2] *= length
        H[:2] += np.outer(center[0], H[2])
        H[:, :2] /= length
        H[:, 2] -= H[:, :2] @ c
        result.append(H / H[2, 2])
    return np.stack(result)


def safe(p, extent):
    scale = np.linalg.norm(p[:, :2], axis=1)
    shear = np.linalg.norm(p[:, 2:4], axis=1)
    return (
        np.isfinite(p).all()
        and np.all(scale - shear > 0.45)
        and np.all(scale + shear < 2.2)
        and np.all(shear < 0.23 * scale)
        and np.all((abs(p[:, 6:]) * extent).sum(axis=1) < 0.30)
    )


def initialize(center, length, edges):
    """Maximum support spanning tree with unit-scale relative Procrustes fits."""
    n = len(center)
    graph = sparse.coo_matrix(
        ([-len(e.a) for e in edges], ([e.i for e in edges], [e.j for e in edges])), shape=(n, n)
    )
    tree = sparse.csgraph.minimum_spanning_tree(graph)
    order, parent = sparse.csgraph.breadth_first_order(tree, 0, directed=False)
    if len(order) != n:
        raise ValueError("Solve disconnected components separately")
    lookup = {(e.i, e.j): e for e in edges}
    p = np.zeros((n, 8))
    p[0, 0] = 1.0
    for j in order[1:]:
        i = parent[j]
        if (i, j) in lookup:
            e = lookup[i, j]
            x, y = e.a, e.b
        else:
            e = lookup[j, i]
            x, y = e.b, e.a
        X = ((x - center[i]) / length) @ [1, 1j]
        Y = ((y - center[j]) / length) @ [1, 1j]
        rot = np.vdot(Y - Y.mean(), X - X.mean())
        rot /= max(abs(rot), 1e-12)
        r = complex(*p[i, :2])
        shift = r * (X.mean() - rot * Y.mean()) + complex(*p[i, 4:6])
        p[j, :2] = (r * rot).real, (r * rot).imag
        p[j, 4:6] = shift.real, shift.imag
    return p


def solve(shapes, edges):
    n = len(shapes)
    if n == 1:
        return np.eye(3)[None], []
    center = (shapes[:, ::-1] - 1.0) / 2
    L = np.median(shapes.max(axis=1))
    t = tracks(edges)
    x = (t.a - center[t.i]) / L
    y = (t.b - center[t.j]) / L
    p = initialize(center, L, edges)
    # a,b encode rotation and isotropic scale. Penalize scale, shear and tilt
    # independently of absolute translation in the output map.
    prior = np.array([0.050, 0.050, 0.055, 0.055, 0.0, 0.0, 0.012, 0.012])
    prior *= np.sqrt(len(edges) / n)
    diag = np.tile(prior**2, n)
    col = np.column_stack((t.i, t.j))[:, :, None] * 8 + np.arange(8)
    col = np.repeat(col.reshape(-1, 16), 2, axis=0).ravel()
    ptr = np.arange(0, len(col) + 1, 16)
    history = []

    def deviation(z):
        d = z.copy()
        d[:, :2] -= z[:, :2] / np.maximum(np.linalg.norm(z[:, :2], axis=1, keepdims=True), 1e-10)
        return d

    def cost(z, residual, delta):
        r2 = (residual**2).sum(axis=1)
        rho = r2 if delta is None else 2 * r2 / (1 + np.sqrt(1 + r2 / delta**2))
        return float(t.weight @ rho + np.sum((deviation(z) * prior) ** 2))

    for stage, delta, iterations in [
        ("similarity", None, 6),
        ("broad", 0.015, 8),
        ("fine", 0.007, 15),
    ]:
        free = np.arange(8 * n).reshape(n, 8)[1:]
        if stage == "similarity":
            free = free[:, [0, 1, 4, 5]]
        # Fix only global translation and angle. The first camera can also
        # tilt and change scale. Locking its entire warp biases sloped terrain.
        free = np.r_[[0] if stage == "similarity" else [0, 2, 3, 6, 7], free.ravel()]
        damping = 1e-6
        for it in range(iterations):
            f, A = evaluate(p, t.i, x, True)
            g, B = evaluate(p, t.j, y, True)
            residual = f - g
            before = cost(p, residual, delta)
            wt = (
                t.weight
                if delta is None
                else t.weight / np.sqrt(1 + (residual**2).sum(axis=1) / delta**2)
            )
            root = np.sqrt(wt)[:, None, None]
            values = (np.concatenate((A, -B), axis=2) * root).ravel()
            J = sparse.csr_matrix((values, col, ptr), shape=(len(x) * 2, n * 8))
            normal = (J.T @ J).tocsc()[free][:, free]
            rhs = -(J.T @ (residual * root[:, 0]).ravel() + diag * deviation(p).ravel())[free]
            accepted = False
            for _ in range(12):
                step = spsolve(normal + sparse.diags(diag[free] + damping), rhs)
                trial = p.copy()
                trial.flat[free] += step
                if safe(trial, center / L):
                    r = evaluate(trial, t.i, x) - evaluate(trial, t.j, y)
                    after = cost(trial, r, delta)
                    if after <= before:
                        p = trial
                        damping = max(1e-10, damping / 4)
                        accepted = True
                        break
                damping *= 10
            if not accepted or before - after < 1e-7 * max(before, 1e-12):
                break
        history.append(
            dict(
                stage=stage,
                iterations=it + 1,
                cost=after if accepted else before,
                stopped="stalled"
                if not accepted
                else ("tolerance" if it + 1 < iterations else "limit"),
            )
        )
    return matrices(p, center, L), history
