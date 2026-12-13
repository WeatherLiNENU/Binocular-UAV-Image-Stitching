"""Fit a joint residual field. Bilinear weights are in native pixel coordinates."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .solve import project, tracks


def basis(shapes, ids, xy, grid):
    rows, cols = grid
    last = np.array([cols - 1, rows - 1])
    z = np.clip(xy * last / (shapes[ids, ::-1] - 1), 0, last)
    ij = np.minimum(z.astype(int), last - 1)
    u, v = (z - ij).T
    base = (ids * rows + ij[:, 1]) * cols + ij[:, 0]
    index = base[:, None] + [0, 1, cols, cols + 1]
    value = np.column_stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v])
    return sparse.csr_matrix(
        (value.ravel(), index.ravel(), np.arange(0, 4 * len(ids) + 1, 4)),
        shape=(len(ids), len(shapes) * rows * cols),
    )


def regularizer(grid):
    rows, cols = grid
    eye = np.eye(rows * cols).reshape(rows, cols, -1)
    blocks = [0.009 * eye.reshape(rows * cols, -1)]
    for axis in (0, 1):
        for degree, weight in [(1, 0.037), (2, 0.025)]:
            blocks.append(weight * np.diff(eye, n=degree, axis=axis).reshape(-1, rows * cols))
    B = np.vstack(blocks)
    return sparse.csr_matrix(B.T @ B)


def limit_field(H, shapes, field):
    # Bound the derivative relative to the smallest local homography stretch.
    # For a bilinear patch each partial derivative is a convex combination
    # of its values on the two opposite sides.
    n, rows, cols, _ = field.shape
    wh = shapes[:, ::-1] - 1
    extent = wh.max(axis=1)
    dx = np.linalg.norm(np.diff(field, axis=2), axis=3).max((1, 2)) * (cols - 1) / wh[:, 0]
    dy = np.linalg.norm(np.diff(field, axis=1), axis=3).max((1, 2)) * (rows - 1) / wh[:, 1]
    corners = wh[:, None, :] * np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    d = (corners * H[:, None, 2, :2]).sum(axis=2) + H[:, None, 2, 2]
    num = corners @ H[:, :2, :2].transpose(0, 2, 1) + H[:, None, :2, 2]
    # J^-1 = d * adj(A*d - num*p^T) / det(H), with affine entries inside adj.
    B = H[:, None, :2, :2] * d[..., None, None] - num[..., None] * H[:, None, None, 2, :2]
    norm = np.linalg.svd(B, compute_uv=False)[..., 0].max(axis=1)
    stretch = abs(np.linalg.det(H)) / (np.max(abs(d), axis=1) * norm)
    peak = np.linalg.norm(field, axis=3).max((1, 2))
    factor = np.minimum(
        1.0,
        np.minimum(
            0.42 * stretch / np.maximum(np.hypot(dx, dy), 1e-12),
            0.05 * extent / np.maximum(peak, 1e-12),
        ),
    )
    return field * factor[:, None, None, None]


def fit_mesh(H, shapes, edges, grid=(7, 9)):
    n = len(shapes)
    if n == 1:
        return np.zeros((n, *grid, 2))
    t = tracks(edges, 280)
    A = basis(shapes, t.i, t.a, grid) - basis(shapes, t.j, t.b, grid)
    target = project(H, t.j, t.b) - project(H, t.i, t.a)
    R = sparse.kron(sparse.eye(n), regularizer(grid), format="csr") * (len(edges) / n)
    residual = target
    L = np.median(shapes.max(axis=1))
    for delta in (0.009, 0.003, 0.0018):
        w = t.weight / np.sqrt(1 + (residual**2).sum(axis=1) / (delta * L) ** 2)
        AtW = A.multiply(w[:, None]).T.tocsr()
        field = spsolve((AtW @ A + R).tocsc(), AtW @ target)
        residual = target - A @ field
    if not np.isfinite(field).all():
        raise ValueError("Nonfinite local displacement")
    return limit_field(H, shapes, field.reshape(n, *grid, 2))


def errors(shapes, edges, H, field=None):
    t = tracks(edges, max(len(e.a) for e in edges))
    r = project(H, t.i, t.a) - project(H, t.j, t.b)
    if field is not None:
        grid = field.shape[1:3]
        A = basis(shapes, t.i, t.a, grid) - basis(shapes, t.j, t.b, grid)
        r += A @ field.reshape(-1, 2)
    return np.linalg.norm(r, axis=1)


def stats(r):
    return dict(
        count=len(r),
        rmse=float(np.mean(r**2) ** 0.5),
        median=float(np.median(r)),
        p95=float(np.percentile(r, 95)),
        maximum=float(np.max(r)),
    )
