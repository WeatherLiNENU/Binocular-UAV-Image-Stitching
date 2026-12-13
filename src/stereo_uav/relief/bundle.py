"""Shared-camera bundle adjustment for overlapping near-nadir flights.
World z points down. Distances and image coordinates are in long-side units.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from ..quality.matching import Edge
from ..quality.solve import initialize


def observations(data, test=False):
    keep = data["test"][data["track"]] == test
    _, t = np.unique(data["track"][keep], return_inverse=True)
    shape = data["shape"]
    xy = (data["xy"][keep] - (shape[::-1] - 1) * 0.5) / max(shape)
    return data["cameras"][keep], t, xy


def means(t, x):
    return np.stack([np.bincount(t, v) for v in x.T], axis=1) / np.bincount(t)[:, None]


def start_pose(obs, n):
    i, t, x = obs
    # Form the spanning tree solely from training tracks.
    pair = np.flatnonzero(t[1:] == t[:-1])
    code = i[pair] * n + i[pair + 1]
    edges = []
    for k in np.unique(code):
        ix = pair[code == k]
        if len(ix) >= 12:
            edges.append(Edge(k // n, k % n, x[ix], x[ix + 1]))
    p = initialize(np.zeros((n, 2)), 1.0, edges)
    R = Rotation.from_euler("z", -np.arctan2(p[:, 1], p[:, 0])).as_matrix()
    K = np.array([0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    C = np.column_stack([p[:, 4:6], np.full(n, -K[0])])
    plane = C[i, :2] + (R[i, :2, :2].transpose(0, 2, 1) @ x[:, :, None])[:, :, 0]
    X = means(t, plane)
    return C, R, K, np.column_stack([X, np.zeros(len(X))])


def distort(x, K):
    f, k1, k2, k3, p1, p2, cx, cy = K
    u, v = x[..., 0], x[..., 1]
    r = u * u + v * v
    m = 1 + r * (k1 + r * (k2 + r * k3))
    return np.stack(
        [
            cx + f * (m * u + 2 * p1 * u * v + p2 * (r + 2 * u * u)),
            cy + f * (m * v + 2 * p2 * u * v + p1 * (r + 2 * v * v)),
        ],
        axis=-1,
    )


def undistort(x, K):
    u = (x - K[6:]) / K[0]
    for _ in range(10):
        u += (x - distort(u, K)) / K[0]
    return u


def rays(i, xy, C, R, K):
    x = undistort(xy, K)
    d = R[i, 2] + (R[i, :2].transpose(0, 2, 1) @ x[:, :, None])[:, :, 0]
    return C[i], d[:, :2] / d[:, 2:3]


def triangulate(i, t, xy, C, R, K):
    """Fit X_xy = intercept_j + slope_j * Z using all rays for each track."""
    centers, b = rays(i, xy, C, R, K)
    a = centers[:, :2] - centers[:, 2:] * b
    am, bm = means(t, a), means(t, b)
    da, db = a - am[t], b - bm[t]
    z = -np.bincount(t, (da * db).sum(1)) / np.maximum(1e-12, np.bincount(t, (db * db).sum(1)))
    return np.column_stack([am + z[:, None] * bm, z])


def residual(state, obs, jac=False):
    C, R, K, X = state
    i, t, xy = obs
    q = (R[i] @ (X[t] - C[i])[..., None])[..., 0]
    x = q[:, :2] / q[:, 2:]
    e = distort(x, K) - xy
    if not jac:
        return e
    f, k1, k2, k3, p1, p2, cx, cy = K
    u, v = x.T
    r = u * u + v * v
    m = 1 + r * (k1 + r * (k2 + r * k3))
    b = 2 * (k1 + r * (2 * k2 + 3 * r * k3))
    a = m + u * u * b + 2 * p1 * v + 6 * p2 * u
    d = m + v * v * b + 2 * p2 * u + 6 * p1 * v
    c = u * v * b + 2 * p1 * u + 2 * p2 * v
    D = np.stack([a, c, -u * a - v * c, c, d, -u * c - v * d], axis=1).reshape(-1, 2, 3)
    D *= f / q[:, 2:, None]
    point = D @ R[i]
    rot = np.cross(q[:, None, :], D)
    intrinsic = np.empty((len(x), 2, 8))
    intrinsic[:, :, 0] = (e + xy - K[6:]) / f
    intrinsic[:, :, 1:4] = x[:, :, None] * (f * np.stack([r, r * r, r**3], axis=1))[:, None, :]
    intrinsic[:, :, 4] = f * np.column_stack([2 * u * v, r + 2 * v * v])
    intrinsic[:, :, 5] = f * np.column_stack([r + 2 * u * u, 2 * u * v])
    intrinsic[:, :, 6:] = np.eye(2)
    return e, np.concatenate((-point, rot, intrinsic), axis=2), point


def normal_blocks(state, obs, delta, free):
    """Eliminate the independent 3x3 scene-point blocks by a Schur complement."""
    i, t, _ = obs
    e, A, B = residual(state, obs, True)
    root = (1 + (e * e).sum(axis=1) / delta**2) ** (-0.25)
    n = 6 * len(state[0])
    camera_cols = np.column_stack(
        [6 * i[:, None] + np.arange(6), np.broadcast_to(n + np.arange(8), (len(i), 8))]
    )

    def jac(values, columns, size):
        w = values.shape[2]
        return sparse.csr_matrix(
            (
                (values * root[:, None, None]).ravel(),
                np.repeat(columns, 2, axis=0).ravel(),
                np.arange(0, values.size + 1, w),
            ),
            shape=(len(i) * 2, size),
        )

    U = jac(A, camera_cols, n + 8)[:, free]
    V = jac(B, t[:, None] * 3 + np.arange(3), 3 * len(state[3]))
    r = (root[:, None] * e).ravel()
    blocks = (B.transpose(0, 2, 1) @ B) * (root**2)[:, None, None]
    starts = np.r_[0, np.flatnonzero(np.diff(t)) + 1]
    return (U.T @ U).toarray(), U.T @ V, np.add.reduceat(blocks, starts, axis=0), U.T @ r, V.T @ r


def increment(blocks, damping):
    A, B, D, g, h = blocks
    inv = np.linalg.inv(D + damping * np.eye(3))
    n = len(inv)
    M = sparse.bsr_matrix((inv, np.arange(n), np.arange(n + 1)), shape=(3 * n, 3 * n))
    Y = B @ M
    S = A - (Y @ B.T).toarray()
    S.flat[:: len(S) + 1] += damping
    dx = np.linalg.solve(S, Y @ h - g)
    return dx, -(M @ (B.T @ dx + h)).reshape(-1, 3)


def update(state, dx, dX, free):
    C, R, K, X = state
    d = np.zeros(6 * len(C) + len(K))
    d[free] = dx
    dc = d[:-8].reshape(-1, 6)
    return C + dc[:, :3], Rotation.from_rotvec(dc[:, 3:]).as_matrix() @ R, K + d[-8:], X + dX


def gauge(state):
    # Align mean optical axis to +Z, heading to the first image. Choose
    # scale so the median scene distance equals the fitted focal length.
    C, R, K, X = state
    z = R[:, 2].mean(0)
    z /= np.linalg.norm(z)
    y = np.cross(z, R[0, 0])
    y /= np.linalg.norm(y)
    basis = np.stack((np.cross(y, z), y, z))
    C, X = C @ basis.T, X @ basis.T
    shift = np.r_[C[0, :2], np.median(X[:, 2])]
    scale = K[0] / (shift[2] - np.median(C[:, 2]))
    return (C - shift) * scale, R @ basis.T, K, (X - shift) * scale


def fit(obs, n, L, calibrate=True):
    state = start_pose(obs, n)
    log = []
    damping = 0.02
    for radius, steps, mode in [(55, 8, 0), (9, 10, 3), (2, 15, 8), (1.5, 35, 8)]:
        if radius == 1.5:
            # Keep entire consistent tracks, so one gross mismatch cannot
            # carry leverage into the final intrinsic calibration.
            err = np.linalg.norm(residual(state, obs), axis=1) * L
            i, t, xy = obs
            stable = means(t, (err**2)[:, None]).ravel() < 16
            sel = stable[t]
            if np.min(np.bincount(i[sel], minlength=n)) < 20:
                raise ValueError("Insufficient consistent tracks per camera")
            obs = (i[sel], np.cumsum(stable)[t[sel]] - 1, xy[sel])
            state = (*state[:3], state[3][stable])
        # Nearly parallel axes leave a focal/depth ambiguity. Fix the chosen
        # focal convention and only estimate distortion and principal point.
        free = np.r_[np.arange(6, 6 * n), np.arange(6 * n + 1, 6 * n + (mode if calibrate else 0))]
        delta = radius / L

        def loss(e):
            return float((np.sqrt(1 + np.sum(e**2, axis=1) / delta**2) - 1).sum() * 2 * radius**2)

        val = loss(residual(state, obs))
        status = "limit"
        for k in range(steps):
            blocks = normal_blocks(state, obs, delta, free)
            for _ in range(10):
                dx, dX = increment(blocks, damping)
                trial = update(state, dx, dX, free)
                C, R, K, X = trial
                if (
                    0.35 < K[0] < 2.0
                    and np.max(abs(K[6:])) < 0.12
                    and np.max(abs(K[1:4])) < 2.0
                    and np.max(abs(K[4:6])) < 0.08
                    and np.all(R[:, 2, 2] > 0.75)
                ):
                    new = loss(residual(trial, obs))
                    if new < val:
                        state = trial
                        damping = max(damping * 0.3, 1e-8)
                        break
                damping *= 8
            else:
                status = "stalled"
                break
            change = (val - new) / val
            val = new
            if change < 1e-8:
                status = "tolerance"
                break
        err = np.linalg.norm(residual(state, obs), axis=1) * L
        record = dict(
            radius=radius,
            steps=k + 1,
            termination=status,
            cost=val,
            median=float(np.median(err)),
            p95=float(np.percentile(err, 95)),
        )
        log.append(record)
        print(record, state[2], flush=True)
    return gauge(state), log, stable


def solve(root):
    start = perf_counter()
    with np.load(root / "tracks.npz") as data:
        obs = observations(data)
        L = int(max(data["shape"]))
        (C, R, K, X), log, stable = fit(obs, len(data["files"]), L)
    i, t, xy = obs
    sel = stable[t]
    obs = (i[sel], np.cumsum(stable)[t[sel]] - 1, xy[sel])
    err = np.linalg.norm(residual((C, R, K, X), obs), axis=1) * L
    rms = np.sqrt(means(obs[1], (err**2)[:, None]).ravel())
    np.savez(root / "bundle.npz", C=C, R=R, K=K, X=X, rms=rms, stable=stable)
    info = dict(seconds=perf_counter() - start, stages=log, intrinsics=K.tolist())
    (root / "bundle.json").write_text(json.dumps(info, indent=2))
    print(info["seconds"], np.percentile(X[:, 2], [0, 1, 5, 50, 95, 99, 100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    solve(parser.parse_args().run)
