"""Fit a regularized terrain proxy while downweighting trees and raised structures."""

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def terrain(depth, confidence, spacing=24):
    # Build one robust estimate per coarse cell.
    h, w = depth.shape
    rows, cols = int(np.ceil(h / spacing)), int(np.ceil(w / spacing))

    def cells(arr, pad):
        a = np.pad(arr, ((0, rows * spacing - h), (0, cols * spacing - w)), constant_values=pad)
        return (
            a.reshape(rows, spacing, cols, spacing).transpose(0, 2, 1, 3).reshape(rows * cols, -1)
        )

    z = cells(depth, 0)
    weight = np.clip(cells(confidence, 0), 0, 0.45) ** 2
    if not np.any(weight > 0.01):
        raise ValueError("No surface region has enough multi-view support")

    def diff(n):
        return sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))

    identity = sparse.eye
    D = sparse.vstack(
        [sparse.kron(identity(rows), diff(cols)), sparse.kron(diff(rows), identity(cols))]
    ).tocsr()
    M = (D.T @ D).tocsc()
    R = 0.12 * M + 0.20 * (M @ M) + 1e-8 * identity(cols * rows)
    # A higher z is lower in the scene. Use a smooth asymmetric robust fit.
    v = np.full(rows * cols, np.median(z[weight > 0.01]))
    for delta in [0.09, 0.04, 0.02, 0.012, 0.010, 0.009, 0.009, 0.009]:
        e = z - v[:, None]
        a = weight * np.where(e < 0, 0.33, 1.0) / (1 + (e / delta) ** 2)
        a *= 10 / (spacing**2)
        v = spsolve(R + sparse.diags(a.sum(1)), (a * z).sum(1))
    size = (cols * spacing, rows * spacing)
    return cv2.resize(v.reshape(rows, cols).astype("f"), size, interpolation=cv2.INTER_CUBIC)[
        :h, :w
    ]
