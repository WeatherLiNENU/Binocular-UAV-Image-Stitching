"""Cross-validated local planes on the common, near-nadir mosaic grid."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .bundle import distort, observations, rays
from .evaluate import terrain_prediction

NEIGHBORS = 16


def jackknife(A, h):
    """Return the plane, delete-one planes and leverage for each local design."""
    trans = A.swapaxes(1, 2)
    gram = trans @ A
    inv = np.linalg.pinv(gram, rcond=1e-9)
    gain = inv @ trans
    fit = (gain @ h[..., None])[..., 0]
    leverage = (A * gain.swapaxes(1, 2)).sum(2)
    residual = h - (A @ fit[..., None])[..., 0]
    delta = residual / np.maximum(1 - leverage, 1e-9)
    loo = fit[:, None] - gain.swapaxes(1, 2) * delta[..., None]
    return fit, loo, leverage, inv


def training(root, sc):
    """Use only BA inliers. Pick a wide-baseline pair per track without using pixel errors."""
    _, C, R, K, shape, step, ground, origin = sc
    with np.load(root / "tracks.npz") as data, np.load(root / "bundle.npz") as b:
        i, t, xy = observations(data)
        mask = b["stable"]
        keep = mask[t]
        i, t, xy = i[keep], np.cumsum(mask)[t[keep]] - 1, xy[keep]
        X, rms = b["X"], b["rms"]
    first = np.unique(t, return_index=True)[1]

    def farthest(index):
        dist = np.linalg.norm(C[i] - C[i[index[t]]], axis=1)
        return np.lexsort((-dist, t))[first]

    src = farthest(first)
    dst = farthest(src)
    # Use the same source ray for the terrain comparison as for the plane.
    L = max(shape)
    c, slope = rays(i[src], xy[src], C, R, K)
    pair = np.column_stack((src, dst)).ravel()
    pair_obs = i[pair], np.repeat(np.arange(len(X)), 2), xy[pair]
    baseline = terrain_prediction(pair_obs, C, R, K, ground, origin, L / step)[1::2]
    err = np.linalg.norm(baseline - xy[dst], axis=1) * L
    good = (rms < 2.5) & (abs(X[:, 2]) < 0.38)
    return tuple(a[good] for a in (X, c, slope, i[dst], xy[dst], err))


def assess(sc, train, centers, ids):
    _, C, R, K, shape, *_ = sc
    L = max(shape)
    X, c, slope, target, observed, base_error = train
    # Condition the coordinates in units of neighborhood radius.
    local = X[ids, :2] - centers[:, None]
    radius = np.maximum(np.linalg.norm(local[:, -1], axis=1), 1e-6)
    A = np.concatenate((local / radius[:, None, None], np.ones((*ids.shape, 1))), axis=2)
    fit, loo, leverage, inv = jackknife(A, X[ids, 2])
    grad = loo[:, :, :2] / radius[:, None, None]
    # Ray p(z) = a + b*z intersects z = h + g.(p - center).
    cam, b = c[ids], slope[ids]
    a = cam[..., :2] - b * cam[..., 2:]
    den = 1 - (grad * b).sum(2)
    h = (loo[..., 2] + (grad * (a - centers[:, None])).sum(2)) / np.maximum(den, 0.1)
    P = np.concatenate((a + b * h[..., None], h[..., None]), axis=2)
    j = target[ids]
    q = (R[j] @ (P - C[j])[..., None])[..., 0]
    uv = distort(q[..., :2] / np.maximum(q[..., 2:], 0.05), K)
    error = np.linalg.norm(uv - observed[ids], axis=2) * L
    valid = (
        (radius < 0.065)
        & (np.linalg.eigvalsh(inv)[:, 0] > 1e-8)
        & (inv[:, 2, 2] < 0.28)
        & (leverage.max(1) < 0.85)
        & (np.linalg.norm(fit[:, :2], axis=1) < 0.22 * radius)
        & (den.min(1) > 0.5)
        & (q[..., 2].min(1) > 0.05)
        & ((h - cam[..., 2]).min(1) > 0.05)
    )
    # Sensitivity in equivalent output pixels at the patch center.
    shift = np.max(abs(loo[..., 2] - fit[:, None, 2]), axis=1) * L
    loss = np.minimum(error, 20).mean(1)
    before = np.minimum(base_error[ids], 20).mean(1)
    passed = (np.median(error, axis=1) < 4) & (loss + 0.2 < before)
    return fit[:, 2], valid, shift, passed


def limit(change, s):
    """Shrink steep transitions towards zero without extending the correction footprint."""
    # The minimum envelope with a fixed cost per grid step is Lipschitz.
    # Cap both signs separately, reserving half a step at a sign change.
    bound = 0.18 / s
    kernel = np.ones((3, 3), np.uint8)
    magnitude = abs(change)
    crossing = (cv2.dilate(change, kernel) > 0) & (cv2.erode(change, kernel) < 0)
    magnitude[crossing] = np.minimum(magnitude[crossing], bound / 2)
    for _ in range(int(np.ceil(magnitude.max() / bound))):
        nxt = np.minimum(magnitude, cv2.erode(magnitude, kernel) + bound)
        if np.array_equal(nxt, magnitude):
            break
        magnitude = nxt
    return np.copysign(magnitude, change)


def build(sc, train, depth, confidence, policy="joint"):
    """Interpolate trusted height corrections with compact support and terrain fallback."""
    _, _, _, _, shape, step, ground, origin = sc
    s = max(shape) / step
    stride = max(1, round(0.012 * s))
    y, x = np.mgrid[0 : ground.shape[0] : stride, 0 : ground.shape[1] : stride]
    centers = origin + np.column_stack((x.ravel(), y.ravel())) / s
    if len(train[0]) < NEIGHBORS:
        return ground.copy(), np.zeros_like(ground)
    dist, ids = cKDTree(train[0][:, :2]).query(centers, NEIGHBORS)
    take = np.flatnonzero(dist[:, -1] < 0.065)
    height, valid, shift, passed = assess(sc, train, centers[take], ids[take])
    delta = height - ground[y.ravel()[take], x.ravel()[take]]
    stable = shift < 3
    accept = (
        valid
        & (abs(delta) < 0.018)
        & {
            "stable": stable,
            "consistent": passed,
            "joint": stable & passed,
            "unchecked": True,
        }[policy]
    )
    # Reject depth breaks and unsupported areas. A neighborhood may straddle a roof edge.
    support = (confidence > 0.10) & (abs(depth - ground) < 0.024)
    fraction = cv2.blur(support.astype("f"), (stride * 3 + 1,) * 2)
    accept &= fraction[y.ravel()[take], x.ravel()[take]] > 0.72

    def spread(values):
        field = np.zeros_like(ground)
        field[y.ravel()[take], x.ravel()[take]] = values
        return cv2.GaussianBlur(
            field, (6 * stride + 1,) * 2, stride, borderType=cv2.BORDER_CONSTANT
        )

    mass = spread(accept) * stride**2
    alpha = np.clip((mass - 0.12) / 0.60, 0, 1)
    correction = spread(accept * delta) * stride**2 / np.maximum(mass, 1e-8)
    change = limit(correction * alpha, s)
    actual = np.divide(change, correction, out=np.zeros_like(alpha), where=correction != 0)
    return ground + change, actual
