"""Forward spline corrections for straight structures crossing a depth seam.

Coordinates are in fine-grid cells. The optimization sees only training tracks.
The renderer still samples the original files with an inverse map.
"""

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

from ..quality.matching import read
from . import audit, bundle, mosaic
from . import layer_warp as warp


def terrain_points(sc, pitch, centers, slopes):
    """Where do the given rays land in the adaptive mosaic?"""
    _, _, _, _, shape, step, ground, origin = sc
    h = np.zeros(len(centers))
    for _ in range(6):
        xy = centers[:, :2] + slopes * (h[:, None] - centers[:, 2:])
        uv = (xy - origin) * (max(shape) / pitch)
        h = audit.heights(ground, uv * pitch / step)
    return uv


def training(root, sc, pitch):
    with np.load(root / "tracks.npz") as data, np.load(root / "bundle.npz") as ba:
        i, t, xy = bundle.observations(data)
        stable = ba["stable"]
        good = np.zeros_like(stable)
        good[stable] = ba["rms"] < 2.5
        sel = good[t]
    c, slope = bundle.rays(i[sel], xy[sel], *sc[1:4])
    return i[sel], t[sel], terrain_points(sc, pitch, c, slope)


def cubic(x):
    """Centered cardinal cubic B-spline."""
    a = np.maximum(2 - abs(x), 0)
    b = np.maximum(1 - abs(x), 0)
    return (a**3 - 4 * b**3) / 6


class Grid:
    """Compactly supported tensor splines. Disabled controls are fixed at zero."""

    def __init__(self, active, inside, spacing):
        self.size = active.shape
        self.spacing = spacing
        self.y, self.x = [np.arange(0, n, spacing) for n in self.size]
        # Keep the whole 4x4 support off third-party labels and patch borders.
        safe = inside.astype("uint8")
        safe[[0, -1]] = 0
        safe[:, [0, -1]] = 0
        room = cv2.distanceTransform(safe, cv2.DIST_C, 3)
        near = warp.distance(~active) < 5 * spacing
        free = (near & (room > 2 * spacing + 2))[np.ix_(self.y, self.x)]
        self.ids = np.full(free.shape, -1, int)
        self.n = int(free.sum())
        self.ids[free] = np.arange(self.n)

    def basis(self, points):
        pts = points / self.spacing
        dx, dy = np.meshgrid(np.arange(-1, 3), np.arange(-1, 3))
        knots = np.floor(pts).astype(int)[:, None] + np.column_stack((dx.ravel(), dy.ravel()))
        x, y = knots.transpose(2, 0, 1)
        ok = (x >= 0) & (y >= 0) & (x < len(self.x)) & (y < len(self.y))
        index = np.full_like(x, -1)
        index[ok] = self.ids[y[ok], x[ok]]
        row, col = np.nonzero(index >= 0)
        weights = cubic(pts[row] - knots[row, col]).prod(1)
        B = sparse.csr_matrix((weights, (row, index[row, col])), (len(pts), self.n))
        B.eliminate_zeros()
        return B

    def field(self, values):
        controls = np.zeros((*self.ids.shape, 2))
        controls[self.ids >= 0] = values
        y, x = [
            sparse.csr_matrix(cubic((np.arange(n)[:, None] - knots) / self.spacing))
            for n, knots in zip(self.size, (self.y, self.x))
        ]
        return np.dstack([y @ (x @ c.T).T for c in controls.transpose(2, 0, 1)])

    def strain(self):
        # First differences limit shear and scale. Second differences damp bending.
        free = np.flatnonzero(self.ids.ravel() >= 0)
        A = sparse.eye(self.ids.size, format="csr")[:, free]
        terms = [0.085 * A]
        for axis in (0, 1):
            ix = np.arange(self.ids.size).reshape(self.ids.shape)
            a = np.moveaxis(ix, axis, 0)
            first = A[a[1:].ravel()] - A[a[:-1].ravel()]
            second = A[a[2:].ravel()] - 2 * A[a[1:-1].ravel()] + A[a[:-2].ravel()]
            terms.extend([first, 0.85 * second])
        return sparse.vstack(terms, format="csr")


def lines(path, shape, coords, valid, scale, spacing):
    """Long edges in an individually rectified view before blending."""
    mode = (
        cv2.IMREAD_REDUCED_GRAYSCALE_2
        if path.suffix.lower() in (".jpg", ".jpeg")
        else cv2.IMREAD_GRAYSCALE
    )
    image = read(path, mode)
    ratio = (np.array(image.shape[::-1]) / shape[::-1]).astype("f")
    pos = cv2.resize(coords, None, fx=scale, fy=scale)
    gray = cv2.remap(image, (pos + 0.5) * ratio - 0.5, None, cv2.INTER_LINEAR)
    raw = cv2.createLineSegmentDetector().detect(gray)[0]
    if raw is None:
        return np.empty((0, 2, 2))
    segments = (raw.reshape(-1, 2, 2) + 0.5) / scale - 0.5
    length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    segments = segments[length >= 1.5 * spacing]
    x, y = np.rint(segments).astype(int).transpose(2, 0, 1)
    inside = ((x >= 0) & (y >= 0) & (x < valid.shape[1]) & (y < valid.shape[0])).all(1)
    return segments[inside][valid[y[inside], x[inside]].all(1)]


def line_matrix(grid, segments):
    """Normal displacement relative to the chord joining the moved endpoints."""
    t = np.linspace(0, 1, 9)
    d = segments[:, 1] - segments[:, 0]
    normal = d[:, ::-1] * [-1, 1] / np.linalg.norm(d, axis=1)[:, None]
    points = segments[:, :1] + d[:, None] * t[None, :, None]
    B = grid.basis(points.reshape(-1, 2))
    # Remove arbitrary translation and linear displacement along the segment.
    D = np.eye(len(t))[1:-1]
    D[:, 0], D[:, -1] = t[1:-1] - 1, -t[1:-1]
    chord = sparse.kron(sparse.eye(len(d)), D, format="csr") @ B
    nx, ny = np.repeat(normal, len(D), axis=0).T
    A = sparse.hstack([chord.multiply(nx[:, None]), chord.multiply(ny[:, None])], format="csr")
    A.eliminate_zeros()
    return A[np.diff(A.indptr) > 0]


def depth_pairs(sc, pair, pitch, box, active, delta, spacing):
    """Match the two terrain footprints of each virtual-view 3D hypothesis."""
    _, C, _, _, shape, step, ground, origin = sc
    scale = max(shape) / pitch
    low = np.array([box[1].start, box[0].start])
    dist = warp.distance(~active)
    every = max(1, spacing // 5)
    y, x = np.nonzero((dist < 2 * spacing)[::every, ::every])
    y, x = y * every, x * every
    uv = np.column_stack([x, y]) + low
    z = audit.heights(ground, uv * pitch / step)
    Q = np.column_stack([origin + uv / scale, z])
    V = C[list(pair)].mean(0)
    P = Q + (V - Q) * (delta[y, x] / (z - V[2]))[:, None]
    points = []
    for k in pair:
        if np.any(P[:, 2] <= C[k, 2]) or not np.isfinite(P).all():
            return None
        rays = (P[:, :2] - C[k, :2]) / (P[:, 2:] - C[k, 2])
        points.append(terrain_points(sc, pitch, np.broadcast_to(C[k], P.shape), rays) - low)
    w = np.exp(-0.5 * (dist[y, x] / (0.5 * spacing)) ** 2)
    return points[0], points[1], w


def track_pairs(pair, observations, low, grid):
    """Match each training track in the pair and protect its links to other views."""
    cameras, ids, xy = observations
    local = xy - low
    groups = [np.flatnonzero(cameras == k) for k in pair]
    _, a, b = np.intersect1d(ids[groups[0]], ids[groups[1]], return_indices=True)
    p, q = local[groups[0][a]], local[groups[1][b]]
    A = sparse.hstack([grid.basis(p), -grid.basis(q)], format="csr")
    keep = np.diff(A.indptr) > 0
    # Each controlled observation receives equal weight regardless of track length.
    other = np.flatnonzero(~np.isin(cameras, pair))
    blocks, vectors, weights = [], [], []
    for g in groups:
        B = grid.basis(local[g])
        obs = np.flatnonzero(np.diff(B.indptr) > 0)
        by_id = {ids[g[r]]: r for r in obs}
        nbr = other[np.isin(ids[other], ids[g[obs]])]
        rows = np.array([by_id[t] for t in ids[nbr]], dtype=int)
        blocks.append(B[rows])
        vectors.append(local[g[rows]] - local[nbr])
        weights.append(1 / np.bincount(rows)[rows])
    return (A[keep], (p - q)[keep]), (
        sparse.block_diag(blocks, format="csr"),
        np.vstack(vectors),
        np.concatenate(weights),
    )


def energy(value, terms, shape, strain, spacing):
    """Mean robust alignment, one-sided consistency, line and elastic penalties."""
    U = value.reshape(-1, 2)
    grad = np.zeros_like(U)
    parts = {}
    for name, (A, r, weight, strength) in terms.items():
        diff = A @ U + r
        length = np.linalg.norm(diff, axis=1)
        radius = spacing * (0.3 if name == "depth" else 0.18)
        if name == "guard":
            # Do not pull the seam towards a distant viewpoint. Penalize only regressions.
            excess = np.maximum(0, length - np.linalg.norm(r, axis=1) - 0.1)
            # Large regressions should not disappear in a mean over many views.
            tail = (excess / radius) ** 2
            loss = excess**2 * (1 + tail)
            slope = excess * (1 + 2 * tail) / np.maximum(length, 1e-9)
        else:
            factor = np.sqrt(1 + (length / radius) ** 2)
            loss = 2 * radius**2 * (factor - 1)
            slope = 1 / factor
        w = strength * weight / max(1, weight.sum())
        parts[name] = float(w @ loss)
        grad += 2 * (A.T @ (diff * (w * slope)[:, None]))
    v = U.reshape(2, -1, 2).transpose(0, 2, 1).ravel()
    bend = shape @ v
    # A single segment should not dominate a large, weakly constrained mesh.
    line_scale = 130 / max(len(U), len(bend))
    parts["lines"] = float(line_scale * (bend @ bend))
    grad += 2 * line_scale * (shape.T @ bend).reshape(2, 2, -1).transpose(0, 2, 1).reshape(U.shape)
    elastic = strain @ U
    scale = 0.45 / len(U)
    parts["strain"] = float(scale * (elastic**2).sum())
    grad += 2 * scale * (strain.T @ elastic)
    return sum(parts.values()), grad.ravel(), parts


def solve(grid, guide, tracks, line_blocks):
    p, q, weights = guide
    A = sparse.hstack([grid.basis(p), -grid.basis(q)], format="csr")
    (B, residual), (E, neighbor, importance) = tracks
    # Give already aligned points a one-sided guard as well as the robust fit.
    close = np.linalg.norm(residual, axis=1) < 3
    guard = sparse.vstack([E, B[close]], format="csr")
    terms = dict(
        depth=(A, p - q, weights, 5.0),
        tracks=(B, residual, np.ones(len(residual)), 0.45),
        guard=(
            guard,
            np.vstack([neighbor, residual[close]]),
            np.r_[importance, np.full(close.sum(), 3.0)],
            1.2,
        ),
    )
    shape = sparse.block_diag(line_blocks, format="csr")
    strain = sparse.kron(sparse.eye(2), grid.strain(), format="csr")
    args = terms, shape, strain, grid.spacing
    zero = np.zeros(4 * grid.n)
    result = minimize(
        lambda x: energy(x, *args)[:2],
        zero,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-8},
    )
    return result.x.reshape(2, grid.n, 2), args, result


def inverse(coords, shift):
    """Compose the original inverse camera map with the inverse forward spline."""
    y, x = np.nonzero(np.any(shift != 0, axis=2))
    new = coords.copy()
    if not len(x):
        return new
    target = np.array([y, x], dtype=float)
    points = target.copy()

    def sample(field):
        return np.array(
            [map_coordinates(c, points, order=1, mode="nearest") for c in field.transpose(2, 0, 1)]
        )

    for _ in range(30):
        residual = points + sample(shift)[::-1] - target
        if np.max(abs(residual)) < 0.001:
            break
        points -= residual
    else:
        return None
    if np.any(points < 0) or np.any(points.T > np.array(coords.shape[:2]) - 1):
        return None
    new[y, x] = sample(coords).T
    return new


def propose(sc, pair, box, pitch, active, lab, observations, occupied, depth):
    """Optimize a seam pair once, then validate its full and damped inverse maps."""
    spacing = max(6, round(0.026 * max(sc[4]) / pitch))
    grid = Grid(active, np.isin(lab, pair) & ~occupied, spacing)
    record = dict(selected="terrain", controls=grid.n, candidates={})
    # The cut can also change labels outside the nonzero displacement support.
    # Never recut a committed patch using the original unshifted camera maps.
    if np.any(occupied & (cv2.dilate(active.astype("uint8"), np.ones((37, 37), "uint8")) > 0)):
        record["reason"] = "overlap"
        return record, None
    if grid.n < 4:
        record["reason"] = "space"
        return record, None
    low = np.array([box[1].start, box[0].start])
    tracks = track_pairs(pair, observations, low, grid)
    record.update(matches=len(tracks[0][1]), neighbors=len(tracks[1][1]))
    if record["matches"] < 4:
        record["reason"] = "tracks"
        return record, None
    old, blocks = [], []
    for k in pair:
        coords, cost = mosaic.sampled(sc, k, box, pitch)
        valid = np.isfinite(cost)
        old.append((coords, valid))
        segments = lines(sc[0][k], sc[4], coords, valid, 2, spacing)
        blocks.append(line_matrix(grid, segments))
    record["line_constraints"] = sum(B.shape[0] for B in blocks)
    if not record["line_constraints"]:
        record["reason"] = "lines"
        return record, None
    guide = depth_pairs(sc, pair, pitch, box, active, depth, spacing)
    if guide is None or not len(guide[0]):
        record["reason"] = "depth"
        return record, None
    U, args, result = solve(grid, guide, tracks, blocks)
    start, _, terms = energy(np.zeros_like(U).ravel(), *args)
    record.update(iterations=result.nit, baseline=terms, converged=bool(result.success))
    if not result.success:
        record["reason"] = "solver"
        return record, None
    if not np.isfinite(U).all() or not np.isfinite(start) or start <= 1e-6:
        record["reason"] = "degenerate"
        return record, None
    fields = [grid.field(u) for u in U]
    use = np.any((fields[0] != 0) | (fields[1] != 0), axis=-1)
    best = 1.0
    solution = None
    for scale in (1.0, 0.85, 0.65):
        name = f"joint_{scale:g}"
        cost, _, parts = energy(U.ravel() * scale, *args)
        if parts["tracks"] >= terms["tracks"] or cost >= start:
            record["candidates"][name] = {"reason": "geometry", "terms": parts}
            continue
        trial = lab.copy()
        maps = [(a, inverse(a, field * scale), valid) for (a, valid), field in zip(old, fields)]
        if any(b is None for _, b, _ in maps):
            record["candidates"][name] = {"reason": "inverse"}
            continue
        stats, change = warp.check_maps(sc, pair, maps, use, active, trial)
        stats["terms"] = parts
        record["candidates"][name] = stats
        if change is None:
            continue
        score = 0.6 * cost / start + 0.4 * stats["after"] / stats["before"]
        stats["cost"] = score
        if score < best:
            best = score
            record["selected"] = name
            # The next seam may share a camera. Carry the accepted forward
            # positions along, including those outside its own free controls.
            cameras, _, points = observations
            updated = points.copy()
            for k, u in zip(pair, U):
                sel = cameras == k
                updated[sel] += grid.basis(points[sel] - low) @ (u * scale)
            solution = trial, change, use, updated
    return record, solution
