from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from stereo_uav.relief import bundle, evaluate, surface, tracks
from stereo_uav.relief.terrain import terrain


def example():
    C = np.array([[-0.13, 0.0, -0.78], [0.01, -0.04, -0.73], [0.17, 0.11, -0.8]])
    R = Rotation.from_rotvec(
        [[0.04, 0.03, 0.01], [-0.07, 0.01, 0.05], [0.01, -0.05, -0.13]]
    ).as_matrix()
    K = np.array([0.75, -0.10, 0.025, -0.03, 0.0004, -0.0006, 0.004, -0.002])
    X = np.array([[0.08, 0.12, -0.13], [-0.04, -0.17, 0.02]])
    i = np.tile(np.arange(len(C)), len(X))
    t = np.repeat(np.arange(len(X)), len(C))
    state = C, R, K, X
    return state, (i, t, bundle.residual(state, (i, t, np.zeros((len(i), 2)))))


def test_analytic_pose_distortion_and_point_jacobian():
    state, obs = example()
    i, t, _ = obs
    _, A, B = bundle.residual(state, obs, True)
    n = 6 * len(state[0]) + 8
    rng = np.random.default_rng(7)
    for _ in range(3):
        d = rng.normal(size=n)
        dX = rng.normal(size=state[-1].shape)
        a = np.column_stack([d[:-8].reshape(-1, 6)[i], np.tile(d[-8:], (len(i), 1))])
        exact = (A @ a[:, :, None] + B @ dX[t, :, None])[:, :, 0]

        def diff(h):
            return bundle.residual(bundle.update(state, h * d, h * dX, np.arange(n)), obs)

        np.testing.assert_allclose(exact, (diff(1.0e-6) - diff(-1.0e-6)) / 2.0e-6, atol=1.0e-8)


def test_schur_matches_direct_damped_solve():
    state, (i, t, xy) = example()
    obs = i, t, xy + 0.002
    n = 6 * len(state[0]) + 8
    free = np.arange(6, n)
    blocks = bundle.normal_blocks(state, obs, 0.01, free)
    A, B, D, g, h = blocks
    damping = 0.05
    dx, dp = bundle.increment(blocks, damping)
    full = np.block(
        [
            [A, B.toarray()],
            [B.toarray().T, np.block([[D[0], np.zeros((3, 3))], [np.zeros((3, 3)), D[1]]])],
        ]
    )
    expected = np.linalg.solve(full + damping * np.eye(len(full)), -np.r_[g, h])
    np.testing.assert_allclose(np.r_[dx, dp.ravel()], expected, atol=1e-10)


def test_leave_one_out_ignores_the_target_even_when_corrupt():
    (C, R, K, X), (i, t, xy) = example()
    np.testing.assert_allclose(bundle.triangulate(i, t, xy, C, R, K), X, atol=1.0e-9)
    p, points = evaluate.predict((i, t, xy), C, R, K)
    np.testing.assert_allclose(p, xy, atol=1.0e-9)
    np.testing.assert_allclose(points, X[t], atol=1.0e-9)
    corrupt = xy.copy()
    corrupt[1] += [0.03, -0.11]
    p2, _ = evaluate.predict((i, t, corrupt), C, R, K)
    np.testing.assert_allclose(p[1], p2[1], atol=1.0e-10)
    assert np.linalg.norm(p[0] - p2[0]) > 0.01


def test_grid_projection_matches_bundle_and_gauge():
    state, obs = example()
    C, R, K, X = state
    i, t, xy = obs
    shape = np.array([3956, 5280])
    for row, (camera, point) in enumerate(zip(i, t)):
        uv = surface.project_grid(*X[point], C[camera], R[camera], K, shape)
        np.testing.assert_allclose(uv, (shape[::-1] - 1) / 2 + xy[row] * max(shape), atol=0.0003)
    np.testing.assert_allclose(bundle.residual(bundle.gauge(state), obs), 0, atol=1.0e-11)


def test_ambiguous_and_short_tracks_are_rejected():
    cameras = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    xy = np.column_stack([np.arange(9), np.arange(9)])
    links = np.array([[0, 3], [3, 6], [1, 4], [4, 7], [7, 2], [5, 8]])
    i, p, t, length = tracks.connect(cameras, xy, links)
    assert i.tolist() == [0, 1, 2] and p[:, 0].tolist() == [0, 3, 6]
    assert t.tolist() == [0, 0, 0] and length.tolist() == [3]


def test_terrain_downweights_isolated_roof():
    z = np.zeros((83, 112), "f")
    z[30:48, 44:62] = -0.2
    g = terrain(z, np.ones_like(z), spacing=8)
    assert g.shape == z.shape and abs(g).max() < 0.01


def test_smooth_projection_of_flat_ground_and_unsupported_region():
    (C, R, K, X), (i, t, _) = example()
    X[:, 2] = 0
    xy = bundle.residual((C, R, K, X), (i, t, np.zeros((len(i), 2))))
    z = np.zeros((200, 200), "f")
    warped = evaluate.terrain_prediction((i, t, xy), C, R, K, z, np.array([-1.0, -1.0]), 100)
    np.testing.assert_allclose(warped, xy, atol=1e-9)
    with pytest.raises(ValueError, match="multi-view support"):
        terrain(z, z)


def test_alpha_expansion_matches_exhaustive_minimum():
    pytest.importorskip("maxflow")
    from stereo_uav.relief.seams import descriptor, expansion

    rng = np.random.default_rng(8)
    y, x = np.mgrid[:2, :3]
    for _ in range(5):
        imgs = rng.integers(0, 256, (3, 2, 3, 3), dtype=np.uint8)
        patches = np.stack([descriptor(a) for a in imgs])
        colors = patches[:, :, :, 0].astype(float)
        cost = rng.random((3, 2, 3)).astype("f") * 70
        initial = rng.integers(0, 2, (2, 3), dtype=np.int32)
        labels = initial.copy()
        features = patches[labels, y, x].copy()
        unary = cost[labels, y, x].copy()

        def objective(lab):
            result = float(cost[lab, y, x].astype(float).sum())
            for a, b in np.ndindex(2, 3):
                for c, d in [(a + 1, b), (a, b + 1)]:
                    if c >= 2 or d >= 3 or lab[a, b] == lab[c, d]:
                        continue
                    i, j = lab[a, b], lab[c, d]
                    delta = abs(colors[i] - colors[j]).mean(2)
                    result += 0.6 * (3 + 0.5 * (delta[a, b] + delta[c, d]))
            return result

        expansion(labels, unary, features, 2, cost[2], patches[2], 0.6)
        expected = min(
            objective(np.where(np.array(choice).reshape(2, 3), 2, initial))
            for choice in product((False, True), repeat=6)
        )
        assert objective(labels) == pytest.approx(expected, abs=1e-5)
        np.testing.assert_array_equal(features, patches[labels, y, x])


def test_missing_boundary_only_uses_real_valid_views():
    pytest.importorskip("maxflow")
    from stereo_uav.relief.mosaic import restore_coverage

    labels = np.array([[0, 0, 0, 1, 1, -1, -1]], "i")
    valid0 = np.array([[1, 1, 0, 0, 0, 0, 0]], bool)
    valid1 = np.array([[0, 0, 1, 1, 1, 1, 0]], bool)
    images = {k: (np.s_[:, :], None, mask) for k, mask in enumerate([valid0, valid1])}
    restore_coverage(labels, images, 2)
    assert labels.tolist() == [[0, 0, 1, 1, 1, 1, -1]]


def test_seam_samples_at_equal_spacing():
    pytest.importorskip("maxflow")
    from stereo_uav.relief.audit import interfaces

    labels = np.array([[0, 1, -1], [0, 1, -1]])
    uv, k = interfaces(labels, 20, 4)
    assert len(k) == 8 and np.all(k == [0, 1])
    np.testing.assert_allclose(uv[:, 0], 10)
    np.testing.assert_allclose(np.diff(np.sort(uv[:, 1])), 5)
