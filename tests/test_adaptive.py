import numpy as np
import pytest

from stereo_uav.relief import adaptive


def test_plane_delete_one_matches_fresh_fit():
    rng = np.random.default_rng(31)
    A = np.column_stack((rng.normal(size=(16, 2)), np.ones(16)))
    z = rng.normal(size=16)
    _, omitted, _, _ = adaptive.jackknife(A[None], z[None])
    for k in range(16):
        keep = np.arange(16) != k
        expected = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        np.testing.assert_allclose(omitted[0, k], expected, atol=1e-10)


def test_limit_respects_gaps_and_opposite_signs():
    change = np.zeros((60, 80), "f")
    change[4:35, 4:40] = 0.015
    change[4:35, 40:76] = -0.01
    clipped = adaptive.limit(change, 500)
    assert not clipped[change == 0].any()
    assert np.all(abs(clipped) <= abs(change))
    assert clipped.min() < 0 < clipped.max()
    for axis in (0, 1):
        assert abs(np.diff(clipped, axis=axis)).max() <= 0.18 / 500 + 1e-8


def plane_case():
    C = np.array([[-0.13, 0, -0.75], [0.15, 0, -0.75]])
    R = np.tile(np.eye(3), (2, 1, 1))
    K = np.r_[0.75, np.zeros(7)]
    ground = np.zeros((101, 101), "f")
    scene = [], C, R, K, np.array([3956, 5280]), 10, ground, np.array([-50, -50]) / 528
    y, x = np.mgrid[-10:11, -10:11] * 0.005
    X = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, -0.004)])
    src = np.tile(C[0], (len(X), 1))
    slope = (X[:, :2] - src[:, :2]) / (X[:, 2:] - src[:, 2:])
    target = np.ones(len(X), int)
    uv = K[0] * (X[:, :2] - C[1, :2]) / (X[:, 2:] - C[1, 2])
    train = X, src, slope, target, uv, np.full(len(X), 8.0)
    return scene, train


def test_view_consistency_rejects_stable_but_wrong_geometry():
    sc, train = plane_case()
    q = np.ones_like(sc[6])
    d = -0.004 * q
    z, alpha = adaptive.build(sc, train, d, q)
    assert alpha[50, 50] > 0.9
    assert z[50, 50] == pytest.approx(-0.004, abs=1e-6)
    assert z[0, 0] == 0
    wrong = (*train[:4], train[4] + 0.005, train[5])
    assert adaptive.build(sc, wrong, d, q, "stable")[1][50, 50] > 0.9
    for policy in ("consistent", "joint"):
        result, w = adaptive.build(sc, wrong, d, q, policy)
        np.testing.assert_array_equal(result, sc[6])
        assert not w.any()


def test_no_support_and_depth_breaks_leave_terrain_unchanged():
    sc, train = plane_case()
    q = np.ones_like(sc[6])
    for data, depth, confidence in (
        (tuple(a[:10] for a in train), -0.004 * q, q),
        (train, -0.15 * q, q),
        (train, -0.004 * q, q * 0),
    ):
        z, weight = adaptive.build(sc, data, depth, confidence)
        np.testing.assert_array_equal(z, sc[6])
        assert not weight.any()


def test_edge_samples_are_between_correct_neighbors(monkeypatch):
    pytest.importorskip("maxflow")
    from pathlib import Path

    from stereo_uav.relief import mosaic

    y, x = np.mgrid[:10, :10]
    image = np.stack([x, y, x + y], axis=2).astype("uint8")
    monkeypatch.setattr(mosaic, "read", lambda path, mode: image)
    xy = np.stack([x, y], axis=2)[::2, ::2].astype("f")
    f = mosaic.edge_samples(Path("test.png"), xy, np.array([10, 10]))
    np.testing.assert_array_equal(f[:, :, 0], image[::2, ::2])
    np.testing.assert_array_equal(f[:-1, :, 1], image[1:-1:2, ::2])
    np.testing.assert_array_equal(f[:, :-1, 2], image[::2, 1:-1:2])
