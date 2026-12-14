"""Geometry safeguards for optional joint seam optimization."""

import numpy as np
import pytest
from scipy import sparse

pytest.importorskip("maxflow")

from stereo_uav.relief import layer_warp, structure  # noqa: E402


def grid():
    active = np.zeros((120, 128), bool)
    active[60, 30:95] = True
    inside = np.ones_like(active)
    inside[32:49, 20:30] = False
    return structure.Grid(active, inside, 8)


def test_spline_matches_render_grid_and_leaves_fixed_areas_untouched():
    g = grid()
    values = np.random.default_rng(9).normal(size=(g.n, 2))
    dense = g.field(values)
    y, x = np.indices(g.size)
    xy = np.column_stack([x.ravel(), y.ravel()])
    np.testing.assert_allclose((g.basis(xy) @ values).reshape(dense.shape), dense, atol=1e-12)
    assert not dense[32:49, 20:30].any()
    assert not dense[:3].any() and not dense[:, -3:].any()
    assert not g.basis(np.array([[-1, 15], [1000, 1000]])).nnz


def test_line_penalty_ignores_affine_motion_and_detects_bending():
    g = grid()
    lines = np.array([[[64, 80], [96, 80]]])
    B = structure.line_matrix(g, lines)
    yy, xx = np.nonzero(g.ids >= 0)
    affine = np.r_[xx + yy, 2 * xx - 0.1 * yy]
    np.testing.assert_allclose(B @ affine, 0, atol=1e-10)
    assert np.linalg.norm(B @ np.r_[xx, xx**2]) > 1
    assert structure.line_matrix(g, np.empty((0, 2, 2))).shape == (0, 2 * g.n)


def test_joint_gradient_includes_tail_and_shape():
    rng = np.random.default_rng(23)
    x = rng.normal(size=16)
    R = sparse.csr_matrix(rng.normal(size=(5, 8)))
    residual = rng.normal(size=(5, 2))
    terms = {k: (R, residual, np.arange(1, 6), 1.0) for k in ("tracks", "depth", "guard")}
    args = terms, sparse.csr_matrix(rng.normal(size=(4, 16))), R, 6
    loss, grad, parts = structure.energy(x, *args)
    assert parts["guard"] > 0 and loss == pytest.approx(sum(parts.values()))
    h = 1e-6
    delta = np.eye(len(x)) * h
    numerical = [
        (structure.energy(x + d, *args)[0] - structure.energy(x - d, *args)[0]) / (2 * h)
        for d in delta
    ]
    np.testing.assert_allclose(grad, numerical, rtol=1e-5, atol=2e-5)


def test_guard_discourages_regressions_without_rewarding_arbitrary_drift():
    A = sparse.csr_matrix([[1.0, 0.0]])
    terms = {"guard": (A, np.array([[2.0, 0.0]]), np.ones(1), 1.0)}

    def guard(dx):
        x = np.array([dx, 0.0, 0.0, 0.0])
        return structure.energy(x, terms, sparse.csr_matrix((0, 4)), sparse.csr_matrix((0, 2)), 10)[
            0
        ]

    assert guard(-1) == 0 and guard(0.05) == 0
    assert guard(4.1) > 4 * guard(2.1) > 0


def test_forward_inverse_and_noninvertible_rejection():
    y, x = np.mgrid[:50, :60]
    old = np.dstack([x, y]).astype(float)
    shift = np.zeros_like(old)
    shift[..., 1] = 0.1 * y
    result = structure.inverse(old, shift)
    np.testing.assert_allclose(result[..., 1], y / 1.1, atol=0.001)
    np.testing.assert_allclose(result[..., 0], x)
    assert structure.inverse(old, np.ones_like(old)) is None


def test_external_links_share_one_vote_per_track():
    g = grid()
    cameras = np.array([0, 1, 2, 3, 0, 1, 3])
    ids = np.array([0, 0, 0, 0, 1, 1, 1])
    xy = np.column_stack([np.arange(7) + 60, np.full(7, 60)])
    (B, r), (E, other, weights) = structure.track_pairs((0, 1), (cameras, ids, xy), [0, 0], g)
    assert B.shape == (2, 2 * g.n) and E.shape == (6, 2 * g.n)
    np.testing.assert_allclose(weights, [0.5, 0.5, 1, 0.5, 0.5, 1])
    np.testing.assert_allclose(r[:, 0], [-1, -1])
    np.testing.assert_allclose(other[:, 0], [-2, -3, -2, -1, -2, -1])


def test_no_training_support_rejects_before_reading_photos():
    labels = np.zeros((100, 120), int)
    labels[50:] = 1
    mask = np.zeros_like(labels, bool)
    mask[50, 30:70] = True
    empty = (np.array([], int), np.array([], int), np.empty((0, 2)))
    sc = ([], None, None, None, np.array([700, 900]), None, None, None)
    info, result = structure.propose(
        sc, (0, 1), np.s_[0:100, 0:120], 5, mask, labels, empty, mask & False, mask.astype(float)
    )
    assert result is None and info["selected"] == "terrain" and info["reason"] == "tracks"


def test_training_excludes_heldout_unstable_and_large_residuals(tmp_path):
    shape = np.array([600, 800])
    obs = np.tile([399.5, 299.5], (12, 1))
    obs[3:6] = np.nan
    np.savez(
        tmp_path / "tracks.npz",
        test=[False, True, False, False],
        track=np.repeat(np.arange(4), 3),
        cameras=np.tile(np.arange(3), 4),
        xy=obs,
        shape=shape,
    )
    np.savez(tmp_path / "bundle.npz", stable=[True, False, True], rms=[1.0, 5.0])
    C = np.tile([0.0, 0.0, -1.0], (3, 1))
    sc = (
        [],
        C,
        np.tile(np.eye(3), (3, 1, 1)),
        np.r_[0.75, np.zeros(7)],
        shape,
        10,
        np.zeros((75, 95), "f"),
        np.array([-0.5, -0.5]),
    )
    i, t, xy = structure.training(tmp_path, sc, 5)
    np.testing.assert_array_equal(i, [0, 1, 2])
    np.testing.assert_array_equal(t, 0)
    np.testing.assert_allclose(xy, 80)


def test_optimizer_reduces_consistent_pair_disparity():
    g = grid()
    pts = np.array([[50, 55], [62, 60], [75, 56], [80, 63]], float)
    shift = np.array([0.0, 3.0])
    obs = (np.repeat([0, 1], 4), np.tile(np.arange(4), 2), np.vstack([pts, pts + shift]))
    tracks = structure.track_pairs((0, 1), obs, [0, 0], g)
    B = structure.line_matrix(g, np.array([[[46, 60], [87, 60]]]))
    U, args, result = structure.solve(g, (pts, pts + shift, np.ones(4)), tracks, [B, B])
    assert result.success
    A, r = tracks[0]
    assert np.linalg.norm(A @ U.reshape(-1, 2) + r) < np.linalg.norm(r) * 0.2
    assert structure.energy(U.ravel(), *args)[0] < structure.energy(np.zeros(U.size), *args)[0]


def test_no_elevated_pairs_preserve_coverage_and_skip_inversion():
    labels = np.array([[0, -1], [0, 1]])
    new, patches, decisions = layer_warp.plan(None, {}, labels, 5, observations=())
    np.testing.assert_array_equal(new, labels)
    assert not patches and not decisions


def test_committed_seam_cannot_be_recut():
    labels = np.zeros((100, 120), int)
    labels[50:] = 1
    active = np.zeros_like(labels, bool)
    active[50, 30:70] = True
    previous = np.zeros_like(active)
    previous[65, 60] = True
    sc = ([], None, None, None, np.array([700, 900]), None, None, None)
    info, result = structure.propose(
        sc, (0, 1), np.s_[0:100, 0:120], 5, active, labels, (), previous, np.zeros_like(labels)
    )
    assert result is None and info["reason"] == "overlap"


def test_virtual_point_footprints_follow_baseline_and_depth():
    C = np.array([[-0.1, 0.0, -1.0], [0.1, 0.0, -1.0]])
    sc = (
        [],
        C,
        None,
        None,
        np.array([800, 1000]),
        10,
        np.zeros((100, 100), "f"),
        np.array([-0.5, -0.5]),
    )
    active = np.zeros((100, 100), bool)
    active[50, 50] = True
    args = (sc, (0, 1), 5, np.s_[50:150, 50:150], active)
    p, q, w = structure.depth_pairs(*args, np.full(active.shape, 0.2), 10)
    assert w.max() == 1
    np.testing.assert_allclose(p - q, np.tile([10, 0], (len(p), 1)), atol=1e-6)
    assert structure.depth_pairs(*args, np.ones(active.shape), 10) is None
