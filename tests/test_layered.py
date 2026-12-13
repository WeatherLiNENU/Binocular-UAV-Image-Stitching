import numpy as np
import pytest

from stereo_uav.relief import layers


def test_transfer_matches_ray_with_unequal_camera_heights():
    a = np.array([8.0, 35.0, -110.0])
    b = np.array([40.0, -4.0, -104.0])
    off = np.array([-6, 9])
    start = np.array([12, 15])
    world = np.array([22.0, 16.0])
    h = -28.0
    uv = layers.zero_plane(world, h, a)
    target = layers.zero_plane(world, h, b)
    M = layers.transfer(start, (None, None, a[:2], a[2]), (None, off, b[:2], b[2]), h)
    np.testing.assert_allclose(M @ np.r_[uv - start, 1], target - off)


def test_competing_depth_peaks_and_disagreement():
    levels = np.arange(11) * 0.005
    stack = np.zeros((11, 1, 2), "f")
    stack[2] = 0.92
    stack[9] = [0.3, 0.91]
    z, q, margin = layers.winner(stack, levels)
    np.testing.assert_allclose(z, 0.01)
    assert margin[0, 1] < 0.02 < margin[0, 0]
    confidence = np.minimum(q, 0.38 + margin)
    assert layers.agree(z, q, z, confidence).tolist() == [[True, False]]
    assert not layers.agree(z, q, z + 0.02, q).any()


def test_small_noisy_regions_are_ignored():
    g = np.zeros((120, 140), "f")
    h = g.copy()
    h[40:80, 40:80] = -0.18
    h[100:103, 100:103] = -0.18
    assert not layers.structures(g, h, g, 500).any()
    a = layers.structures(g, h, np.ones_like(g), 500)
    assert a[50, 50] and not a[101, 101]


def test_projection_guard_detects_fold():
    pytest.importorskip("maxflow")
    from stereo_uav.relief.layer_warp import jacobian_limits

    y, x = np.mgrid[:5, :6]
    grid = np.dstack((x, y)).astype("f")
    active = np.ones_like(x, bool)
    assert jacobian_limits(grid, grid + 5, active) == (1.0, 1.0)
    changed = grid.copy()
    changed[2, 3, 0] -= 2
    assert jacobian_limits(grid, changed, active)[0] < 0


def flat_flight():
    C = np.array([[-0.09, 0, -0.75], [0.0, 0, -0.75], [0.11, 0, -0.75]])
    R = np.tile(np.eye(3), (3, 1, 1))
    K = np.r_[0.75, np.zeros(7)]
    return [], C, R, K, np.array([800, 1000]), 10, np.zeros((100, 100), "f"), np.array([-0.5, -0.5])


def test_depth_prediction_excludes_target_and_falls_back():
    pytest.importorskip("maxflow")
    from stereo_uav.relief.layer_check import hypotheses

    sc = flat_flight()
    c = sc[1]
    xy = -c[:, :2] * 0.75 / (0.75 - 0.15)
    obs = (np.arange(3), np.zeros(3, int), xy)
    maps = {
        k: (np.zeros(2), np.full((200, 200), -0.15, "f"), np.ones((200, 200), "f")) for k in (0, 1)
    }
    ref, pred, valid = hypotheses(sc, maps, obs, 5)
    assert valid.all()
    np.testing.assert_allclose(pred, xy, atol=1e-6)
    corrupt = xy.copy()
    corrupt[1] += [0.9, 0.9]
    _, new, _ = hypotheses(sc, maps, (*obs[:2], corrupt), 5)
    np.testing.assert_allclose(pred[1], new[1], atol=1e-6)
    _, out, active = hypotheses(sc, {0: maps[0]}, obs, 5)
    assert not active.any()
    np.testing.assert_array_equal(out, ref)


def test_grid_audit_interpolates_displacement_at_cut():
    pytest.importorskip("maxflow")
    from stereo_uav.relief.layer_check import sample_grid

    sc = flat_flight()
    uv = np.array([[101.5, 102.0]])
    key = np.array([[0, 1]])
    d = np.zeros((4, 4, 2), "f")
    d[2, 2] = [4, -8]
    zero = sample_grid(sc, uv, key, 5, {})
    shifted = sample_grid(sc, uv, key, 5, {0: [(100, 100, d)]})
    np.testing.assert_allclose(shifted - zero, [[[2, -4], [0, 0]]], atol=1e-4)


def test_no_maps_preserve_labels():
    pytest.importorskip("maxflow")
    from stereo_uav.relief.layer_warp import plan

    old = np.array([[0, 0, 1, 1], [0, 1, 1, -1]])
    new, patches, decisions = plan(flat_flight(), {}, old, 5)
    np.testing.assert_array_equal(new, old)
    assert not patches and not decisions
