import json
import sys

import cv2
import numpy as np
import pytest

from stereo_uav.quality.cli import main
from stereo_uav.quality.matching import Edge, inputs
from stereo_uav.quality.mesh import basis, errors, fit_mesh, limit_field
from stereo_uav.quality.render import balance, inverse_map, merge
from stereo_uav.quality.rerender import main as rerender
from stereo_uav.quality.solve import components, evaluate, matrices, project, safe, solve
from stereo_uav.visual_graph.features import write_image


def test_alpha_expansion_matches_exhaustive_search():
    pytest.importorskip("maxflow")
    from stereo_uav.quality.ownership import expand

    labels = np.array([[0, 1, 2], [0, 1, 0]], int)
    energy = np.array([[0.3, 0.7, 0.1], [0.2, 0.5, 0.8]])
    cost = np.array([[np.inf, 0.3, 0.1], [0.8, 0.1, 0.9]])
    weight = np.array([[0.1, 0.2, 0.4], [0.7, 0.3, 0.4]])

    def objective(ids, unary):
        result = unary.sum()
        for axis in (0, 1):
            penalty = 0.5 * (weight + np.roll(weight, -1, axis=axis))
            result += (
                np.take(penalty, range(ids.shape[axis] - 1), axis=axis)
                * (np.diff(ids, axis=axis) != 0)
            ).sum()
        return result

    possible = []
    for i in range(64):
        change = ((i >> np.arange(6)) & 1).reshape(2, 3).astype(bool)
        possible.append(objective(np.where(change, 2, labels), np.where(change, cost, energy)))
    expand(labels, energy, weight, 2, cost)
    assert objective(labels, energy) == pytest.approx(min(possible))


def test_centered_jacobian_and_native_conversion():
    p = np.array([[0.94, 0.37, 0.01, -0.02, 5.0, -7.0, 0.1, -0.2]])
    c = np.array([[319.5, 239.5]])
    x = np.array([[0.23, -0.3], [0.15, 0.12]])
    ids = np.zeros(2, int)
    y, J = evaluate(p, ids, x, True)
    for k in range(8):
        step = np.eye(8)[k : k + 1] * 1e-6
        numeric = (evaluate(p + step, ids, x) - evaluate(p - step, ids, x)) / 2e-6
        np.testing.assert_allclose(numeric, J[:, :, k], atol=1e-8)
    np.testing.assert_allclose(project(matrices(p, c, 640), ids, x * 640 + c), y * 640 + c)
    p[0, 6] = -3.0
    assert not safe(p, c / 640)


def test_turn_and_disconnected():
    s = np.tile([480, 640], (3, 1))
    a = np.random.default_rng(5).uniform([80, 100], [550, 400], (150, 2))
    e = Edge(1, 0, np.array([700.0, 480.0]) - a, a)
    groups = list(components(3, [e]))
    assert [len(ids) for ids, _ in groups] == [2, 1]
    H, _ = solve(s[:2], [e])
    assert errors(s[:2], [e], H).max() < 1e-6
    np.testing.assert_allclose(H[1], [[-1, 0, 700], [0, -1, 480], [0, 0, 1]], atol=1e-7)


def test_mesh_generalizes_and_inverse_is_consistent():
    s = np.tile([480, 640], (2, 1))
    H = np.tile(np.eye(3), (2, 1, 1))
    x = np.random.default_rng(0).uniform([10, 10], [620, 470], (1200, 2))
    y = x + 4 * np.sin(x / 115.0)
    train, test = [Edge(0, 1, a, b) for a, b in zip(np.split(x, 2), np.split(y, 2))]
    D = fit_mesh(H, s, [train])
    assert np.mean(errors(s, [test], H, D)) < 0.2 * np.mean(errors(s, [test], H))
    xy = inverse_map(H[0], D[0], s[0], (640, 480))
    uv = x[:100].astype(int)
    native = xy[uv[:, 1], uv[:, 0]]
    B = basis(s, np.zeros(len(uv), int), native, D.shape[1:3])
    np.testing.assert_allclose(native + B @ D.reshape(-1, 2), uv, atol=0.08)
    assert abs(limit_field(H, s, 1e5 * D)).max() <= 32.0


def test_order_stereo_and_duplicates(tmp_path):
    left, right = [tmp_path / name for name in ("left", "right")]
    for folder in (left, right):
        folder.mkdir()
        for k in [11, 2]:
            (folder / f"Image{k}_L.png").touch()
    assert inputs(left)[0][0].name == "Image2_L.png"
    paths, cameras = inputs(None, left, right)
    assert cameras == 2 and paths[1].parent == right
    (left / "0002.png").touch()
    with pytest.raises(ValueError, match="duplicate"):
        inputs(None, left, right)


def test_balance_does_not_blur_texture():
    a = np.random.default_rng(3).integers(30, 200, (200, 300, 3), dtype=np.uint8)
    b = a + 23
    overlap = np.full(a.shape[:2], 255, "uint8")
    np.testing.assert_allclose(balance(a, b, overlap, 1.0), a, atol=1)


def test_revisit_can_replace_broad_highlight_inside_existing_coverage():
    old = np.full((260, 260, 3), 83, np.uint8)
    new = old.copy()
    old[80:160, 80:160] = 245
    mask = np.full(old.shape[:2], 255, np.uint8)
    merge(old, mask.copy(), new, mask, 10000)
    assert old[120, 120].max() < 150
    assert old[10, 10].min() == 83


def test_cli_known_translation_and_black_pixels(tmp_path, monkeypatch):
    src = tmp_path / "航拍"
    target = tmp_path / "output"
    src.mkdir()
    image = np.random.default_rng(42).integers(0, 256, (360, 900, 3), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (3, 3), 0.7)
    image[60:100, 40:110] = 0
    for k in range(3):
        write_image(src / f"{k}.png", image[:, 150 * k : 150 * k + 600])
    monkeypatch.setattr(sys, "argv", ["quality", "--input", str(src), "--output", str(target)])
    assert main() == 0
    report = json.loads((target / "report.json").read_text(encoding="utf-8"))
    assert len(report["components"]) == 1
    comp = target / "component_000"
    geom = np.load(comp / "geometry.npz")
    np.testing.assert_allclose(geom["H"][:, 0, 2], [0.0, 150.0, 300.0], atol=0.25)
    mask = cv2.imdecode(np.fromfile(comp / "mask.png", np.uint8), 0)
    assert mask[80, 80] == 255 and np.count_nonzero(mask) > 899 * 359
    with pytest.raises(SystemExit):
        main()
    reverse = tmp_path / "reversed"
    monkeypatch.setattr(
        sys, "argv", ["rerender", str(target), "--output", str(reverse), "--reverse"]
    )
    rerender()
    m = cv2.imdecode(np.fromfile(reverse / "component_000/mask.png", np.uint8), 0)
    np.testing.assert_array_equal(mask, m)
    assert json.loads((reverse / "render.json").read_text())["canvases"][0]["reverse"]
