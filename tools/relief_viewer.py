"""Package two local mosaics as a tiled offline browser comparison."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TILE = 512


def save(path, image):
    ok, data = cv2.imencode(path.suffix, image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(path)
    data.tofile(path)


def pyramid(source, folder, offset, step):
    folder.mkdir()
    labels = np.load(source / "labels.npy")
    edges = np.zeros(labels.shape, bool)
    for axis in (0, 1):
        other = np.roll(labels, -1, axis)
        changed = (labels != other) & (labels >= 0) & (other >= 0)
        if axis:
            changed[:, -1] = False
        else:
            changed[-1] = False
        edges |= changed
    overlay = np.zeros((*labels.shape, 4), np.uint8)
    overlay[edges] = [62, 88, 255, 255]
    save(folder / "edges.png", overlay)
    layer = cv2.imdecode(np.fromfile(source / "mosaic.png", np.uint8), cv2.IMREAD_COLOR)
    levels = []
    while True:
        h, w = layer.shape[:2]
        idx = len(levels)
        levels.append([w, h])
        for y in range(0, h, TILE):
            for x in range(0, w, TILE):
                tile = layer[y : y + TILE, x : x + TILE]
                save(folder / f"{idx}_{x // TILE}_{y // TILE}.jpg", tile)
        if max(h, w) <= TILE:
            break
        layer = cv2.resize(layer, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    return dict(folder=folder.name, levels=levels, offset=offset, step=step)


def displacement(source, folder):
    """Display sampling motion for the selected label, in original sensor pixels."""
    labels = np.load(source / "labels.npy")
    motion = np.zeros(labels.shape, "f")
    with np.load(source / "offsets.npz") as data:
        for name in data.files:
            k, y, x = map(int, name.split("_")[:3])
            d = np.linalg.norm(data[name], axis=2)
            roi = np.s_[y : y + d.shape[0], x : x + d.shape[1]]
            motion[roi] += d * (labels[roi] == k)
    overlay = np.zeros((*labels.shape, 4), "uint8")
    overlay[motion >= 1] = [215, 200, 20, 100]
    overlay[motion >= 20] = [40, 185, 255, 145]
    save(folder / "motion.png", overlay)
    print("Selected nodes with motion >=1 and >=20 px:", (motion >= 1).sum(), (motion >= 20).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--terrain", action="store_true", help="Compare a rerender with its relief run"
    )
    parser.add_argument(
        "--views", type=Path, help="Optional paired normalized view centers and zooms"
    )
    args = parser.parse_args()
    root = args.run
    old = args.reference / ("mosaic" if args.terrain else "optimized")
    new = root / "mosaic"
    folder = root / "viewer"
    cfg = json.loads((new / "render.json").read_text())
    baseline = json.loads((old / "render.json").read_text())
    source = args.reference if args.terrain else root
    layered = args.terrain and "base" in cfg
    if layered:
        if Path(cfg["base"]).resolve() != old.resolve():
            raise ValueError("Choose the adaptive result used for the layered rerender")
        source = Path(baseline["source"])
    before_offset = [0, 0]
    with np.load(source / "tracks.npz") as data, np.load(source / "surface.npz") as s:
        if args.terrain:
            if Path(cfg["source"]).resolve() != source.resolve():
                raise ValueError("Expected a rerender of this relief run")
            before_offset = ((s["origin"] - baseline["origin"]) * max(data["shape"])).tolist()
        else:
            meta = json.loads((args.reference / "report.json").read_text(encoding="utf8"))
            if meta["components"][0]["files"] != list(data["files"]):
                raise ValueError("Different image order")
        offset = (s["origin"] - cfg["origin"]) * max(data["shape"])
    views = json.loads(args.views.read_text(encoding="utf8")) if args.views else []
    folder.mkdir(exist_ok=False)
    cv2.setNumThreads(4)
    model = dict(
        tile=TILE,
        views=views,
        images=[
            pyramid(
                old, folder / "before", before_offset, baseline["pitch" if args.terrain else "step"]
            ),
            pyramid(new, folder / "after", offset.tolist(), cfg["pitch"]),
        ],
    )
    template = Path(__file__).with_name("relief_viewer.html").read_text(encoding="utf8")
    if layered:
        model["motion"] = True
        displacement(new, folder / "after")
        template = template.replace("上一版 · 局部网格", "上一版 · 自适应地形").replace(
            "新版 · 地形投影", "新版 · 多深度局部投影"
        )
    elif args.terrain:
        template = template.replace("上一版 · 局部网格", "原版 · 平滑地形").replace(
            "新版 · 地形投影", "实验版 · 自适应投影"
        )
    config = json.dumps(model, ensure_ascii=True).replace("<", r"\u003c")
    (folder / "index.html").write_text(template.replace("/*CONFIG*/", config), encoding="utf8")
    print(folder / "index.html")


if __name__ == "__main__":
    main()
