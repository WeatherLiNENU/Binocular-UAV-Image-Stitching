# UAV Image Stitching

Build a single mosaic from overlapping aerial photographs or synchronized stereo pairs. The software estimates alignment from image content. For near-nadir imagery, it can change the projection locally where a single terrain surface would split a roofline or misalign a wall.

[Quick start](#quick-start) · [Projection decisions](#how-the-stitcher-chooses-a-projection) · [Stereo methods](#synchronized-stereo) · [Mathematical details](docs/algorithms.md) · [Validation](docs/validation.md)

![Preview of the stitched mosaic with local projection refinement](docs/images/preview.jpg)

*The black border marks areas outside the image coverage. The renderer also writes a mask so that dark image content can be distinguished from empty canvas.*

## How the stitcher chooses a projection

A roof and the ground beside it move by different amounts between views. A warp that aligns the ground can leave a visible step in the roof. A more flexible warp can close that gap but bend a straight edge. The software treats the position of a sample and the choice of photograph as separate decisions.

1. **Estimate the cameras and terrain.** The [terrain solver](docs/relief.md) links features across views, fits camera poses and 3D points, then compares image detail at candidate heights. A smooth terrain surface supplies the reference projection.
2. **Test a local plane.** The [adaptive pass](docs/adaptive_projection.md) removes one nearby training point at a time, fits the plane to the remaining points and predicts where the omitted point should appear in another view. A poorly supported plane leaves the terrain unchanged.
3. **Check depth across views.** The [layered pass](docs/layered_projection.md) examines seams near raised structures. It compares competing depth peaks and checks whether a second camera supports the same surface.
4. **Protect straight edges.** The optional [joint optimizer](docs/joint_projection.md) fits two displacement fields together. It rewards agreement between corresponding points and penalizes bending, abrupt changes in displacement and regressions in other views.
5. **Validate the warp and choose the seam.** Candidates must keep samples inside the sensor, avoid folded cells and reduce color disagreement on a fixed strip. A graph cut then chooses which photograph supplies each side of the seam. The renderer samples the original photographs at full resolution.

The output uses a relative coordinate frame. It has no map projection, surveyed scale or metric elevation. Repetitive textures, moving objects and occlusion can still produce plausible but incorrect alignments.

## Quick start

Install from the repository root with Python 3.10 or newer. The `seams` extra installs PyMaxflow for terrain rendering. The `test` extra installs pytest.

~~~sh
python -m pip install -e ".[seams,test]"
~~~

### One camera, high overlap, near-nadir views

Place the photographs in `data/flight/`. Use images with the same resolution and camera intrinsics. Keep their orientation consistent and use filenames that sort in acquisition order. Use a fresh output directory for each run.

~~~sh
python -m stereo_uav.relief --input data/flight --output outputs/terrain
python -m stereo_uav.relief.mosaic outputs/terrain outputs/adaptive/mosaic --adaptive consistent
~~~

The first command produces a complete terrain mosaic. The second reuses its solution to test local planes and refine seams. To compare the two ways of handling elevated seams, start both runs from the **same adaptive mosaic**.

~~~sh
python -m stereo_uav.relief.layered outputs/adaptive/mosaic outputs/layered
python -m stereo_uav.relief.layered outputs/adaptive/mosaic outputs/joint --joint
python tools/check_structure.py outputs/layered outputs/joint
~~~

`--adaptive joint` combines two tests for a local plane. `--joint` on the layered command enables a different operation, the two-view spline optimizer. The [worked decision example](docs/adaptive_projection.md#worked-example) shows why a low fitting error alone does not justify a different projection.

### Synchronized stereo

Use matching numeric stems in `data/left/` and `data/right/`, for example `000001.png` on both sides. Each command below runs independently.

| Method | When to use it | Command |
|---|---|---|
| [Projective alignment with a residual mesh](docs/quality.md) | A flexible 2D mosaic with a check against the global fit | `uav-quality --left data/left --right data/right --output outputs/mesh` |
| [Incremental visual graph](docs/algorithms.md#1-incremental-visual-graph-with-global-registration) | Earlier views may overlap again and provide loop constraints | `uav-visual-graph --left data/left --right data/right --output outputs/graph` |
| [Similarity backbone](docs/algorithms.md#2-block-incremental-registration-with-a-rigid-stereo-similarity-backbone) | Consecutive stereo pairs with a bounded optimization window | `uav-stereo-backbone --left data/left --right data/right --output outputs/backbone --graphcut` |

The mesh pipeline also accepts one camera through `uav-quality --input data/flight --output outputs/mesh`. The stereo methods register images in 2D. The terrain and layered commands above use multiple views from one camera.

## Inspect a result

For each terrain-based run, look under `mosaic/`.

| File | What it tells you |
|---|---|
| `preview.jpg` | Overall coverage and large discontinuities |
| `mosaic.png` and `mask.png` | Full-resolution image and covered pixels |
| `labels.npy` | Which source owns each cell on the fine grid |
| `render.json` | Canvas geometry and source indices. Layered runs also record candidate scores and reasons for rejection |
| `offsets.npz` | Local changes to the inverse sampling maps in a layered run |

Keep the original files and intermediate directories in place. Saved solutions refer to their inputs by path. Bring your own photographs and keep generated manifests, calibration caches and evaluation reports local.

## Verification and implementation

~~~sh
python -m pytest -q
~~~

The [validation guide](docs/validation.md) explains how to distinguish source-pixel prediction error, canvas misalignment, line bending and seam color differences. The [source guide](docs/repository_layout.md) maps each step to its implementation. For the two original stereo methods, see [method attribution](docs/references.md) and [BibTeX](references.bib).
