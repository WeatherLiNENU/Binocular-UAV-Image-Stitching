# What the measurements mean

[Run the pipelines](../README.md) · [Adaptive planes](adaptive_projection.md) · [Layered seams](layered_projection.md) · [Joint warp](joint_projection.md)

A low color difference at a seam can occur in a patch of uniform texture even when corresponding features are far apart. A good geometric fit can still put a seam through a window frame. Evaluate the projection, the selected source labels and the rendered image separately.

## Run the checks

Install the optional dependencies and run the regression tests from the repository root. The tests use synthetic inputs and temporary files.

~~~sh
python -m pip install -e ".[seams,test]"
python -m pytest -q
uav-visual-graph --self-test --output outputs/selftest
~~~

After generating the four terrain-based runs in the [quick start](../README.md#quick-start), run the following checks. Use the same original inputs and the same adaptive baseline for both seam refinements.

~~~sh
python tools/check_projection.py outputs/terrain outputs/adaptive/mosaic
python -m stereo_uav.relief.layer_check outputs/layered
python -m stereo_uav.relief.layer_check outputs/joint
python tools/check_structure.py outputs/layered outputs/joint
~~~

| Question | Measurement | Where to look |
|---|---|---|
| Does the model predict an omitted observation? | Distance in original image pixels | `evaluation.json` in the terrain run, `comparison.json` in the other runs |
| Where does the renderer place a common feature? | Distance in canvas pixels between the two inverse solutions | `canvas` in the layered or joint comparisons |
| How much extra bending does the warp introduce? | Maximum distance to each segment's deformed chord | `lines` in `outputs/joint/structure.json` |
| Has a seam improved? | Absolute color disagreement before blending at cuts and on both sides | `seams` in `comparison.json` |
| Did the correction remove coverage? | Pixels lost and gained between masks | `lost` and `gained` in `structure.json` |

## Prediction and placement

The terrain pipeline reserves complete tracks before bundle adjustment. For each reserved track, [the evaluator](../src/stereo_uav/relief/evaluate.py) hides one target feature, intersects the other rays with the surface, averages their horizontal positions and projects the estimate back into the target camera. Long tracks contribute more predictions. Dense matching still sees the images themselves, including the target photograph.

[The layered check](../src/stereo_uav/relief/layer_check.py) reports a depth prediction and an independent calculation of actual canvas placement. The latter uses the saved inverse sampling maps, including local offsets and bilinear interpolation. It solves for the canvas position corresponding to each observed pixel. The inverse must close within 0.05 source pixels. This measurement includes correspondences that the final choice of source may hide.

## Compare the same samples

[check_structure.py](../tools/check_structure.py) requires the same adaptive base, source, grid pitch, canvas origin and dimensions. It checks the union of camera pairs changed by either version. For each pair, `all` includes every common held-out match. The `union` subset includes a match if either version moves either endpoint by more than one canvas pixel relative to the adaptive reference. Both versions are evaluated on that same subset.

Read the median, 95th percentile and worst error together. The `improved1` and `worse1` counts compare the joint warp with the default layered warp using a one-pixel margin. A good median can coexist with larger errors in a few regions.

## Inspect lines and seams

The line check redetects long edges in each rectified source at three samples per fine cell. It follows 17 equally spaced points along each segment. The optimizer uses a different sampling density. The evaluator keeps segments near the active seam with at least half their samples owned by the corresponding source in the baseline. It then maps the same source pixels through each renderer and measures maximum perpendicular distance to the line joining the moved endpoints. This is a test of added bending. It does not establish that edges from different photographs meet at the seam.

[The adaptive comparison](../tools/check_projection.py) holds the original labels fixed for one test and recomputes the fine cut on the original surface for another. Use these to separate a projection change from a seam change. [The seam audit](../src/stereo_uav/relief/audit.py) samples color differences before blending and checks points displaced to both sides of the boundary. Inspect coverage masks and zoom into straight edges, repetitive textures and depth discontinuities before accepting a result.

Generated reports can contain source paths and scene-specific measurements. Keep them in local output directories.
