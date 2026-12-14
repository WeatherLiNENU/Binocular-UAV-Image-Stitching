# Source guide

[Overview and commands](../README.md) · [Registration models](algorithms.md) · [Validation](validation.md)

The distribution name is `binocular-uav-image-stitching`. Import it as `stereo_uav`. Install in editable mode with `python -m pip install -e ".[seams,test]"` from the repository root.

## Follow a terrain mosaic through the code

| Stage | Implementation | Main output |
|---|---|---|
| Orchestration | [relief entry point](../src/stereo_uav/relief/__main__.py) | Run directory and timings |
| Feature matching and tracks | [matching.py](../src/stereo_uav/quality/matching.py), [tracks.py](../src/stereo_uav/relief/tracks.py) | `tracks.npz` |
| Shared-camera bundle adjustment | [bundle.py](../src/stereo_uav/relief/bundle.py) | `bundle.npz` |
| Plane sweep and terrain regularization | [surface.py](../src/stereo_uav/relief/surface.py), [terrain.py](../src/stereo_uav/relief/terrain.py) | `surface.npz` and diagnostic images |
| Local plane selection | [adaptive.py](../src/stereo_uav/relief/adaptive.py) | `mosaic/projection.npz` for adaptive runs |
| Depth at elevated seams | [layers.py](../src/stereo_uav/relief/layers.py), [layer_warp.py](../src/stereo_uav/relief/layer_warp.py) | Per-view depth evidence and candidate decisions |
| Joint warp | [structure.py](../src/stereo_uav/relief/structure.py), [layered.py](../src/stereo_uav/relief/layered.py) | Sampling offsets and updated labels |
| Label selection and final sampling | [seams.py](../src/stereo_uav/relief/seams.py), [mosaic.py](../src/stereo_uav/relief/mosaic.py) | Mosaic, preview, coverage mask and render metadata |
| Measurement | [evaluate.py](../src/stereo_uav/relief/evaluate.py), [audit.py](../src/stereo_uav/relief/audit.py), [layer_check.py](../src/stereo_uav/relief/layer_check.py) | Prediction, placement and seam errors |

[check_projection.py](../tools/check_projection.py) compares local plane policies. [check_structure.py](../tools/check_structure.py) compares the two seam refinements using common correspondences and line segments.

## Other entry points

- [quality](../src/stereo_uav/quality) fits a centered projective transform and a local displacement mesh. The installed command is `uav-quality`.
- [visual_graph](../src/stereo_uav/visual_graph) builds a graph from sequential and retrieved matches, then solves each connected component. Use `uav-visual-graph` or the [original script](../uav_stereo_incremental_visual_graph_global_registration.py).
- [backbone](../src/stereo_uav/backbone) optimizes consecutive stereo blocks. Use `uav-stereo-backbone` or the [original script](../UAV_Binocular_Camera_block_incremental_rigid_stereo_similarity_backbone_core.py). The runtime reads [config.py](../src/stereo_uav/backbone/config.py) directly.

## Local files

Use `data/` for input photographs and `outputs/` for run directories. The repository ignores both. Use a fresh directory for a new run. The visual graph's `--resume-graph` option checks the saved manifest and configuration before reusing a final graph. Moving or changing source files can invalidate the saved solution.

The public preview is a reduced rendering. No input photographs, scene annotations, camera solutions, feature coordinates or experiment logs are needed to run the [tests](../tests).
