# Repository layout and migration

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── uav_stereo_incremental_visual_graph_global_registration.py
├── UAV_Binocular_Camera_block_incremental_rigid_stereo_similarity_backbone_core.py
├── src/stereo_uav/
│   ├── relief/
│   │   ├── tracks.py, bundle.py, surface.py, terrain.py
│   │   ├── adaptive.py, layers.py, layer_warp.py, layered.py, layer_check.py
│   │   └── seams.py, mosaic.py, evaluate.py, audit.py, __main__.py
│   ├── quality/
│   │   ├── matching.py, solve.py, mesh.py, render.py
│   │   └── cli.py, replay.py, rerender.py, __main__.py
│   ├── visual_graph/
│   │   ├── models.py, geometry.py, features.py, retrieval.py, graph.py
│   │   ├── optimization.py, metrics.py, rendering.py, reporting.py
│   │   └── pipeline.py, cli.py, selftest.py
│   └── backbone/
│       ├── config.py, models.py, io.py, matching.py, geometry.py
│       ├── initialization.py, similarity.py, projective.py, persistent.py
│       └── rendering.py, reporting.py, pipeline.py, cli.py
├── tests/
├── tools/
│   └── check_projection.py
├── docs/
└── results/
    ├── xinping/
    ├── validation/
    └── visual_graph/
        ├── data/
        ├── mosaics/
        ├── visual_checks/
        └── implementation_report.md
```

The root scripts are compatibility entry points and re-export the corresponding
package APIs. Import new code from `stereo_uav.relief`, `stereo_uav.quality`, `stereo_uav.visual_graph` or
`stereo_uav.backbone`. The implementations remain separate: their edge semantics,
state representations, objectives, and matching policies are not interchangeable.
The published project/distribution name is `binocular-uav-image-stitching`; the
existing `stereo_uav` Python import package and CLI names remain compatibility APIs.

The complete former `uav_stitching/` project, including its code, configuration,
documentation, and generated results, is removed from the repository. The quality
pipeline supports monocular and synchronized stereo inputs. Raw data, local experiments, editor settings, and unrelated
files are excluded by the root allowlist in `.gitignore`.

The archived visual-graph experiment moved from its original output directory to
`results/visual_graph/`. Numerical artifacts and images retain their original contents.
Machine-specific paths inside published CSV/JSON provenance files are sanitized to
portable paths under `data/`, `input/`, or `mosaics/`; this sanitization is not a newly
executed experiment. Saved-graph replay checks input paths, sizes, timestamps, and
algorithm configuration, so archived provenance from a different checkout should not
be used as a replay cache. Run a new experiment in a new output directory instead.

For new work, use `data/left/` and `data/right/` for local inputs and `outputs/` for
generated artifacts. These directories are ignored. Publish only reviewed,
documented results under `results/`. Both CLIs use these portable relative paths as
defaults; explicit `--left`, `--right`, and `--output` arguments are recommended for
reproducibility. No source-code default contains a machine-specific drive or username.

Backbone configuration lives in `src/stereo_uav/backbone/config.py`; runtime modules
read that module directly. Assigning a copied constant on the old compatibility
module is not the supported configuration interface. Use CLI paths or configure
`stereo_uav.backbone.config` before calling `pipeline.run_stitching()`.

Run validation from the repository root:

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python uav_stereo_incremental_visual_graph_global_registration.py --self-test --output outputs/selftest
```

The [Chinese overview](../README.md) and [English guide](../README.en.md) link to the same code and results.
Historical metrics are kept separate from refactor validation in
[`validation.md`](validation.md).
