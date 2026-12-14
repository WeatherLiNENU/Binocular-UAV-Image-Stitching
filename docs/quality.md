# Projective registration with a residual mesh

[Quick start](../README.md) · [Stereo algorithms](algorithms.md#original-stereo-algorithms) · [Code](../src/stereo_uav/quality)

Use this path for 2D registration with one camera or two synchronized streams. It fits a global transform for each image and checks whether adding a local mesh improves alignment. For explicit camera poses and relative terrain, use the [terrain pipeline](relief.md).

~~~sh
uav-quality --input data/flight --output outputs/mono
uav-quality --left data/left --right data/right --output outputs/stereo
~~~

Choose one command. The single-camera loader sorts names naturally. The stereo loader pairs the first numeric group in each filename, skips missing partners and rejects duplicate IDs. Matching numeric stems work across all three stereo methods.

## Pair verification and graph construction

[matching.py](../src/stereo_uav/quality/matching.py) extracts SIFT features, suppresses duplicate positions and applies the RootSIFT transform. It combines sequential neighbors with votes from a shared descriptor index. Each proposed edge must pass reciprocal descriptor tests and a robust homography fit with USAC_MAGSAC.

Verification requires at least 16 inliers and at least 28% support. The convex hull of the inliers must cover at least 2.5% of each image. A local Jacobian test at the correspondence centroid rejects reflected or severely distorted fits. A verified edge supplies point matches to the global solver. Its pairwise homography is not chained into the final mosaic.

## Centered projective solve

[solve.py](../src/stereo_uav/quality/solve.py) subtracts each image center and divides by the median long side. A maximum-support spanning tree supplies initial rotations and translations. For normalized coordinates $(x,y)$ the model is

$$
f_i(x,y)=
\begin{bmatrix} t_x\\ t_y\end{bmatrix}
+\frac{1}{1+gx+hy}
\begin{bmatrix}
a+u & v-b\\
b+v & a-u
\end{bmatrix}
\begin{bmatrix}x\\y\end{bmatrix}.
$$

The initial similarity stage frees rotation, uniform scale and translation. Two robust refinement stages introduce shear $(u,v)$ and perspective $(g,h)$. The first image anchors position and orientation while retaining scale freedom. Priors discourage excessive scale change, shear and perspective without penalizing absolute position. A trial update must lower the objective and satisfy scale, shear and denominator checks.

Each connected component has its own coordinate frame. After the initial fit, the pipeline can discard edges with unusually large median discrepancies and solve the resulting components separately. Check `report.json` for rejected links and separate components.

## Residual displacement and fallback

For each image, [mesh.py](../src/stereo_uav/quality/mesh.py) places a $7\times9$ control mesh in native pixel coordinates. With bilinear basis $B_i$ and control displacement $d_i$, the map becomes

$$
w_i(p)=\pi(H_i\tilde p)+B_i(p)d_i.
$$

Here $\tilde p$ is the homogeneous pixel and $\pi$ divides by the last coordinate. The fit reduces distances between corresponding mapped points while penalizing displacement magnitude and its first and second differences. A scale limit bounds the correction relative to the projective mapping.

[cli.py](../src/stereo_uav/quality/cli.py) sets aside a subset of matches on each verified edge. If the residual mesh increases RMSE on this subset, the component keeps its global transforms and sets all mesh displacements to zero. Because this subset selects the model, its score should be treated as a validation diagnostic. The terrain solver uses a different split, by whole multi-view track.

## Rendering and replay

[render.py](../src/stereo_uav/quality/render.py) inverts the map, balances overlap exposure, selects graph-cut seams with a bounded pixel budget and blends narrowly at the boundary. Each `component_NNN/` directory stores its geometry, mosaic, preview and mask. Use `--megapixels` to limit canvas size and `--seam-pixels` to control the seam solver's working resolution.

To inspect sensitivity to composition order, rerender from the saved geometry. For a single connected component, the second command below performs a separate global source-label selection.

~~~sh
python -m stereo_uav.quality.rerender outputs/mono --reverse --output outputs/reverse
python -m stereo_uav.quality.ownership outputs/mono --output outputs/ownership
~~~

Keep the original photographs in place. If you have already run the incremental visual graph, `python -m stereo_uav.quality.replay outputs/graph/data` compares the saved transforms and a new mesh fit on the graph's unused inlier points. Supply your own graph directory.
