# Terrain projection from overlapping photographs

[Overview](../README.md) · [Local planes](adaptive_projection.md) · [Depth at seams](layered_projection.md) · [Joint optimization](joint_projection.md)

A homography can align one plane across views. On sloping ground, a single plane can leave a systematic displacement that changes across the image. The terrain pipeline estimates a height at each horizontal location, then traces the corresponding 3D point back into each camera.

## Input and coordinates

~~~sh
python -m stereo_uav.relief --input data/flight --output outputs/terrain
~~~

Use a single camera with consistent intrinsics, resolution and orientation. At least three images are required. High overlap and connections across adjacent passes help constrain the reconstruction. The decoder ignores EXIF orientation. File order supplies candidate neighbors. The pose solver uses pixel correspondences without GPS or flight telemetry.

Let $L$ be the original long side in pixels. Subtract the image center $((W-1)/2,(H-1)/2)$ and divide by $L$ before fitting. The world $Z$ axis points down. A raised surface has a smaller $Z$ than the ground beneath it.

## From keypoints to tracks

[Feature extraction](../src/stereo_uav/quality/matching.py) transforms SIFT descriptors by L1 normalization followed by a square root. A shared descriptor index proposes revisits in addition to sequential neighbors. Each keypoint returns to native sensor coordinates before registration.

[Track construction](../src/stereo_uav/relief/tracks.py) checks nearest neighbors in both directions. A RANSAC similarity tests the dominant motion. The wider subsequent distance gate retains points with plausible parallax. This distinction matters at roof edges, where a strict single-plane filter could remove the observations needed to infer height.

The algorithm links matched keypoints into connected components. A valid track spans at least three cameras and contains at most one keypoint per camera. The solver requires at least 50 such tracks. It reserves one fifth of the complete tracks, rounded down, before fitting cameras. The [validation guide](validation.md) explains what this split tests.

## Camera model and bundle adjustment

For point $X_t$ and camera $i$, let $C_i$ be the camera center and $R_i$ the world-to-camera rotation. The normalized image residual is

$$
q_{it}=R_i(X_t-C_i),\qquad
e_{it}=\mathcal D_K\left(\frac{q_{it,x}}{q_{it,z}},\frac{q_{it,y}}{q_{it,z}}\right)-x_{it}.
$$

$\mathcal D_K$ applies three radial coefficients, two tangential coefficients, focal scale and principal-point offset. With nearly parallel viewing directions, focal length and scene depth are difficult to separate. The solver fixes $f/L=0.75$ and estimates distortion and principal point in stages. Treat this focal value as a modeling assumption.

[Bundle adjustment](../src/stereo_uav/relief/bundle.py) initializes the layout from a spanning tree and triangulates tracks from their rays. In each stage it penalizes the norm of $L e_{it}$ with the robust loss

$$
\rho_\delta(r)=2\delta^2\left(\sqrt{1+(r/\delta)^2}-1\right).
$$

The scale $\delta$ decreases through 55, 9, 2 and 1.5 source pixels. Before the final stage the solver keeps tracks with RMS error below 4 pixels and requires at least 20 retained observations in each view. Analytic Jacobians form a damped normal system. Eliminating the independent 3D point blocks by a Schur complement leaves a smaller camera system. The solver accepts a step only when it lowers the loss and passes camera plausibility checks.

The final coordinate convention aligns the mean optical axis with $+Z$, takes the first image as the heading reference and scales the median scene distance to the normalized focal length. These choices set the coordinate frame and leave physical scale unknown.

## Height sweep and smooth terrain

[Surface estimation](../src/stereo_uav/relief/surface.py) rectifies each view onto $Z=0$ and normalizes local contrast. Moving a rectified location $p_i$ along its ray to a trial height $h$ gives

$$
P_{xy}(h)=C_{i,xy}+\left(1-\frac{h}{C_{i,z}}\right)(p_i-C_{i,xy}).
$$

At a fixed height, this is a scale about the camera footprint. The sweep compares detail across views in local windows. A prior from the median height of nine nearby reliable 3D points discourages isolated peaks. The solver interpolates around the winning score and uses the prior when the score falls below 0.09.

The raw sweep also contains trees and buildings. [Terrain fitting](../src/stereo_uav/relief/terrain.py) reduces the weight of observations above the current surface and limits the influence of large residuals. Let $D$ collect horizontal and vertical first differences and $M=D^\top D$. Each reweighted solve adds $0.12M+0.20M^2$ and a small diagonal stabilizer. This favors a continuous ground surface and leaves sharp height changes for a separate [local depth test](layered_projection.md).

## Choosing the source and rendering

For each canvas point $(X,Y)$, [the renderer](../src/stereo_uav/relief/mosaic.py) projects $(X,Y,g(X,Y))$ into the source images. It excludes invalid sensor locations and favors central views. A long raised structure can receive a preference for one view so that a seam is less likely to cut it in half.

[Coarse graph cuts](../src/stereo_uav/relief/seams.py) trade the cost of using a particular view against the color change when neighboring cells use different views. A finer two-label cut then adjusts each shared boundary. With the default surface step of 10 canvas pixels, coarse and fine label spacings are 20 and 5 pixels respectively.

The renderer interpolates the inverse coordinates, reads color from the original files and blends across a narrow boundary. It writes `mosaic.png`, `preview.jpg`, `mask.png`, the label fields and `render.json` under `mosaic/`. The current renderer rejects canvases with either dimension at least 32,767 pixels. Reducing `--side` changes feature extraction resolution and does not directly limit final canvas size.

Keep `tracks.npz`, `bundle.npz` and `surface.npz` with the run. To repeat only seam selection and rendering, use a new destination.

~~~sh
python -m stereo_uav.relief.mosaic outputs/terrain outputs/reblend --strength 2.1
~~~
