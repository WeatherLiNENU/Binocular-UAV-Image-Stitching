# When can a local plane replace terrain?

[Terrain](relief.md) · [Layered projection](layered_projection.md) · [Evaluation](validation.md)

A sloping patch can be flatter than the terrain estimate suggests. At a depth discontinuity, a plane fitted to a mixture of points on the ground and roof can be stable yet predict the wrong image location. The adaptive pass checks both the geometry of the fit and its ability to predict points left out of that fit.

~~~sh
python -m stereo_uav.relief.mosaic outputs/terrain outputs/adaptive/mosaic --adaptive consistent
~~~

## Fit in shared coordinates

[adaptive.py](../src/stereo_uav/relief/adaptive.py) selects stable training tracks with bundle RMS below 2.5 source pixels and $|Z|<0.38$. At each candidate center $p_0=(X_0,Y_0)$ it takes the 16 nearest training points in horizontal distance. Let $r$ be the distance to the farthest of these points. Each row of the design matrix is

$$
a_j^\top=\left[(p_j-p_0)^\top/r,\ 1\right].
$$

For a full-rank fit with height vector $Z$,

$$
B=(A^\top A)^{-1},\qquad
\beta=B A^\top Z,\qquad
g=\beta_{1:2}/r,\quad h=\beta_3.
$$

The local surface is $z(p)=h+g^\top(p-p_0)$. Before applying intrinsics and distortion, the plane induces a camera mapping proportional to

$$
H_i=R_i
\begin{bmatrix}
1&0&-C_{ix}\\
0&1&-C_{iy}\\
g_x&g_y&h-g^\top p_0-C_{iz}
\end{bmatrix}.
$$

This formula explains the local geometry. The renderer interpolates height corrections on a shared grid, so a transition between patches need not follow a single homography.

## Predict an observation with one point omitted

The leverage $\ell_j=a_j^\top B a_j$ measures the influence of the observation. Removing point $j$ subtracts $a_j a_j^\top$ from the normal matrix and $a_j Z_j$ from the right-hand side. Substituting the full solution gives the delete-one fit

$$
\beta_{-j}=\beta-\frac{B a_j(Z_j-a_j^\top\beta)}{1-\ell_j}.
$$

For each training track the algorithm chooses two well-separated views by camera-center distance. Write the source ray as $p(z)=a+bz$. Its intersection with the delete-one plane is

$$
z_*=\frac{h_{-j}+g_{-j}^\top(a-p_0)}{1-g_{-j}^\top b}.
$$

Project that intersection into the second camera and measure the distance to the observed feature. Call this error $e_j$ and the error of the same ray intersecting smooth terrain $e_j^0$. Both are in original image pixels. Leaving a point out here excludes it from the local plane only. It can still have contributed to camera estimation. The external validation tracks remain separate.

## Acceptance rules

All policies require a well-conditioned neighborhood, positive depth and a safe ray intersection. The implementation bounds the radius below 0.065, slope norm below 0.22, center leverage below 0.28 and maximum sample leverage below 0.85. The center height must differ from terrain by less than 0.018. More than 72% of the surrounding sweep samples must have confidence above 0.10 and agree with terrain within 0.024. Height and radius thresholds use the [relative coordinate system](relief.md).

| `--adaptive` value | Additional evidence required |
|---|---|
| `consistent` | Median delete-one error below 4 pixels and a drop of more than 0.2 pixels in mean error after clipping each error at 20 pixels |
| `stable` | Maximum change in center height after deleting one point, multiplied by the source long side $L$, below 3 |
| `joint` | Both of the preceding tests |
| `unchecked` | Only the shared geometry and support checks, useful for an ablation |

### Worked example

Suppose a patch passes all shared checks. Its median delete-one error is 2.1 pixels. The clipped mean falls from 3.0 to 2.9 pixels. The plane still fails `consistent` because the gain is only 0.1 pixel. If the clipped mean falls to 2.6 instead, the 0.4-pixel gain passes. These numbers illustrate the rule.

## How the projection changes

Accepted centers vote for a height correction with a finite Gaussian kernel. Sparse support fades the correction toward zero. A slope limiter reduces steep changes between neighboring cells. Each camera then samples the same corrected surface. The values in `weight.png` indicate how strongly the correction contributes, without assigning a probability of correctness.

The adaptive pass also favors views with similar projected footprints on long raised objects. During fine seam selection, the boundary cost combines 65% color disagreement at the cut with 35% smoothed disagreement at adjacent cells. To separate the effect of geometry from the effect of seam placement, see [fixed-seam checks](validation.md).

A single height per horizontal location can still miss a facade. [The next pass](layered_projection.md) tests different depths along individual views. Its `--joint` switch controls a separate [spline optimizer](joint_projection.md).
