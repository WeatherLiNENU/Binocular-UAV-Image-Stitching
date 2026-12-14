# Depth-dependent projection at a seam

[Adaptive planes](adaptive_projection.md) · [Joint spline alternative](joint_projection.md) · [Evaluation](validation.md)

A single height at each horizontal coordinate is useful on terrain. At the edge of a raised object, two cameras may see different surfaces along nearby rays. The layered pass searches for depth in each camera and checks whether another view supports the result before moving the seam.

~~~sh
python -m stereo_uav.relief.layered outputs/adaptive/mosaic outputs/layered
~~~

The command needs the previous adaptive result, its terrain solution and the source images. It detects raised regions from the height difference between the dense sweep and smooth terrain. It does not require building boxes, semantic labels or a manually chosen camera pair.

## Test depth in each view

In [layers.py](../src/stereo_uav/relief/layers.py), $p_i$ denotes a ray's intersection with the rectification plane $Z=0$. At candidate height $h$, the corresponding point and its location in a second rectified camera are

$$
P_{xy}(h)=C_{i,xy}+(1-h/C_{i,z})(p_i-C_{i,xy}),
\qquad
p_j(h)=C_{j,xy}+\frac{P_{xy}(h)-C_{j,xy}}{1-h/C_{j,z}}.
$$

The sweep steps through relative height in increments of 0.0025. For up to four nearby views, it compares contrast-normalized signals $A,B$ in a $9\times9$ window. Angle brackets denote a local mean.

$$
s=\frac{2\langle AB\rangle}{\langle A^2\rangle+\langle B^2\rangle+0.025}.
$$

The two best nonnegative scores give $S=0.4s_1+0.6s_2$ with $s_1\ge s_2$. Giving the second score more weight limits the influence of one accidental match.

1. Refine the peak by parabolic interpolation. Compare it with the strongest competing peak more than 0.016 relative height units away.
2. Require a score of at least 0.47 and a lead of at least 0.09 over that competitor. Reject a peak on the search boundary or one more than 0.009 away from the local median.
3. Transfer the point into another view. Both depths must pass the confidence threshold and differ by less than 0.008.

These tests can flag ambiguity on repetitive textures or at an occlusion. They cannot establish complete visibility or reconstruct an independent vertical facade.

## Put both views on a common canvas

[The warp planner](../src/stereo_uav/relief/layer_warp.py) uses a virtual camera center $V=(C_i+C_j)/2$. It projects supported samples into that view, keeps the frontmost surface where samples collide, fills small gaps and reduces the correction near third-party labels.

Let $Q=(x,y,g)$ be a point on the adaptive terrain and let $\Delta$ be the amount by which a candidate surface sits above it. Because $Z$ points down, moving along the virtual ray gives

$$
Q'=Q+\frac{\Delta}{g-V_z}(V-Q),\qquad Q'_z=g-\Delta.
$$

Project $Q'$ through each camera's pose and distortion model to get two source coordinates. At $\Delta=0$ the reference mapping is unchanged. The default planner tries a spatially varying depth field and, when supported, a flatter roof hypothesis. The optional [joint mode](joint_projection.md) uses the depth field to guide a pair of splines instead.

## Decide before moving the cut

The planner measures the old and proposed projections on **the same strip** around the original seam. If a new seam were free to avoid a difficult region during this comparison, a poor projection could win just by hiding the error.

| Test | Rejection condition |
|---|---|
| Sampling | A required coordinate leaves the usable image area or becomes nonfinite |
| Local geometry | A checked bilinear cell folds, or a corner's new-to-old Jacobian determinant ratio leaves $[0.48,1.65]$ |
| Common support | Fewer than 50 valid grid sites remain in the comparison strip |
| Appearance | The new mean disagreement is at least 90% of the previous mean |

The appearance score $D$ averages absolute channel differences at grid nodes and edge midpoints, clipping each channel-averaged difference at 80. Among valid default hypotheses, the lower score wins.

$$
E_{\rm candidate}
=\frac{D_{\rm new}}{D_{\rm old}}+
\frac12\max\left(\log J_{\max},-\log J_{\min}\right).
$$

The Jacobian ratio limits area change. A shear can preserve area while bending a long edge, which motivates the explicit line term in the joint optimizer.

If no candidate passes, the adaptive projection stays in place. Otherwise a narrow graph cut reassigns the two source labels locally. The renderer checks fine-grid coverage, saves displacements in `mosaic/offsets.npz` and samples the original files. In `mosaic/render.json`, read `decisions[].selected` for the winner. A candidate marked `accepted` passed the checks but may have lost to a lower-cost alternative. The label `terrain` means the input adaptive mapping was retained.
