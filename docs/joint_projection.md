# Joint optimization of alignment and straight edges

[Projection overview](algorithms.md) · [Depth hypotheses](layered_projection.md) · [Implementation](../src/stereo_uav/relief/structure.py) · [Evaluation](validation.md)

A correction can make a seam look cleaner and still bend a roof ridge. It can also improve the alignment of two photographs while pushing a shared feature away from its position in a third view. The joint mode fits a local warp for each of the two cameras and charges for both effects.

~~~sh
python -m stereo_uav.relief.layered outputs/adaptive/mosaic outputs/joint --joint
~~~

## Unknowns and support

Let $p$ be the location of a source feature on the adaptive canvas. Camera $i$ moves it to $F_i(p)=p+u_i(p)$. Each $u_i$ is a tensor product of cubic B-splines. The one-dimensional basis is

$$
B(x)=\frac{(2-|x|)_+^3-4(1-|x|)_+^3}{6},
\qquad (a)_+=\max(a,0).
$$

A point uses at most four controls in each direction. Coordinates are measured in fine-grid cells. For a source long side of $L$ pixels and a fine-grid pitch of $p_f$ canvas pixels, the control spacing is $s=\max(6,\operatorname{round}(0.026L/p_f))$.

Controls must lie within five spacings of the active seam. The planner fixes a control at zero if its support would approach a third label, an already committed displacement or the edge of the local patch. These conditions limit how far a correction can propagate.

## Objective

Let $U$ contain both displacement grids and $N$ be their total number of free control vectors. The objective in [energy](../src/stereo_uav/relief/structure.py) is

$$
E(U)=5E_{\rm depth}+0.45E_{\rm track}+1.2E_{\rm guard}
+130E_{\rm line}+0.45E_{\rm strain}.
$$

The numbers are implementation weights. The terms use different normalizations, so a larger coefficient alone does not imply a larger contribution. Each entry in `render.json` under `terms` already includes its coefficient.

### Align predicted surfaces and observed features

Both alignment terms use the distance $r=\|F_i(p_i)-F_j(p_j)\|_2$ and the robust loss

$$
\rho_a(r)=2a^2\left(\sqrt{1+(r/a)^2}-1\right).
$$

- **Depth.** Take a candidate 3D point from the [virtual viewpoint](layered_projection.md). Extend each camera ray to the adaptive surface to obtain $p_i,p_j$. Average the loss with $a=0.30s$ over samples within $2s$ of the seam. The Gaussian weight has standard deviation $s/2$.
- **Tracks.** Trace observed feature rays to the adaptive surface. Use stable training tracks whose bundle-adjustment RMS is below 2 source pixels. Average the loss with $a=0.18s$ on shared matches affected by the controls.

The depth term supplies support between sparse features. The feature term checks whether actual correspondences agree with the proposed warp.

### Guard against damage in other views

For each affected training observation, compare its location with observations of the same track in other cameras. The current pair can move. Other cameras stay fixed during this solve. Let $r_0$ be the distance before this correction and $r$ the distance after it. Define

$$
e=\max(0,r-r_0-0.1),\qquad
G(e)=e^2+\frac{e^4}{(0.18s)^2}.
$$

Only increases beyond 0.1 grid cells incur this cost. The fourth power makes a few large regressions harder to conceal in an average. Each observation divides one unit of weight among its outside links. Matches inside the pair that were already less than three cells apart also enter this guard with weight three each. $E_{\rm guard}$ is the weighted mean of $G$.

### Keep long edges straight

The solver detects line segments in each separately rectified view. It samples the image twice per fine cell and keeps segments at least $1.5s$ long. For endpoints $p_0,p_1$, original unit normal $n$ and an interior sample $p_t=(1-t)p_0+tp_1$, the normal residual is

$$
b_t=n^\top\left[u_i(p_t)-(1-t)u_i(p_0)-tu_i(p_1)\right].
$$

The solver samples nine positions including both endpoints. Any affine displacement along the segment gives zero residual. A bow in the middle produces a nonzero residual. For $m$ active constraint rows,

$$
E_{\rm line}=\frac{\sum b_t^2}{\max(N,m)}.
$$

The denominator keeps a small number of segments from dominating a large mesh. This test preserves lines within a single view. It does not match facade edges across photographs or determine what is hidden behind a roof.

### Limit local deformation

For each grid direction $d$, let $\Delta_d$ be a first difference of the control vectors. Include fixed controls at zero.

$$
E_{\rm strain}=
\frac{0.085^2\|U\|_F^2+
\sum_{d\in\{x,y\}}\left(\|\Delta_d U\|_F^2+
0.85^2\|\Delta_d^2 U\|_F^2\right)}{N}.
$$

The three components limit displacement magnitude, rapid spatial change and bending. The separate Jacobian check still applies because a soft penalty alone cannot rule out a fold.

## Solve, invert and accept

1. Reject insufficient support before fitting. The planner requires at least four free control locations per view, four controlled pair matches, a usable line constraint and a valid depth guide.
2. Start with zero displacement. L-BFGS-B uses the analytic gradient and at most 200 iterations. A failed solve or degenerate objective leaves the adaptive mapping in place.
3. Try 100%, 85% and 65% of the fitted displacement. Both the training-track term and total objective must improve. For each destination node $q$, solve $p+u_i(p)=q$ by fixed-point iteration, then evaluate the original inverse camera map at $p$. The residual tolerance is 0.001 grid cells.
4. Apply the shared [sensor, area and appearance checks](layered_projection.md#decide-before-moving-the-cut). Rank the survivors by

$$
S(U)=0.6\,\frac{E(U)}{E(0)}+0.4\,\frac{D(U)}{D(0)}.
$$

Here $D$ is color disagreement on the fixed seam strip. A lower score wins against the unchanged score of one. Only then does a local graph cut select the source pixels. The planner processes seam pairs sequentially and carries accepted training positions forward. It does not optimize every camera in the flight simultaneously.

## Reading a rejected candidate

In `mosaic/render.json`, `space`, `tracks`, `lines` and `depth` identify missing support. `overlap` protects a committed patch. `solver` and `degenerate` identify numerical failures. `geometry` means that the candidate failed to improve both required terms. `inverse` means the sampling map could not be recovered safely. `bounds`, `fold`, `distortion`, `support` and `appearance` come from the final map checks.

Use [check_structure.py](../tools/check_structure.py) to compare two renders on the same sample set. A lower objective measures the evidence available at selection time. It does not guarantee improvement at every unseen point.
