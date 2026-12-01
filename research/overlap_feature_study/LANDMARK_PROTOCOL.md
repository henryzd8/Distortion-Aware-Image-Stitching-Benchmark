# Oracle-landmark identifiability diagnostic

Working protocol recorded before the full run. This is a controlled simulation, not a preregistered study, a learned-attention implementation, or an end-to-end image-stitching evaluation.

## Question and rival predictions

When two same-lens image tiles share known point correspondences, how do their overlap and the number of matched points affect joint estimation of tile displacement and radial distortion? More independent, spatially distributed matches may help. A rival geometric effect is that nearly identical views provide little leverage for estimating a shared radial warp, even if their relative translation is easy to determine. This diagnostic does not test whether actual features are detected or matched correctly.

## Controlled data

- Render common planar points in two 1024×1024 views with nominal horizontal overlap 10%, 25%, 50%, 75%, 95% or 100%.
- Use a shared, tile-centered distortion `F_k(u) = u * (1 + k * ||u||²)`, with coordinates normalized by the half-width (512 pixels). Test `k = -0.04, -0.008, 0, +0.008, +0.04`; ±0.008 matches the existing benchmark's coordinate convention, whereas ±0.04 are stress conditions. At a normalized corner the corresponding absolute displacement is approximately 11.6 px or 57.9 px, respectively.
- Draw 8, 32 or 128 spatially distributed points that are visible in both views for all tested distortions at a given overlap. Point identities are given to the estimator as an **oracle**; count is controlled independently of area, and smaller sets are nested within larger sets. Reuse random seeds and localization errors across distortion and count settings.
- Add independent zero-mean 0.25-pixel Gaussian localization noise to each coordinate in each view. The simulator contains no illumination variation, moving cells, parallax, calibration-center error, missed detections or false matches.
- At 0% overlap there are no shared points, so a content-only estimate is not attempted. At 100% overlap with identical same-lens poses, shared radial distortion cancels from the correspondence relation; mark `k` unidentifiable rather than presenting an arbitrary estimate.

## Fit and outcomes

Fit horizontal and vertical shift plus a shared radial coefficient with nonlinear least squares and `k` bounded to [-0.05, 0.05], where the radial inverse remains valid across the observed square sensor. Only the two sets of noisy distorted point coordinates and their known correspondences are supplied to the fit; latent positions, true shift, overlap and true `k` are withheld. Initialization comes from the median observed point displacement. The fit predicts the second view in observation space; it is a one-sided approximation that treats the first observed point as an input despite its own measurement noise, not a full errors-in-variables maximum-likelihood fit.

Report absolute coefficient error, displacement error in pixels, and a held-out full-tile warp endpoint RMSE on a noiseless grid. Report optimizer failures and estimates hitting the coefficient bound. A diagnostic Jacobian, calculated with noiseless simulated truth **for evaluation only**, projects the radial parameter's sensitivity away from the unknown translation directions. The norm of its remaining column reflects available local leverage; it is not a confidence interval.

Comparisons at fixed point count isolate the geometry of shared coverage; comparisons across counts characterize idealized extra known matches. They do not identify the effect of feature uniqueness, nor do they prove that increasing overlap improves an end-to-end stitcher. Report descriptive medians over independent simulated seeds, while retaining every case and acknowledging that all values depend on the specified simulator.
