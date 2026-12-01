# Image-pair experiment results (full)

## Question and design

This deterministic in-silico study varies geometric overlap, nominal feature density, local motif distinctiveness, and radial distortion. The independent simulation unit is a seeded latent scene. Within each scene, overlap and distortion settings are paired repeated conditions; keypoints and pixels are not treated as replicates.

This run contains 840 image-pair cases and 3360 estimator rows, at 320×320 px. Sparse and dense scenes use 54 px and 36 px lattice spacing. Pattern modes share their seeded low-frequency background, center locations, and per-view noise; only local motif geometry changes. A `unique` center has its own local constellation; `periodic` repeats the same constellation at each center. `n_true_centers_in_overlap` counts center instances that are actually inside both distorted sensor views; the separate identity count is the same as the instance count for unique motifs and at most one for the repeated motif.

Three image-derived estimators use the same detected patch matches: translation RANSAC, homography RANSAC without radial correction, and joint radial-k1 plus homography fitting. Each feature estimator receives a total budget of 900 RANSAC hypotheses. The radial estimator is told whether k1 is shared or opposite-sign and is given the image center and normalization; this model-family label is an explicit prior. The opposite-sign case is deterministic equal-magnitude `k1_B=-k1_A`, not arbitrary independent calibration draws. It does not receive true k1, the crop shift, feature locations, or the common-support mask. The conventional methods receive no distortion parameters. The oracle row is labeled and uses true geometry only for a reference bound.

A post-run audit relabeled the `camera_mode` factor from `independent` to `opposite_sign`; its legacy token remains inside `case_id` so the seeded random draws are reproducible. `camera_mode_label_corrected_post_run` flags those rows. This changed metadata/report wording only; image and estimator values were not recomputed or altered.

Within each replicate, distortion magnitudes reuse the same seeded scene. The sign of view A's coefficient is assigned by replicate parity; view B matches it in the shared condition and opposes it in the two-camera condition. Positive-versus-negative sign comparisons therefore use different scene seeds (unpaired); each sign has five seeds in the full run.

## Distortion and image support

The mapping is `q = p * (1 + k1 * r²)` with `x=(px-cx)/(width/2)`, `y=(py-cy)/(height/2)`, and `r²=x²+y²`; for the square image, the corner radius is √2. The inverse was checked at the sensor corners and the renderer asserts every inverse-mapped sample remains within the padded latent scene. Negative k1 conditions remain on the monotone branch over sensor support.

Geometric overlap settings in this full run are 20%, 50%, 80%. Median visible feature-center instances in shared support by overlap were 20%: 12.0, 50%: 27.0, 80%: 46.5. These are designed center counts, not detected or estimated landmarks.

## Predictions stated before running

- Higher overlap and denser features should increase available correspondences and tend to improve registration, with variation by pattern mode.
- Unique local constellations should yield fewer ambiguous matches than repeated motifs at matched feature spacing and contrast.
- Joint radial estimation should improve geometric registration and recover k1 over the conventional homography baseline when distortion is nonzero and the model assumptions hold; it may not help at zero distortion or when feature matches are insufficient.

## Observed outcomes

- `joint_radial_homography`: n=840; computational success 92.4%; accurate registration (truth-grid RMSE ≤3 px, failures included) 41.0%; solver convergence 99.5%; median RMSE among returned fits 47.3 px; median |k1| error 0.007058; median match precision 37.5%; median photo MAE 0.005197 at coverage 99.8%; fixed-domain photo error 0.0223; median algorithm runtime 0.2272 s.
- `oracle_true_geometry`: n=840; computational success 100.0%; accurate registration (truth-grid RMSE ≤3 px, failures included) 100.0%; solver convergence n/a; median RMSE among returned fits 1.48e-14 px; median |k1| error 0; median match precision 37.5%; median photo MAE 0.001716 at coverage 100.0%; fixed-domain photo error 0.001716; median algorithm runtime 0 s.
- `patch_homography_ransac`: n=840; computational success 91.8%; accurate registration (truth-grid RMSE ≤3 px, failures included) 35.7%; solver convergence 91.8%; median RMSE among returned fits 46.1 px; median |k1| error 0.02; median match precision 37.5%; median photo MAE 0.009533 at coverage 99.6%; fixed-domain photo error 0.02908; median algorithm runtime 0.2163 s.
- `patch_translation_ransac`: n=840; computational success 57.1%; accurate registration (truth-grid RMSE ≤3 px, failures included) 30.1%; solver convergence 57.1%; median RMSE among returned fits 2.17 px; median |k1| error 0.02; median match precision 37.5%; median photo MAE 0.006092 at coverage 97.5%; fixed-domain photo error 0.03113; median algorithm runtime 0.02565 s.

Plot aggregation: registration and accuracy figures restrict to shared same-sign k1, pool nonzero magnitudes 0.008/0.02/0.04 and both coefficient signs, and exclude the opposite-sign two-camera mode. The log-scale RMSE plot reports returned fits only and omits the numerical-zero oracle; the accuracy plot includes failures in its denominator. The match-precision plot focuses on shared |k1|=0.008. All unpooled factors remain in the per-case CSV.

Tentative match correctness and shared support:
- `periodic`: median tentative-match precision 0.0%; median correct/incorrect matches 0.0/11.0; median visible center instances in shared support 24.0; median distinct motif identities there 1.0.
- `unique`: median tentative-match precision 82.4%; median correct/incorrect matches 19.0/4.0; median visible center instances in shared support 24.0; median distinct motif identities there 24.0.

For the homography-only baseline versus joint radial fitting, 771 cases returned both models; the joint method had lower RMSE in 51.9% of those. The accuracy rate above uses every case as the denominator, including failures, with accuracy defined as a valid returned estimate and truth-grid RMSE ≤3 px.

Photometric MAE is computed only on pixels retained by the estimated warp, so it is reported with retained-support coverage. `overlap_photometric_fixed_domain_error` uses the same true-common domain for all methods and charges 1.0 (the maximum normalized intensity error) for each missing sample. This is a coverage-penalized diagnostic, not a physical image MAE. Geometric truth-grid RMSE and accurate-registration rate are the primary outcomes.

The oracle rows use known synthetic distortion and crop translation. Per-case CSV rows preserve correct/incorrect tentative matches, RANSAC inliers, solver convergence, failures, estimated coefficients, runtime, overlap coverage, and error metrics. Summary CSV groups by all design factors and reports medians, quartiles, success and accuracy rates.

## Distortion scale

For this 320 px square sensor the corner displacement is `|k1| × (√2)^3 × (width/2)`: 0 → 0.00 px, 0.008 → 3.62 px, 0.02 → 9.05 px, 0.04 → 18.10 px. k1=0.008 follows the stated half-width normalization used by the reference convention; k1=0.02 and 0.04 are increasingly strong sensitivity/stress conditions.

## Limits

- The images contain synthetic spot constellations, simple bilinear rendering, and low independent per-view noise. They are not real microscopy data or a full optical forward model.
- The detector and descriptor are a small DoG plus normalized image-patch implementation. Results depend on these thresholds and the RANSAC/robust-fit choices.
- The camera-model family is supplied to the radial estimator, and the secondary two-camera condition tests only equal-magnitude opposite signs. This is not arbitrary independent-k1 sampling or a blind model-selection comparison.
- The joint fit allows a homography although the generated ideal motion is translation. The translation RANSAC baseline is included because it matches the simulated stage motion; the homography baseline tests a more flexible common registration choice.
- Photometric similarity can be misleading for repeated texture. It must be read with ground-truth match precision, geometric error, and support coverage.
- This finite deterministic simulation compares these synthetic conditions. It does not prove an optical mechanism or establish transfer to biological samples.

## Reproduction

Software: Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2. Median per-estimator runtime is recorded above; factor-run wall time was approximately 400.0 s (simulation loop, excluding final CSV/figure export).
Exact source/config hashes at execution were not captured. Delivered audited source SHA-256: `4e1a7afe9625aaf0d268f6859db96988af1249fde6feb13234a40dd69f7e1c7a`; delivered config SHA-256: `093b12541ff296f5f10cb5a53b6f8a5d219931b77ad24fbaa62b8a344d2582a1`. After the run, only camera-mode labeling, audit metadata, and report/figure code changed; the image generator and estimator algorithms were unchanged.
Run `python run_experiment.py --pilot` or `python run_experiment.py --full` with the environment described in `README.md`. Seed and all factor values are saved in `config.json`.
