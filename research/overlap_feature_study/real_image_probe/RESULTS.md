# Results: real-image-derived overlap probe

## Question and scope

Does the overlap/feature relationship from the synthetic study still show up when the image texture comes from a real microscopy sample, and how do signed radial warps affect the estimated geometry?

The only image is the public 512 × 512 human-mitosis sample documented in [`README.md`](README.md). It was divided into 240 × 240 tiles. The right tile was shifted horizontally to produce 10%, 25%, 50%, 75%, or 90% nominal overlap. Three vertical regions were used (origins 16, 136, and 256 px). Each tile was bilinearly resampled under a known radial map, `q = p * (1 + k1 * ||p||²)`, with coordinates normalized by the 120 px half-width. Shared-lens cases used the same signed `k1` in both tiles; opposite-sign cases used `k1_a = k1` and `k1_b = -k1`. Tested coefficients were −0.04, −0.008, 0, +0.008, and +0.04. The zero case is included once per crop because the shared and opposite modes are identical there.

This gives 135 pair-condition rows. The three crop regions are repeated measurements from one image, not three independent images or microscope acquisitions.

## Image matching and geometry

Bright blob centers were detected with a Difference-of-Gaussians local maximum filter. Descriptors were mean-centered and standard-deviation normalized 13 × 13 patches. Candidate pairs used a mutual-nearest-neighbor rule and a two-sided descriptor ratio below 0.88. A candidate was called a true correspondence if the known simulated inverse warps mapped both points to within 3 px in the source image.

Three estimators were compared: RANSAC translation and RANSAC homography in observed tile coordinates, plus a radial-aware translation fit. The radial-aware fit was told whether the simulator used shared or opposite-sign camera coefficients; it is therefore a model-informed baseline. Evaluation used a fixed grid in the common source-image region. A returned estimate counted as accurate only if at least 95% of grid points mapped inside the target tile and the grid RMSE was at most 2 px. All conditions, including estimator failures, remain in the denominator of the accuracy fractions.

## Descriptive findings

Across the shared-distortion cases, the median number of true descriptor matches per pair rose from 2 at 10% overlap to 12, 19, 28, and 41 as overlap increased to 25%, 50%, 75%, and 90%. Median tentative-match precision rose from 0.167 to 0.545, 0.778, 0.952, and 0.971. These are medians across five signed coefficients and three crop regions, not independent-sample estimates.

The fraction of all shared-distortion cases meeting the accuracy rule was:

| Overlap | Translation | Homography | Radial-aware translation |
| ---: | ---: | ---: | ---: |
| 10% | 20% | 7% | 20% |
| 25% | 47% | 40% | 80% |
| 50% | 60% | 73% | 100% |
| 75% | 80% | 100% | 100% |
| 90% | 100% | 100% | 100% |

The radial-aware baseline also met the accuracy rule in 17%, 67%, 100%, 100%, and 100% of the opposite-sign cases as overlap rose from 10% to 90%. Its coefficient family was supplied to the fit, so this should not be read as blind model selection.

At 10% overlap, matches were often ambiguous. For the shared `k1=0` condition, two of the three crop pairs returned a homography with four inliers even though only zero or one of those inliers was a true correspondence; their held-out grid coverage was 45% and 89%, and their grid RMSE was about 123 and 145 px. The third crop had enough correct matches and registered accurately. This example shows why an inlier count or successful optimizer return alone does not establish a good stitch.

The radial-aware fit was generally more accurate when enough true matches were available, especially at moderate and high overlap. At the lowest overlap it often failed or had insufficient valid grid coverage. Stronger `|k1|=0.04` conditions also reduced true matches in some crops, and the effect differed by distortion sign. See [`condition_summary.csv`](results/condition_summary.csv) and [`raw_cases.csv`](results/raw_cases.csv) for every condition, including failures and coverage.

![True feature matches and held-out registration error by overlap](results/overlap_feature_metrics.png)

The right-hand plot shows RMSE only for fits that returned finite predictions; it excludes missing fits and does not by itself describe reliability. Use the accuracy fractions above, which count failures in the denominator, to assess that tradeoff.

## Limits

- Every pair comes from a crop of one source image. These are not independently acquired tiles and provide no specimen-to-specimen or instrument-to-instrument replication.
- The simulation adds a known smooth radial warp and bilinear interpolation to the source image. It does not model real camera calibration error, stage uncertainty, motion, parallax, illumination changes, channel effects, or differences between acquisitions.
- The chosen detector and normalized-patch descriptor are one simple baseline. They are not a comprehensive feature-matching benchmark.
- The radial-aware comparator assumes pure translation on a plane and is given the correct shared/opposite model family. It is not the project stitcher and is not an attention method. No attention method was implemented or evaluated.
- These 135 rows are exploratory condition checks over three regions from one image; no significance tests or population claims are appropriate.

## Reproducibility files

- [`run_real_image_probe.py`](run_real_image_probe.py) — deterministic simulator, matching, estimators, evaluation, and output generation.
- [`results/metadata.json`](results/metadata.json) — sample checksum, factor levels, definitions, software versions, and limitations.
- [`results/raw_cases.csv`](results/raw_cases.csv) — all 135 pair-condition rows.
- [`results/condition_summary.csv`](results/condition_summary.csv) — per-condition summaries across the three crop regions.
- [`results/overlap_feature_metrics.png`](results/overlap_feature_metrics.png) — descriptive plot.

## Method guidance

The analysis follows the K-Dense scientific-critical-thinking, experimental-design, and exploratory-data-analysis skills: it names the image as the independent source unit, keeps crop variants paired/descriptive, separates observed matches from interpretation, and reports failures and limits. See Kassis et al. (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*, [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065).
