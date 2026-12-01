# Can overlap and distinctive features improve distortion-aware stitching?

Exploratory simulation report · 2 December 2026

## Main finding

The experiments support a **conditional** version of the proposed idea. In these simulations, larger overlaps usually exposed more correctly matched structures, and distinctive local patterns were much easier to match than repeated patterns. But more overlap did not automatically resolve ambiguous repetition, and nearly identical views could be less informative for estimating a shared radial distortion when the number of known matches was held fixed.

These are simulation results for the particular image generator, feature matcher, estimators and settings described below. They do not prove the effect for all microscopy systems, nor do they evaluate a learned attention model.

## Relationship to the three papers

| Paper | What it actually studies | Relevance here |
|---|---|---|
| [Cang et al., DistortCorrect Stitcher](https://www.biorxiv.org/content/10.1101/2024.10.28.620720v1), 2024 preprint | Iterative microscopy stitching and optical-distortion correction using overlapping tiles. | The motivating stitching problem. This repository's implementation is a documented reimplementation, not an official release. |
| [Kang et al., cross-reference attention](https://doi.org/10.1093/jcde/qwag041), 2026 | Combines aligned reference features for blood-cell **super-resolution**; it is not a geometric tile stitcher. | Inspires the idea of using information shared between images. The present simulations contain no learned attention, so they do not test this model. |
| [Chen et al., zero-overlap stitching](https://doi.org/10.1016/j.optlaseng.2026.109968), 2026 | Uses motorized-stage placement and flat-field/boundary-intensity compensation without spatial warping. | A reminder that stage and photometric priors can be useful even without overlap; this differs from recovering an unknown geometric match from common pixels. |

The two 2026 papers cite the 2024 preprint; a citation does not mean that they implement or directly extend the same algorithm. The focused [literature note](LITERATURE.md) gives additional sources and boundaries.

## Experiment 1: rendered image pairs

We generated 840 paired synthetic images from controlled spot constellations: 20%, 50% and 80% nominal horizontal overlap; sparse and dense features; individually varied versus identical repeated local motifs; and zero, weak and stronger signed radial distortions. The weak level `|k1|=0.008` follows the benchmark's half-width normalization; `0.02` and `0.04` are stronger sensitivity tests. A shared-lens condition and an opposite-sign, equal-magnitude two-camera stress condition were evaluated. Ten scene seeds were used for each pattern/density setting. Positive and negative signs use different seed subsets and are not a paired sign comparison.

The methods were a patch-matching translation fit, patch-matching homography and a joint radial/homography fit. Each used the same putative matches and 900 RANSAC hypotheses; the radial method also ran nonlinear optimization and was told the correct shared-versus-two-camera model family. A fourth, explicitly labeled oracle used true geometry. We used hidden simulated truth to score matches and held-out geometry, not as input to the methods. Pattern comparisons share the seeded background and sensor noise, but RANSAC's random draws are keyed by case and are not identical across pattern variants.

For the **shared-lens, benchmark-scale `|k1|=0.008` condition**, the table combines sparse and dense cases: 10 seeds for each density, or 20 simulated image pairs per row. A match was correct within 3 px of the true correspondence. A returned model was counted accurate only if its held-out common-region grid RMSE was at most 3 px; failed fits remain in the denominator.

| Overlap | Local pattern | Median correct matches | Median false matches | Joint models returned | Joint models accurate |
|---:|---|---:|---:|---:|---:|
| 20% | Distinctive motifs | 6 | 8.5 | 20/20 | 6/20 |
| 50% | Distinctive motifs | 18.5 | 4 | 20/20 | 20/20 |
| 80% | Distinctive motifs | 38.5 | 1 | 20/20 | 20/20 |
| 20% | Repeated motifs | 0 | 19.5 | 20/20 | 0/20 |
| 50% | Repeated motifs | 0 | 24 | 20/20 | 0/20 |
| 80% | Repeated motifs | 0 | 18.5 | 20/20 | 0/20 |

Across all shared-lens distortion levels, the joint estimator's accurate-fit counts were:

| Overlap and pattern | `k1=0` | `|k1|=0.008` | `|k1|=0.02` | `|k1|=0.04` |
|---|---:|---:|---:|---:|
| 20%, distinctive | 10/20 | 6/20 | 8/20 | 10/20 |
| 50%, distinctive | 20/20 | 20/20 | 20/20 | 20/20 |
| 80%, distinctive | 20/20 | 20/20 | 20/20 | 20/20 |
| 20%, repeated | 0/20 | 0/20 | 0/20 | 0/20 |
| 50%, repeated | 1/20 | 0/20 | 0/20 | 0/20 |
| 80%, repeated | 2/20 | 0/20 | 0/20 | 0/20 |

The nonzero columns combine positive and negative coefficients, assigned to different seed subsets; they are not separate paired sign comparisons. The high-distortion columns are stress tests. These descriptive counts do not establish a monotonic effect of distortion magnitude.

The constructed repeated motif is an intentionally difficult ambiguity case, not a model of every repeated biological structure. It shows why returning a model or reporting many RANSAC inliers is insufficient evidence of a correct alignment. A density example is also conditional: at 20% overlap with distinctive motifs, the denser setting had a median of 9 correct matches and 6/10 accurate joint fits; the sparse setting had 3.5 matches and 0/10 accurate fits. At 50% both distinctive settings had 10/10 accurate fits, illustrating that the benefit can saturate in this example.

More model flexibility did not always help. In the same 20%-overlap, distinctive-pattern, shared-`|k1|=0.008` condition, the translation-only baseline was accurate in 15/20 cases, homography in 7/20, and the joint radial/homography method in 6/20. The simulated scene motion was pure translation, which favors the simpler model; these are not rankings of real microscopy pipelines. At 50% and 80% overlap all three were accurate in 20/20 of these distinctive-pattern cases.

See the [full simulation report](REPORT.md), [correct/false match examples](figures/representative_views.png), [stitch overlays](figures/stitch_examples.png), and [accuracy plot](figures/accuracy_summary.png). The [raw rows](results/per_case.csv), [factor summary](results/summary.csv), [signed-condition summary](results/analysis/signed_condition_summary.csv), and [paired motif comparison](results/analysis/paired_motif_comparison.csv) retain the underlying outcomes. The paired tables match motif conditions by seed and other factors; they do not treat pixels or keypoints as independent replicates.

## Experiment 2: texture from a real micrograph

For a complementary example we used one public 512×512 human-mitosis image, credited to David Root and documented by [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.human_mitosis) as CC0. Three vertical regions of that **one image** supplied pairs of 240×240 crops; their lens distortion was simulated. The probe includes 135 combinations of crop region, overlap, signed distortion and camera mode.

For shared `k1=+0.008`, the average number of correct tentative matches across the three regions rose from about **2.7 at 10% overlap to 43.3 at 90% overlap**. The radial-aware translation method met its stricter accuracy rule—at least 95% of the evaluation grid in bounds and RMSE at most 2 px—in **1/3 versus 3/3** cases. Those are descriptive outcomes from a single source image, not population estimates. The detailed [micrograph report](real_image_probe/RESULTS.md) includes all distortion conditions, source attribution, failure counts and a plot.

## Experiment 3: ideal correspondences and distortion information

The [landmark control](LANDMARK_RESULTS.md) supplied correct correspondences to isolate geometry from feature matching. With 32 known landmarks, true shared `k1=+0.008` and 0.25 px independent localization noise per coordinate, median absolute coefficient error was about **0.000228 at 10% overlap** and **0.000718 at 95% overlap** across 20 simulated point sets. At 100% overlap with exactly identical same-lens views, a shared radial warp cancels from the relative correspondence relation, so this diagnostic marked the parameter unidentifiable. Position error can remain small even when distortion is poorly determined.

This does not contradict the image-pair example: here the *number of correct matches is deliberately fixed* while view geometry changes. In practice a larger overlap may also reveal more matches, as Experiment 1 and the micrograph probe show. The one-sided fitting approximation and simulated noise limit the quantitative interpretation; the 100% non-identifiability flag uses known simulated geometry rather than an automatic detector.

## Interpretation and next investigations

1. **Overlap is a tradeoff.** More shared area can increase match availability, but adjacent tiles cover less new area: ignoring borders, the second tile adds `1 − overlap` tile widths. Compare registration reliability with acquisition time, tile count and coverage.
2. **Count and distinctiveness are different.** Repeated structures can produce many incorrect correspondences. Study match precision, spatial spread and confidence—not just inlier count or a smooth-looking seam.
3. **Test information placement.** At fixed match count, vary whether landmarks are spread across the overlap, near a distortion-sensitive edge, or concentrated in a small region. Include uncertainty and abstention when distortion is poorly identified.
4. **Test model mismatch.** Add higher-order radial terms, offset distortion centers, illumination change, blur, channel differences, motion and inaccurate stage positions. These are not covered by the current simple radial simulation.
5. **Revisit the original benchmark and raw acquisitions.** Rebuild its omitted source arrays, compare pre-stitch and no-pre-stitch with matched initializations, and then evaluate on independently acquired tiles from multiple specimens and microscopes with independent calibration or fiducials. The 12.4 GB Vizgen source TIFF was not available for this study.
6. **Test a genuinely attention-based method.** Train or adapt a cross-tile/multi-neighbor model, then compare it against non-attention matching and geometry using identical inputs, held-out specimens/instruments, runtime budgets and failure metrics. Kang et al.'s super-resolution scores are not directly comparable to geometric stitching accuracy.
7. **Measure scientific consequences.** Check duplicate and missed nuclei or molecular spots near tile boundaries, cross-channel consistency and larger-mosaic drift. Image similarity alone cannot establish preservation of biological measurements.

The [study plan](STUDY_PROTOCOL.md) records the wider set of candidate experiments and controls. All current findings remain exploratory; novelty and generalization require additional literature review and real acquisitions.

## Reproducibility and verification

The image simulation's [configuration](config.json) records factors and seeds; [requirements-study.txt](requirements-study.txt) records the package versions used with Python 3.14.6. Input-source details are recorded in the component metadata and READMEs. The results include all failures, as well as the raw case tables; `analyze_pairing.py` creates the extra signed and paired summaries.

Independent checks cover radial inversion across the sensor, exact four-point homography recovery, rendering bounds, true correspondence scoring, coverage handling, oracle geometry, full-factorial completeness, and pairing/accuracy denominators. The full experiment was executed; no result here is presented as an experiment on the original 12.4 GB MERFISH source or as a trained-attention comparison.
