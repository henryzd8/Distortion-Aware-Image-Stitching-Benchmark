# Research plan: shared image information and microscopy stitching

Working plan dated 2 December 2026. The three papers and their different tasks are described in [LITERATURE.md](LITERATURE.md). This is an exploratory simulation program, not a preregistration or a claim of having tested every possible imaging condition.

## User question and competing explanations

**Question:** When two image tiles overlap, how do the amount of shared area and the number and distinctiveness of shared structures affect geometric alignment, distortion estimation and the resulting stitch?

The candidate explanation is that more distinctive common structures constrain alignment and radial distortion. Alternatives include: overlap increases the *count* of matches but not necessarily their distinctiveness; extra area may contain redundant or periodic structures; more nearly identical camera views may weaken shared-distortion identifiability; false matches, illumination differences, motion or model mismatch may make extra data harmful to a particular algorithm. These hypotheses can all be true in different regimes.

## Experiments

### A. Oracle correspondences and geometry

Use known, noise-corrupted landmark correspondences to isolate geometric leverage from detection and matching. Vary overlap, number of landmarks and signed radial distortion; jointly fit translation and a shared radial parameter. Include the ideal identical-view identifiability limit. The detailed conditions, assumptions and outcomes are in [LANDMARK_PROTOCOL.md](LANDMARK_PROTOCOL.md); code and recorded results are linked from [LANDMARK_RESULTS.md](LANDMARK_RESULTS.md). This control cannot test whether a detector actually finds unique features.

### B. Synthetic image-pair experiment

Render image pairs from a common synthetic scene *before* applying each tile's optical warp. Compare several overlap fractions, multiple signed radial distortion levels, sparse and dense features, and locally distinctive versus repeated motifs. Keep image generation, estimator inputs and evaluation ground truth separate. The exact levels and seeds are recorded in `config.json`.

Measure detected features, tentative matches, correspondence correctness using held-out simulator truth, registration error on a fixed truth-defined common region, and valid evaluation coverage. Count estimators that return no result and geometrically wrong returned results; a consistent but incorrect periodic match can have many model inliers. Report computation or search-budget differences. Image-based methods here are controlled baselines, not implementations of DistortCorrect or the cross-reference-attention super-resolution network.

The independent unit is a generated scene. Variants of overlap and distortion applied to that scene are repeated conditions, not independent specimens. Emphasize paired scene-level changes where the design enables them; present failures and condition counts alongside medians. A finite simulator provides examples and counterexamples, not proof for other microscopes.

### C. Real-image-derived simulation

When a small public microscopy source with clear provenance is available, crop overlapping tiles from it and apply known synthetic distortions. Evaluate fixed-geometry registration with the same safeguards. Record source, license and checksum. A pair sampled from one real image is more realistic in texture, but it is still a simulation: it does not reproduce separately acquired optical distortion, specimen motion or instrument errors.

### D. Follow-on real-data validation

Rebuild the original repository's 3×3 MERFISH benchmark from the specified Vizgen mosaic, then vary overlap, stage error and distortion using paired cases. Retain both pre-stitch and no-pre-stitch controls; compare methods on identical inputs. The original 12.4 GB source TIFF and generated cases are not included in this checkout. Use independent raw microscope acquisitions and calibration targets from multiple specimens and instruments to test generalization. Assess landmark error and downstream duplicate/missed nuclei or molecular spots, in addition to visual seam quality.

## Other research directions

1. **Calibration identifiability:** change the spatial spread and radial leverage of matched points at a fixed point count; evaluate held-out displacement fields, not only the fitted coefficient.
2. **False matches and confidence:** test blank fields, periodic patterns, occlusions and corrupted correspondences; measure when a method should abstain or fall back to stage coordinates.
3. **Physical model mismatch:** vary the distortion center, add higher-order or asymmetric terms, channel dependence, motion, illumination and blur. Use independent calibration or known synthetic maps to separate alignment from distortion errors.
4. **Initialization and optimization:** compare identical initial positions across joint and sequential pipelines, pre-stitch versus no-pre-stitch, known-distortion controls, iteration counts and adaptive stopping. The existing benchmark already contains several of these ablations.
5. **Acquisition design:** compare error and failures against unique area covered, tile count, time and photodamage proxies; extra overlap has a coverage cost. Zero-overlap stage placement is a distinct prior-driven setting, not a content-derived registration result.
6. **Cross-reference learning:** develop a model that exchanges evidence between overlapping tiles or multiple neighbors, then compare it with non-attention feature matching and geometric fitting on identical data and held-out microscopes. This would require a new model and training/evaluation pipeline; the present studies do not evaluate Kang et al.'s attention module.
7. **Scientific outcomes and scale:** measure cell/spot duplication, missed objects, edge errors, drift in larger tile graphs, uncertainty calibration, runtime and memory. Preserve existing data and evaluate on independent specimens.

## Interpretation rules

Report the actual number of scenes, each factor and outcome domain. Do not infer a microscope-level result from simulated tiles, exclude silent model failures, equate low seam error with accurate geometry, use the oracle as a competitive method, or describe papers that merely cite Cang et al. as implementations of the same algorithm. Treat novelty as unresolved until a broader literature and data review is completed.
