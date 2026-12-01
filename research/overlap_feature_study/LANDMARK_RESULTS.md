# Landmark-oracle simulation: results and interpretation

Run described in [LANDMARK_PROTOCOL.md](LANDMARK_PROTOCOL.md): 1,800 cases (20 simulated point sets for each of six overlaps, three landmark counts and five distortion coefficients). The experiment supplies **perfect point correspondences** and does not measure whether an image algorithm can find distinctive features. It is a geometry control for the companion image experiment.

## A concrete example

For true shared `k = +0.008`, 32 oracle landmarks and 0.25 px localization noise per coordinate in each view, the 20-replicate medians were:

| Nominal overlap | Absolute `k` error | Translation error (px) | Held-out warp RMSE (px) | Distortion information (px per unit k) |
|---:|---:|---:|---:|---:|
| 10% | 0.000228 | 0.245 | 0.084 | 1,178 |
| 25% | 0.000221 | 0.189 | 0.081 | 1,189 |
| 50% | 0.000214 | 0.110 | 0.078 | 1,150 |
| 75% | 0.000237 | 0.102 | 0.086 | 928 |
| 95% | 0.000718 | 0.090 | 0.262 | 273 |
| 100% | unidentifiable | 0.065 | not estimated | approximately 0 |

At 50% overlap in that same `k` condition, increasing the oracle match count from 8 to 32 to 128 reduced median absolute `k` error from about 0.000323 to 0.000214 to 0.000123. These are descriptive finite-simulation results, not confidence intervals or estimates for real specimens.

The information column is the norm of the simulated, noiseless radial-sensitivity vector after removing the two directions explainable by translation. It is an evaluation-only diagnostic, not an input available to a real estimator. Near identical views, changing a common radial warp has little effect on the relative correspondences; at exactly identical views, it has none. Thus a pair can be easy to align while its shared lens distortion remains poorly identifiable. At exactly 100%, the script uses the known experimental condition to flag non-identifiability and reports translation from the observed mean displacement; it does not claim an automatic real-world identifiability detector.

## What this does and does not show

- **Supports a conditional mechanism:** more correctly associated points helped this noise-only geometric fit; close-to-identical viewpoints reduced the information available for a shared `k`.
- **Does not establish a monotonic overlap effect:** landmark count was fixed as overlap changed, deliberately excluding the possibility that larger overlap yields more detected matches. The geometry and spatial distribution of observed points change with overlap.
- **Does not test the word “unique”:** there are no images, detectors, descriptors, false correspondences, attention layers or repeated textures here. Point identities were supplied perfectly.
- **Limited estimator:** one-sided nonlinear least squares treats one noisy view as input; it is not a full errors-in-variables fit. Its estimates and near-95% error magnitudes can be affected by that approximation, the coefficient bound, noise and finite sampling. The information calculation itself uses the simulated truth for diagnosis only.
- **Scope:** one planar same-lens radial model, known distortion center, random point distributions and synthetic noise. Results cannot establish real microscopy performance.

The full case data, summaries, version metadata, and visual are in [landmark_results](landmark_results/). Run `python -m unittest -v test_landmark_information` from this directory to check inverse warping, exact synthetic recovery, paired sampling, and the 100% identifiability limit. Run `python landmark_information.py --replicates 20` to reproduce the experiment using compatible NumPy, SciPy and Matplotlib versions listed in the metadata.
