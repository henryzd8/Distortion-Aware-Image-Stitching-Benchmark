# Evidence map: overlap, distinctive features, and distortion-aware stitching

Research note, 2 December 2026. This is a focused scoping review, not a systematic review or an assessment of novelty. The two 2026 papers below cite the original preprint; the citation alone does not establish that they are direct algorithmic continuations.

## The three papers in the requested citation trail

1. Cang, Fan, Sun and Zhang, [DistortCorrect Stitcher: Microscopy Image Stitching with Integrated Optical Distortion Correction](https://www.biorxiv.org/content/10.1101/2024.10.28.620720v1) (bioRxiv preprint, 2024; DOI 10.1101/2024.10.28.620720). Iterative microscopy stitching uses overlapping image content to refine tile positions and estimate optical distortion together. The associated benchmark in this repository is a documented *reimplementation*, not the authors' official implementation. Its inputs are simulated radial distortions of crops from one existing DAPI mosaic.
2. Kang et al., [Cross-reference attention for region-aware super-resolution of blood cell images](https://doi.org/10.1093/jcde/qwag041), *Journal of Computational Design and Engineering* 13, 166–182 (2026). This paper addresses reference-based super-resolution, not tile registration: it first aligns reference feature maps to a low-resolution target, then uses cross-reference attention to exchange information among references before fusion. It emphasizes region-selective use of reference details and describes risks from reference guidance in low-texture regions. It does not experimentally establish that increasing overlap or distinctiveness improves distortion-aware stitching.
3. Chen, Qin and Zhang, [Zero-overlap stitching of microscopy images via high-order aberration correction and hierarchical intensity compensation](https://doi.org/10.1016/j.optlaseng.2026.109968), *Optics and Lasers in Engineering* (2026). The method uses motorized-stage placement, sample-derived flat-field correction and boundary-intensity compensation without spatial warping. Its zero-overlap setting demonstrates a different prior-driven acquisition and photometric problem; it does not recover arbitrary unknown geometric correspondences from nonexistent shared pixels.

## What the analogy suggests—and what it does not

The shared idea is that related observations can provide complementary information when they are correctly associated. In image stitching, common distinctive structures can constrain correspondence, displacement and distortion; more overlap can supply more such constraints. Cross-reference attention, however, is a particular learned mechanism for integrating reference features for super-resolution. A geometric simulation without the trained model neither implements that module nor tests its claimed superiority. To test an attention method directly, a future study must choose or train a registration model and compare it with non-attention methods under matched inputs, training data, compute and quality metrics.

More pixels are not automatically more *independent* evidence. Repeated patterns generate ambiguous alternatives, blank regions add little registration information, and extra photometric mismatch, moving objects or unmodeled distortion can mislead a practical estimator. More overlap also reduces new field-of-view coverage per tile. Any positive conclusion must be restricted to the simulated data, estimator and measurement tested.

## Relevant microscopy context

- [MIST](https://pmc.ncbi.nlm.nih.gov/articles/PMC5504007/) uses a microscope stage model in scalable stitching and examines problems caused by weak image content. A stage prior can resolve some ambiguity that overlap alone cannot.
- [ASHLAR](https://pmc.ncbi.nlm.nih.gov/articles/PMC9525007/) uses overlap registration, filtering and stage-based placement, and also handles registration across acquisition cycles. Image similarity should not be the sole evidence of geometric correctness.
- [Spot-Based Global Registration](https://pmc.ncbi.nlm.nih.gov/articles/PMC11076048/) evaluates molecular spots in MERFISH, including duplicate detection. It motivates biological outcomes in addition to image-level metrics.
- [Rouwane et al.](https://doi.org/10.1016/j.optlastec.2024.111165) study non-rigid microscopy stitching and optical distortion correction from overlaps. Joint or overlap-derived self-calibration is therefore prior art; a contribution needs to be more specific than proposing it in general.

## Candidate explanations to distinguish

1. **Shared coverage:** additional overlap exposes more common, localized constraints and improves a fixed estimator, especially under moderate noise.
2. **Distinctiveness:** at similar feature count, scale and contrast, distinctive patches reduce false correspondences compared with repetitive patches.
3. **Spatial leverage:** features spread across the image, particularly away from its center, help identify a radial warp more than the same number concentrated at the center.
4. **Failure or model mismatch:** poor matching, texture repetition, photometric changes or an incorrect distortion model can erase or reverse any benefit.
5. **Prior-driven placement:** with little or no overlap, an accurate stage or calibration prior can still position tiles; this should be separated from registration inferred from common image content.

Each is a candidate explanation. Counterexamples, failed cases, and the costs of larger overlap are part of the research question. Results from a simulator do not by themselves establish performance on real tissue or across microscope systems.

## Search boundary

Sources were located via the user's Google Scholar citing-papers link, publisher/preprint pages and focused searches on microscopy overlap, distortion-aware stitching, feature ambiguity and biological evaluation. Search coverage is selective. Publisher pages, article availability and the number of citing papers may change; a complete novelty claim requires a broader, dated literature search.
