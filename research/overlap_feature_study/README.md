# Overlap and feature information simulation

This folder contains a deterministic, synthetic image-pair study of how overlap, feature density, repeated texture, and radial distortion affect feature matching, registration, and overlap stitching error.

## Reproduce

The reported run used Python 3.14.6. The minimal study dependencies and versions are pinned in `requirements-study.txt`.

```powershell
python -m venv .venv-study
.\.venv-study\Scripts\python.exe -m pip install -r requirements-study.txt
.\.venv-study\Scripts\python.exe run_experiment.py --pilot
.\.venv-study\Scripts\python.exe run_experiment.py --full
.\.venv-study\Scripts\python.exe analyze_pairing.py --input results/per_case.csv --out results/analysis
.\.venv-study\Scripts\python.exe -m unittest test_image_simulation test_landmark_information test_results
```

On non-Windows systems, replace `.venv-study\Scripts\python.exe` with `.venv-study/bin/python`. The existing workspace environment can also be used without modifying it:

```powershell
& 'E:\k-dense-byok\projects\default\sandbox\.venv\Scripts\python.exe' .\run_experiment.py --pilot
& 'E:\k-dense-byok\projects\default\sandbox\.venv\Scripts\python.exe' .\run_experiment.py --full
& 'E:\k-dense-byok\projects\default\sandbox\.venv\Scripts\python.exe' .\analyze_pairing.py --input .\results\per_case.csv --out .\results\analysis
```

The pilot writes separate `pilot_*` results and figures. The full run writes `results/per_case.csv`, `results/summary.csv`, `REPORT.md`, and figures. `config.json` records factor levels, expected patterns, and seeds. A full rerun takes about seven minutes on the recorded local environment.

## Interpretation

This is a controlled image-formation simulation, not a microscopy validation study. The synthetic scenes use matched lattice spacing and spot contrast across unique and periodic modes; only local motif geometry changes. Pattern variants share the same seeded background and sensor-noise fields. Common support is defined geometrically from the crop shift and is not provided to either estimator. The radial-aware estimator knows the image center, the declared half-width normalization, and whether the pair uses shared k1 or the deterministic equal-magnitude opposite-sign condition `k1_B=-k1_A`; it does not receive the true k1 or crop shift. The camera-model family is an explicit prior. Positive and negative sign contrasts use different scene seeds and are unpaired. Oracle rows use true simulation parameters and are only a lower-bound reference. Photometric MAE is paired with coverage, and the fixed-domain error penalizes missing samples.

The expected patterns in `config.json` are pre-run predictions. Results are descriptive across seeded scenes and do not establish that the same effects occur in real microscopy data.
