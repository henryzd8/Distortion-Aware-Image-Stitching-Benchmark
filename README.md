# Distortion-Aware Stitching Benchmark

Code and results for a controlled microscopy benchmark comparing iterative
joint estimation with one-shot sequential distortion correction. The benchmark
uses real MERFISH image content with known tile positions and synthetic radial
distortion.

## Contents

- `benchmark/`: 36-case primary benchmark.
- `benchmark_k1_magnitude/`: 24-case lower-distortion extension.
- `results/distortcorrect/` and `results/sequential/`: primary raw results.
- `results/ablation_*/`: raw diagnostic results.
- `results/comparison/`: primary summaries, including
  `position_gauge_sensitivity.csv`.
- `results/ablation/`: combined ablation tables and workbook.
- `figures/`: figures used in the paper.
- `scripts/`: benchmark generation and experiment runners.
- `analysis/`: summary, export, metric, and figure code.
- `test_benchmark.py`: repository and result checks.

The manifests, code, result records, tables, and figures are tracked. Large
case arrays and source crops are excluded from Git. The stored results and
summary exports can be inspected from a clean clone. Full validation and an
experiment rerun require rebuilding the case arrays from the source mosaic as
described below.

## Setup

The recorded environment used Python 3.14.3, CUDA 12.6, and the exact package
versions in `requirements.txt`. Primary CUDA runs used an NVIDIA GeForce RTX
4060 Laptop GPU.

```bash
python -m pip install -r requirements.txt
```

CUDA runs must use one worker because the benchmark's GPU adapter changes
process-wide alignment bindings while a case is running.

## Rebuild benchmark inputs

Download the public [Vizgen MERFISH Mouse Brain Receptor Map](https://info.vizgen.com/mouse-brain-map)
full data for Slice 2, Replicate 1. The benchmark uses this DAPI mosaic:

```text
datasets_mouse_brain_map_BrainReceptorShowcase_Slice2_Replicate1_images_mosaic_DAPI_z0.tif
size: 12,405,621,288 bytes
sha256: dceb649f404c8ba9fbfeeeb5d4114772d5584f6f39ac19fba8c81566d2202a4d
```

Generate fresh benchmark folders without modifying the tracked manifests:

```bash
python -m scripts.generate_final_benchmark --source /path/to/DAPI_z0.tif \
  --output benchmark_generated
python -m scripts.generate_final_benchmark --source /path/to/DAPI_z0.tif \
  --output benchmark_k1_magnitude_generated \
  --crops "26000,6000;38000,6000" \
  --k1=-0.004,-0.002,0.002,0.004
```

The generated manifests should match the tracked benchmark geometry and case
metadata. The source data are not distributed under this repository's license.

## Run

Use fresh output folders for an independent reproduction:

```bash
python -m scripts.run_experiments --bench benchmark_generated \
  --out results/repro_check/distortcorrect \
  --methods dcs_paper_style --device cuda --workers 1
python -m scripts.run_experiments --bench benchmark_generated \
  --out results/repro_check/sequential \
  --methods sequential_paper_matched --device cuda --workers 1
python -m scripts.run_ablations --bench benchmark_generated \
  --out-root results/repro_check --device cuda
```

Run the lower-distortion extension with:

```bash
python -m scripts.run_experiments --bench benchmark_k1_magnitude_generated \
  --out results/repro_check/ablation_k1_magnitude \
  --methods dcs_paper_style,sequential_paper_matched,sequential_paper_no_prestitch \
  --device cuda --workers 1
```

Regenerate tables and figures:

```bash
python -m analysis.make_ablation_csv --bench benchmark
python -m analysis.analyze_results --bench benchmark \
  --results results/distortcorrect --reference-results results/sequential \
  --out results/comparison \
  --methods dcs_paper_style,sequential_paper_matched
python -m analysis.make_figures --bench benchmark --out figures
python -m analysis.make_tile_figure
```

## Check

After rebuilding the benchmark inputs, run:

```bash
python test_benchmark.py
```

The paper's source-aligned workflow was reconstructed from version 1 of the
[DistortCorrect Stitcher preprint](https://doi.org/10.1101/2024.10.28.620720).
No versioned official software release was available when protocol
`2026-08-11-rigorous-v12` was frozen, so this repository is a documented
reimplementation rather than an execution of an official source commit.

## License and citation

Original code is released under the MIT License. The adapted figures and
MERFISH-derived material retain their source licenses; see
`THIRD_PARTY_NOTICES.md`. Citation metadata are provided in `CITATION.cff`.
