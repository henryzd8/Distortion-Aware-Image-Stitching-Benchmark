"""Create signed-condition and paired motif summaries from image-study CSVs.

The simulator scores match correctness and registration against hidden truth.
This script only aggregates those outputs; it does not perform registration.
It restricts summaries to the same-lens shared-k condition and keeps failed
fits in accuracy denominators. No significance test is performed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
METHODS = ("patch_translation_ransac", "patch_homography_ransac", "joint_radial_homography")


def summarize(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = data[data["camera_mode"].isin(["shared", "shared_zero"]) & data["estimator"].isin(METHODS)].copy()
    if data.empty:
        raise ValueError("No shared-lens estimator rows in the supplied data")
    if data.duplicated(["case_id", "estimator"]).any():
        raise ValueError("Duplicate estimator/case rows")
    for field in ("success", "accurate_registration"):
        values = data[field].dropna().unique().tolist()
        if not all(isinstance(x, bool) or x in (True, False) for x in values):
            raise ValueError(f"Expected boolean values in {field}, found {values}")

    keys = ["overlap_fraction", "pattern_mode", "feature_density", "k1_a_true", "estimator"]
    signed = data.groupby(keys, dropna=False).agg(
        cases=("case_id", "size"),
        returned_models=("success", "sum"),
        accurate_models=("accurate_registration", "sum"),
        accuracy_rate_including_failures=("accurate_registration", "mean"),
        cases_with_tentative_matches=("n_tentative_matches", lambda v: int((v > 0).sum())),
        median_true_shared_centers=("n_true_centers_in_overlap", "median"),
        median_true_matches=("n_true_correspondences", "median"),
        median_false_matches=("n_false_correspondences", "median"),
        median_match_precision_when_defined=("ground_truth_match_precision", "median"),
        median_rmse_returned_fits=("registration_grid_rmse_px", "median"),
    ).reset_index()

    match_keys = ["replicate", "overlap_fraction", "feature_density", "k1_a_true", "k1_b_true", "estimator"]
    unique = data[data.pattern_mode == "unique"]
    periodic = data[data.pattern_mode == "periodic"]
    paired = unique.merge(periodic, on=match_keys, suffixes=("_unique", "_periodic"), validate="one_to_one")
    if len(paired) != len(unique) or len(paired) != len(periodic):
        raise ValueError("Unmatched unique/periodic conditions: inspect the run before comparing")
    paired["true_match_delta"] = paired["n_true_correspondences_unique"] - paired["n_true_correspondences_periodic"]
    paired["only_unique_accurate"] = paired["accurate_registration_unique"] & ~paired["accurate_registration_periodic"]
    paired["only_periodic_accurate"] = paired["accurate_registration_periodic"] & ~paired["accurate_registration_unique"]
    group_keys = ["overlap_fraction", "feature_density", "k1_a_true", "estimator"]
    comparison = paired.groupby(group_keys, dropna=False).agg(
        paired_scenes=("replicate", "size"),
        median_true_matches_unique=("n_true_correspondences_unique", "median"),
        median_true_matches_periodic=("n_true_correspondences_periodic", "median"),
        median_paired_true_match_delta=("true_match_delta", "median"),
        unique_accurate=("accurate_registration_unique", "sum"),
        periodic_accurate=("accurate_registration_periodic", "sum"),
        unique_only_accurate=("only_unique_accurate", "sum"),
        periodic_only_accurate=("only_periodic_accurate", "sum"),
    ).reset_index()
    return signed, comparison


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "per_case.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "analysis")
    args = parser.parse_args()
    signed, paired = summarize(pd.read_csv(args.input))
    args.out.mkdir(parents=True, exist_ok=True)
    signed.to_csv(args.out / "signed_condition_summary.csv", index=False)
    paired.to_csv(args.out / "paired_motif_comparison.csv", index=False)
    print(f"Saved {len(signed)} signed condition summaries and {len(paired)} paired motif comparisons in {args.out}")


if __name__ == "__main__":
    main()
