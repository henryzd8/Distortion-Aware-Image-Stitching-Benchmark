

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from scripts.run_final_experiment import METHODS, PRIMARY_METHODS

ERROR_METRICS = ("k1_err", "k1_signed", "pos_rmse", "pos_mae", "pos_max",
                 "seam_true", "seam_est")
QUALITY_METRICS = ("psnr", "ssim", "ncc", "mse",
                   "coverage_fraction", "distortion_psnr",
                   "distortion_ssim", "distortion_ncc", "distortion_mse",
                   "distortion_coverage_fraction")
ALL_METRICS = ERROR_METRICS + QUALITY_METRICS + ("time_s", "iterations")
EXTRA_COLUMNS = ("pre_rmse", "pre_mae", "at_bound")
COMPARISONS = {
    "joint iterative - sequential one-shot": (
        "dcs_paper_style", "sequential_paper_matched"),
    "joint no-pre - sequential no-pre": (
        "dcs_paper_no_prestitch", "sequential_paper_no_prestitch"),
    "1 iteration - 25 iterations": (
        "dcs_paper_iter_1", "dcs_paper_style"),
    "2 iterations - 25 iterations": (
        "dcs_paper_iter_2", "dcs_paper_style"),
    "5 iterations - 25 iterations": (
        "dcs_paper_iter_5", "dcs_paper_style"),
    "10 iterations - 25 iterations": (
        "dcs_paper_iter_10", "dcs_paper_style"),
    "sequential bound 0.010 - 0.015": (
        "sequential_paper_bound_010", "sequential_paper_matched"),
    "sequential bound 0.020 - 0.015": (
        "sequential_paper_bound_020", "sequential_paper_matched"),
    "known k1 - sequential": (
        "known_k1_sequential", "sequential_paper_matched"),
    "joint known k1 - joint iterative": (
        "joint_known_k1", "dcs_paper_style"),
}

N_BOOT = 10000
SEED = 0


def load_all(results_dir, manifest):
    cases = {}
    for meta in manifest["cases"]:
        cases[meta["case"]] = meta
    rows = []
    for path in sorted(Path(results_dir).glob("*.json")):
        rec = json.loads(path.read_text("utf-8"))
        case = rec["case"]
        if case not in cases:
            raise RuntimeError(f"{path.name} belongs to a different benchmark")
        rec.update({"crop_id": cases[case]["crop_id"],
                    "seed": cases[case]["seed"],
                    "k1_true": cases[case]["k1_true"],
                    "k2_true": cases[case].get("k2_true", 0.0),
                    "noise": cases[case]["position_noise_max_px"]})
        rows.append(rec)
    return rows


def check_results(rows):
    protocols = {r.get("protocol_version") for r in rows}
    quantizers = {json.dumps(r.get("mi_quantization"), sort_keys=True)
                  for r in rows}
    warp_backends = {r.get("warp_backend") for r in rows}
    if len(protocols) > 1:
        raise RuntimeError("results directory mixes protocol versions: "
                           f"{sorted(protocols, key=str)}")
    if len(quantizers) > 1:
        raise RuntimeError("results directory mixes MI quantization settings")
    if len(warp_backends) > 1:
        raise RuntimeError("results directory mixes warp backends")
    if None in protocols or "null" in quantizers or None in warp_backends:
        raise RuntimeError("one or more results are missing provenance fields")


def check_complete(
    rows,
    manifest,
    methods,
    allow_incomplete = False,
):
    expected = {(c["case"], m) for c in manifest["cases"] for m in methods}
    found = [(r["case"], r["method"]) for r in rows]
    duplicates = sorted(pair for pair, count in Counter(found).items()
                        if count > 1)
    if duplicates:
        raise RuntimeError(f"duplicate case-method results: {duplicates[:3]}")
    extra = sorted(set(found) - expected)
    if extra:
        raise RuntimeError(
            "results directory contains methods outside this analysis: "
            f"{extra[:3]}"
        )
    missing = sorted(expected - set(found))
    if missing and not allow_incomplete:
        raise RuntimeError(
            f"results are incomplete: {len(missing)} case-method files missing; "
            "use --allow-incomplete only for progress checks"
        )
    return missing


def paired_deltas(
    rows,
    method_a,
    method_b,
):
    by_case = {}
    for r in rows:
        if r["status"] != "ok":
            continue
        if r["method"] not in (method_a, method_b):
            continue
        by_case.setdefault(r["case"], {})[r["method"]] = r
    deltas = {}
    for case, recs in by_case.items():
        if method_a not in recs or method_b not in recs:
            continue
        method_a_record = recs[method_a]
        method_b_record = recs[method_b]
        delta = {}
        for m in ALL_METRICS:
            a_value = method_a_record.get(m)
            b_value = method_b_record.get(m)
            if (a_value is not None and b_value is not None
                    and np.isfinite(a_value) and np.isfinite(b_value)):
                delta[m] = a_value - b_value
        if delta:
            delta["case"] = case
            delta["crop_id"] = method_a_record["crop_id"]
            delta["seed"] = method_a_record["seed"]
            delta["noise"] = method_a_record["noise"]
            delta["k1_true"] = method_a_record["k1_true"]
            deltas[case] = delta
    return deltas


def bootstrap_ci(
    deltas,
    metric,
    rng,
    n_boot = N_BOOT,
):
    # Content-block bootstrap: simulated stage-noise seeds are repeated
    # measurements nested within a crop, not independent microscopy content.
    cases = [c for c in deltas
             if metric in deltas[c] and np.isfinite(deltas[c][metric])]
    if not cases:
        return (float("nan"), float("nan"), float("nan"))
    vals = np.array([deltas[c][metric] for c in cases])
    med = float(np.median(vals))
    block_of = {c: deltas[c]["crop_id"] for c in cases}
    blocks = sorted(set(block_of.values()))
    by_block = {b: [c for c in cases if block_of[c] == b] for b in blocks}
    if len(blocks) < 2:
        return (med, float("nan"), float("nan"))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        picked = []
        for idx in rng.integers(0, len(blocks), size=len(blocks)):
            picked.extend(by_block[blocks[idx]])
        boot[b] = np.nanmedian([deltas[c].get(metric, np.nan) for c in picked])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return (med, float(lo), float(hi))


def failure_counts(
    rows,
    methods,
):
    out = {}
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        out[m] = (sum(1 for r in rs if r["status"] != "ok"), len(rs))
    return out


def position_reference_rows(rows, manifest, methods):
    cases = {case["case"]: case for case in manifest["cases"]}
    out = []
    for method in methods:
        method_rows = [r for r in rows
                       if r["method"] == method and r["status"] == "ok"]
        if not method_rows:
            continue
        n_tiles = len(cases[method_rows[0]["case"]]["positions_true"])
        by_reference = {f"tile_{i}": [] for i in range(n_tiles)}
        by_reference["optimal_translation"] = []
        for row in method_rows:
            estimated = np.asarray(row["positions"], dtype=float)
            true = np.asarray(cases[row["case"]]["positions_true"], dtype=float)
            for i in range(n_tiles):
                error = ((estimated - estimated[i]) - (true - true[i]))
                by_reference[f"tile_{i}"].append(
                    float(np.sqrt(np.mean(np.sum(error ** 2, axis=1)))))
            residual = estimated - true
            residual -= residual.mean(axis=0)
            by_reference["optimal_translation"].append(
                float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))))
        for reference, values in by_reference.items():
            out.append([method, reference, len(values), float(np.median(values))])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--reference-results", type=Path,
                        help="additional result directory for paired reference arms")
    parser.add_argument("--out", type=Path,
                        help="directory for summaries and figures; defaults to --results")
    parser.add_argument("--boot", type=int, default=N_BOOT)
    parser.add_argument("--methods", default=",".join(PRIMARY_METHODS))
    parser.add_argument("--cases", default="all",
                        help="comma-separated case names for a preflight subset")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        args.out = args.results
    args.out.mkdir(parents=True, exist_ok=True)

    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    if not methods:
        raise ValueError("at least one method is required")
    if len(methods) != len(set(methods)):
        raise ValueError("method list contains duplicates")
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"unknown methods: {', '.join(unknown)}")

    manifest = json.loads((args.bench / "manifest.json").read_text("utf-8"))
    rows = load_all(args.results, manifest)
    if args.reference_results is not None:
        rows.extend(r for r in load_all(args.reference_results, manifest)
                    if r["method"] in methods)
    if args.cases == "distorted":
        wanted = {case["case"] for case in manifest["cases"]
                  if abs(case["k1_true"]) > 1e-12}
    elif args.cases != "all":
        wanted = {name.strip() for name in args.cases.split(",") if name.strip()}
        if not wanted:
            raise ValueError("case list is empty")
        known = {case["case"] for case in manifest["cases"]}
        unknown_cases = sorted(wanted - known)
        if unknown_cases:
            raise ValueError(f"unknown cases: {', '.join(unknown_cases)}")
    else:
        wanted = None
    if wanted is not None:
        manifest = dict(manifest)
        manifest["cases"] = [case for case in manifest["cases"]
                             if case["case"] in wanted]
        manifest["case_count"] = len(manifest["cases"])
        rows = [row for row in rows if row["case"] in wanted]
    missing = check_complete(
        rows, manifest, methods, allow_incomplete=args.allow_incomplete)
    check_results(rows)
    rng = np.random.default_rng(SEED)

    with (args.out / "results_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "crop_id", "seed", "k1_true", "k2_true", "noise",
                         "method", "status", "protocol_version", "mi_quantization",
                         "warp_backend"]
                        + list(ALL_METRICS)
                        + list(EXTRA_COLUMNS))
        for r in sorted(rows, key=lambda x: x["case"]):
            writer.writerow([r["case"], r["crop_id"], r["seed"],
                             r["k1_true"], r["k2_true"], r["noise"], r["method"],
                             r["status"], r.get("protocol_version"),
                             json.dumps(r.get("mi_quantization"), sort_keys=True),
                             r.get("warp_backend")] +
                            [r.get(m) for m in ALL_METRICS] +
                            [r.get(m) for m in EXTRA_COLUMNS])

    if missing:
        print(f"warning: {len(missing)} planned results are missing")
    for m, (bad, tot) in failure_counts(rows, methods).items():
        print(f"{m}: {bad}/{tot} failed")

    k2_levels = sorted({r["k2_true"] for r in rows}) or [0.0]
    k1_levels = sorted({r["k1_true"] for r in rows})
    noise_levels = sorted({r["noise"] for r in rows})
    comparisons = {
        label: pair for label, pair in COMPARISONS.items()
        if set(pair).issubset(methods)
    }
    paired_rows = []
    for label, (method_a, method_b) in comparisons.items():
        for k2 in k2_levels:
            for k1 in k1_levels:
                for noise in noise_levels:
                    stratum = [r for r in rows if r["k2_true"] == k2
                               and r["k1_true"] == k1
                               and r["noise"] == noise]
                    deltas = paired_deltas(stratum, method_a, method_b)
                    if not deltas:
                        continue
                    n_cases = len(deltas)
                    key_stats = {}
                    for metric in ALL_METRICS:
                        med, lo, hi = bootstrap_ci(
                            deltas, metric, rng, args.boot)
                        paired_rows.append(
                            [label, k1, k2, noise, metric, n_cases,
                             med, lo, hi])
                        if metric in ("pos_rmse", "k1_err"):
                            key_stats[metric] = (med, lo, hi)
                    print(f"{label}, k1={k1:+.4f}, noise={noise:2d}, "
                          f"n={n_cases}")
                    for metric in ("pos_rmse", "k1_err"):
                        med, lo, hi = key_stats[metric]
                        print(f"  {metric}: {med:+.4f} "
                              f"[{lo:+.4f}, {hi:+.4f}]")

    with (args.out / "paired_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["comparison", "k1_true", "k2_true", "noise",
                         "metric", "n", "median", "ci_low", "ci_high"])
        writer.writerows(paired_rows)

    condition_rows = []
    for method in methods:
        for k1 in sorted({r["k1_true"] for r in rows}):
            for k2 in sorted({r["k2_true"] for r in rows}):
                for noise in sorted({r["noise"] for r in rows}):
                    rs = [r for r in rows
                          if r["method"] == method and r["k1_true"] == k1
                          and r["k2_true"] == k2 and r["noise"] == noise
                          and r["status"] == "ok"]
                    if rs:
                        ke = float(np.nanmedian([r["k1_err"] for r in rs]))
                        pe = float(np.nanmedian([r["pos_rmse"] for r in rs]))
                        condition_rows.append(
                            [method, k1, k2, noise, len(rs), ke, pe])

    with (args.out / "condition_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "k1_true", "k2_true", "noise", "n",
                         "median_k1_error", "median_position_rmse"])
        writer.writerows(condition_rows)

    reference_rows = position_reference_rows(rows, manifest, methods)
    with (args.out / "position_reference_sensitivity.csv").open(
            "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "reference", "n", "median_position_rmse"])
        writer.writerows(reference_rows)

if __name__ == "__main__":
    main()
