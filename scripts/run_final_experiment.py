

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
from contextlib import nullcontext
import json
import time
from pathlib import Path

import numpy as np
import tifffile

from distortcorrect_stitcher_gpu import (
    DistortCorrectStitcher,
    DistortCorrectStitcherGPU,
    pr_stitching,
    sharpen_tiles,
    undistort_tiles,
)
from analysis.mosaic_metrics import metrics_vs_source, seam_error
from sequential_stitcher_gpu import (
    SequentialStitcher,
    SequentialStitcherGPU,
    correct_tiles_once,
)

GAMMA = 0.5
N_ITERATIONS = 25
K1_TOL = 0.0
INTERP_ORDER = 5
BOUNDARY_FRAC = 0.35
BORDER = 64
LOCAL_SEARCH = 0
UPDATE_ORDER = "positions_first"
PAPER_K1_BOUNDS = (-0.005, 0.005)
SEQ_DEFAULT_BOUNDS = (-0.015, 0.015)
PAPER_BOUNDARY_PX = 400
MI_QUANTIZATION = {
    "algorithm": "MiniBatchKMeans",
    "batch_size": 10000,
    "max_iter": 300,
    "random_seed": 1000,
}
WARP_BACKEND = "torch_grid_sample_bicubic"
PROTOCOL_VERSION = "2026-08-11-rigorous-v12"

PRIMARY_METHODS = ("dcs_paper_style", "sequential_paper_matched")
ABLATION_METHODS = (
    "dcs_paper_iter_1", "dcs_paper_iter_2", "dcs_paper_iter_5",
    "dcs_paper_iter_10", "dcs_paper_no_prestitch",
    "sequential_paper_no_prestitch", "sequential_paper_bound_010",
    "sequential_paper_bound_020", "oracle_k1_paper",
    "dcs_paper_joint_oracle",
)
METHODS = PRIMARY_METHODS + ABLATION_METHODS

PAPER_ITERATION_COUNTS = {
    "dcs_paper_iter_1": 1,
    "dcs_paper_iter_2": 2,
    "dcs_paper_iter_5": 5,
    "dcs_paper_iter_10": 10,
}
SEQ_SEARCH_BOUNDS = {
    "sequential_paper_bound_010": (-0.010, 0.010),
    "sequential_paper_bound_020": (-0.020, 0.020),
}
JOINT_METHODS = {"dcs_paper_style", "dcs_paper_no_prestitch"} \
    | set(PAPER_ITERATION_COUNTS)
SEQ_METHODS = {"sequential_paper_matched",
               "sequential_paper_no_prestitch"} | set(SEQ_SEARCH_BOUNDS)


def pos_stats(
    hat,
    true,
):
    e = (hat - hat[0]).astype(float) - (true - true[0]).astype(float)
    rmse = float(np.sqrt(np.mean(np.sum(e ** 2, axis=1))))
    mae = float(np.mean(np.abs(e)))
    mx = float(np.max(np.abs(e)))
    return rmse, mae, mx


def at_bound(
    k1_increments,
    bounds = PAPER_K1_BOUNDS,
    gamma = 1.0,
):
    lo, hi = (gamma * bounds[0], gamma * bounds[1])
    tol = 0.01 * (hi - lo)
    return bool(any(v <= lo + tol or v >= hi - tol for v in k1_increments))


def method_settings(method):
    if method in JOINT_METHODS:
        return {
            "paper_style": True,
            "n_iterations": PAPER_ITERATION_COUNTS.get(method, N_ITERATIONS),
            "pre_stitch_gamma_schedule": (
                "default" if method != "dcs_paper_no_prestitch"
                else "disabled"),
            "k1_bounds": list(PAPER_K1_BOUNDS),
            "k1_update_gamma": GAMMA,
            "boundary_px": PAPER_BOUNDARY_PX,
            "local_search": 0,
            "skip_diagonal": False,
            "update_order": "positions_first",
            "correction_mode": "incremental",
        }
    if method in SEQ_METHODS:
        return {
            "paper_style": True,
            "pre_stitch_gamma_schedule": (
                "default" if method != "sequential_paper_no_prestitch"
                else "disabled"),
            "k1_bounds": list(SEQ_SEARCH_BOUNDS.get(
                method, SEQ_DEFAULT_BOUNDS)),
            "boundary_px": PAPER_BOUNDARY_PX,
            "local_search": 0,
            "skip_diagonal": False,
            "final_position_gamma": 1.0,
        }
    if method == "oracle_k1_paper":
        return {
            "paper_style": True,
            "pre_stitch_gamma_schedule": "default",
            "k1_source": "synthetic_ground_truth",
            "boundary_px": PAPER_BOUNDARY_PX,
            "local_search": 0,
            "skip_diagonal": False,
            "final_position_gamma": 1.0,
        }
    if method == "dcs_paper_joint_oracle":
        return {
            "paper_style": True,
            "n_iterations": N_ITERATIONS,
            "pre_stitch_gamma_schedule": "default",
            "k1_source": "synthetic_ground_truth",
            "k1_bounds": list(PAPER_K1_BOUNDS),
            "k1_update_gamma": GAMMA,
            "boundary_px": PAPER_BOUNDARY_PX,
            "local_search": 0,
            "skip_diagonal": False,
            "update_order": "positions_first",
            "correction_mode": "incremental",
        }
    return None


def benchmark_path(bench, name):
    return bench / Path(str(name).replace("\\", "/"))


def resolve_device(requested):
    if requested == "cpu":
        return "cpu"
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
    except ImportError:
        cuda_ok = False
    if requested == "cuda" and not cuda_ok:
        raise RuntimeError("CUDA was requested but is not available")
    return "cuda" if cuda_ok and requested in ("auto", "cuda") else "cpu"


def _gpu_context(device):
    if device != "cuda":
        return nullcontext()
    from distortcorrect_stitcher_gpu import _gpu_backend
    return _gpu_backend()


def _correct_raw_tiles(
    tiles,
    k1,
    device,
):
    if device == "cuda":
        from distortcorrect_stitcher_gpu import undistort_tiles_gpu
        return undistort_tiles_gpu(tiles, [k1], order=INTERP_ORDER)
    return undistort_tiles(tiles, [k1], order=INTERP_ORDER)


def run_dcs_paper_style(
    tiles,
    p_ini,
    device = "cpu",
    n_iterations = N_ITERATIONS,
    pre_stitch = True,
):
    stitcher_cls = (DistortCorrectStitcherGPU if device == "cuda"
                    else DistortCorrectStitcher)
    st = stitcher_cls(
        k1_bounds=PAPER_K1_BOUNDS, gamma=GAMMA, n_iterations=n_iterations,
        k1_tol=0.0, interpolation_order=INTERP_ORDER,
        pre_stitch_gamma_schedule=None if pre_stitch else [],
        ncc_threshold=0.0, sharpen=False,
        boundary_frac=BOUNDARY_FRAC, boundary_px=PAPER_BOUNDARY_PX,
        position_damping=1.0, local_search=0,
        update_order="positions_first", correction_mode="incremental",
        skip_diagonal=False,
    )
    t0 = time.time()
    res = st.run(tiles, p_ini, do_sharpen=True, verbose=False)
    dt = time.time() - t0
    hist = np.asarray(res.k1_history)
    k1 = float(np.sum(hist[:, 0])) if hist.ndim == 2 else float(np.sum(hist))
    return {
        "k1": k1,
        "k1_hist": [float(x[0]) for x in hist],
        "position_history": [np.asarray(p).tolist() for p in res.position_history]
        if res.position_history else None,
        "iterations": int(res.iterations_used),
        "positions": np.asarray(res.positions).tolist(),
        "positions_pre": np.asarray(res.positions_pre).tolist(),
        "time_s": dt,
    }


def run_sequential_paper_matched(
    tiles,
    p_ini,
    device = "cpu",
    k1_bounds = SEQ_DEFAULT_BOUNDS,
    pre_stitch = True,
):
    t0 = time.time()
    tiles_proc = sharpen_tiles(tiles)
    if pre_stitch:
        with _gpu_context(device):
            p_pre = pr_stitching(
                tiles_proc, p_ini, gamma_schedule=None, ncc_threshold=0.0,
                sharpen=False, skip_diagonal=False, verbose=False)
    else:
        p_pre = np.asarray(p_ini, dtype=int)
    stitcher_cls = (SequentialStitcherGPU if device == "cuda"
                    else SequentialStitcher)
    res = stitcher_cls(
        k1_bounds=k1_bounds, interpolation_order=INTERP_ORDER,
        gamma_schedule=[1.0], ncc_threshold=0.0, sharpen=False,
        boundary_frac=BOUNDARY_FRAC, boundary_px=PAPER_BOUNDARY_PX,
        local_search=0, skip_diagonal=False,
    ).run(tiles_proc, p_pre, do_sharpen=False, verbose=False)
    return {
        "k1": float(res.k1[0]),
        "k1_hist": [float(res.k1[0])],
        "iterations": 1,
        "positions": np.asarray(res.positions).tolist(),
        "positions_pre": np.asarray(p_pre).tolist(),
        "time_s": time.time() - t0,
    }


def run_oracle_k1_paper(
    tiles,
    p_ini,
    k1_true,
    device = "cpu",
):
    t0 = time.time()
    tiles_proc = sharpen_tiles(tiles)
    with _gpu_context(device):
        p_pre = pr_stitching(
            tiles_proc, p_ini, gamma_schedule=None, ncc_threshold=0.0,
            sharpen=False, skip_diagonal=False, verbose=False)
        tiles_corr = correct_tiles_once(
            tiles_proc, np.array([k1_true]), order=INTERP_ORDER)
        positions = pr_stitching(
            tiles_corr, p_pre, gamma_schedule=[1.0], ncc_threshold=0.0,
            sharpen=False, skip_diagonal=False, verbose=False)
    return {
        "k1": float(k1_true),
        "k1_hist": [float(k1_true)],
        "iterations": 1,
        "positions": np.asarray(positions).tolist(),
        "positions_pre": np.asarray(p_pre).tolist(),
        "time_s": time.time() - t0,
    }


def run_dcs_paper_joint_oracle(
    tiles,
    p_ini,
    k1_true,
    device = "cpu",
):
    # Diagnostic control for the joint pipeline: same paper-style schedule
    # and 25 feedback iterations, but the per-iteration k1 increment is the
    # exact residual to the injected true coefficient instead of an estimate.
    stitcher_cls = (DistortCorrectStitcherGPU if device == "cuda"
                    else DistortCorrectStitcher)
    st = stitcher_cls(
        k1_bounds=PAPER_K1_BOUNDS, gamma=GAMMA, n_iterations=N_ITERATIONS,
        k1_tol=0.0, interpolation_order=INTERP_ORDER,
        pre_stitch_gamma_schedule=None, ncc_threshold=0.0, sharpen=False,
        boundary_frac=BOUNDARY_FRAC, boundary_px=PAPER_BOUNDARY_PX,
        position_damping=1.0, local_search=0,
        update_order="positions_first", correction_mode="incremental",
        skip_diagonal=False, oracle_k1=k1_true,
    )
    t0 = time.time()
    res = st.run(tiles, p_ini, do_sharpen=True, verbose=False)
    dt = time.time() - t0
    hist = np.asarray(res.k1_history)
    k1 = float(np.sum(hist[:, 0])) if hist.ndim == 2 else float(np.sum(hist))
    return {
        "k1": k1,
        "k1_hist": [float(x[0]) for x in hist],
        "position_history": [np.asarray(p).tolist() for p in res.position_history]
        if res.position_history else None,
        "iterations": int(res.iterations_used),
        "positions": np.asarray(res.positions).tolist(),
        "positions_pre": np.asarray(res.positions_pre).tolist(),
        "time_s": dt,
    }


def run_method(
    method,
    tiles,
    p_ini,
    k1_true,
    device,
):
    if method == "dcs_paper_style":
        return run_dcs_paper_style(tiles, p_ini, device=device)
    if method in PAPER_ITERATION_COUNTS:
        return run_dcs_paper_style(
            tiles, p_ini, device=device,
            n_iterations=PAPER_ITERATION_COUNTS[method])
    if method == "dcs_paper_no_prestitch":
        return run_dcs_paper_style(tiles, p_ini, device=device,
                                   pre_stitch=False)
    if method == "sequential_paper_matched":
        return run_sequential_paper_matched(tiles, p_ini, device=device)
    if method == "sequential_paper_no_prestitch":
        return run_sequential_paper_matched(tiles, p_ini, device=device,
                                            pre_stitch=False)
    if method in SEQ_SEARCH_BOUNDS:
        return run_sequential_paper_matched(
            tiles, p_ini, device=device,
            k1_bounds=SEQ_SEARCH_BOUNDS[method])
    if method == "oracle_k1_paper":
        return run_oracle_k1_paper(tiles, p_ini, k1_true, device=device)
    if method == "dcs_paper_joint_oracle":
        return run_dcs_paper_joint_oracle(tiles, p_ini, k1_true, device=device)
    raise ValueError(f"unknown method: {method}")


def process_case(
    bench,
    meta,
    source_crops,
    out_dir,
    methods,
    device = "auto",
):
    device = resolve_device(device)
    case = meta["case"]
    d = np.load(benchmark_path(bench, meta["file"]))
    tiles = d["tiles"]
    p_true = d["positions_true"]
    p_ini = d["positions_ini"]
    k1_true = float(d["true_k1"])
    k2_true = float(d["true_k2"]) if "true_k2" in d.files else 0.0
    noise = int(meta["position_noise_max_px"])
    ls = LOCAL_SEARCH
    source_crop = source_crops[meta["crop_id"]]

    for method in methods:
        rec = {"case": case, "method": method, "status": "ok",
               "k1_true": k1_true, "noise": noise, "ls": ls,
               "k2_true": k2_true,
               "device": device,
               "protocol_version": PROTOCOL_VERSION,
               "mi_quantization": MI_QUANTIZATION.copy(),
               "warp_backend": (WARP_BACKEND if device == "cuda"
                               else "scipy_spline"),
               "joint_k1_tol": K1_TOL,
               "joint_update_order": UPDATE_ORDER}
        settings = method_settings(method)
        if settings is not None:
            rec["method_settings"] = settings
        out_path = out_dir / f"{case}__{method}.json"
        if out_path.exists():
            try:
                old = json.loads(out_path.read_text("utf-8"))
            except Exception as exc:
                raise RuntimeError(
                    f"cannot safely inspect existing result {out_path}: {exc}")
            old_cfg = (old.get("protocol_version"), old.get("ls"),
                       old.get("joint_k1_tol"),
                       old.get("joint_update_order"), old.get("device"),
                       old.get("warp_backend"),
                       old.get("method_settings"))
            warp_backend = WARP_BACKEND if device == "cuda" else "scipy_spline"
            new_cfg = (PROTOCOL_VERSION, ls, K1_TOL,
                       UPDATE_ORDER, device, warp_backend,
                       settings)
            if (old.get("status") == "ok" or old.get("protocol_version")) \
                    and old_cfg != new_cfg:
                raise RuntimeError(
                    f"{out_path} uses protocol {old_cfg}, not {new_cfg}; "
                    "use a separate output directory for each protocol")
        try:
            r = run_method(method, tiles, p_ini, k1_true, device)

            pos_rmse, pos_mae, pos_max = pos_stats(
                np.array(r["positions"]), p_true)
            pre_rmse, pre_mae, _ = pos_stats(
                np.array(r["positions_pre"]), p_true)
            if method in JOINT_METHODS:
                search_bounds, search_gamma = PAPER_K1_BOUNDS, GAMMA
            elif method in SEQ_METHODS:
                search_bounds = SEQ_SEARCH_BOUNDS.get(
                    method, SEQ_DEFAULT_BOUNDS)
                search_gamma = 1.0
            elif method in ("oracle_k1_paper", "dcs_paper_joint_oracle"):
                search_bounds, search_gamma = None, None
            else:
                raise ValueError(f"missing search settings for {method}")

            rec.update({
                "k1": r["k1"],
                "k1_err": abs(r["k1"] - k1_true),
                "k1_signed": r["k1"] - k1_true,
                "k1_hist": r["k1_hist"],
                "position_history": r.get("position_history"),
                "iterations": r["iterations"],
                "positions": r["positions"],
                "positions_pre": r["positions_pre"],
                "pos_rmse": pos_rmse,
                "pos_mae": pos_mae,
                "pos_max": pos_max,
                "pre_rmse": pre_rmse,
                "pre_mae": pre_mae,
                "at_bound": (False if search_bounds is None else at_bound(
                    r["k1_hist"], search_bounds, search_gamma)),
                "time_s": round(r["time_s"], 2),
            })
            corr = _correct_raw_tiles(tiles, r["k1"], device)
            distortion_metrics = metrics_vs_source(
                corr, p_true, source_crop, border=BORDER)
            rec.update({f"distortion_{k}": v
                        for k, v in distortion_metrics.items()})

            p_hat = np.asarray(r["positions"], dtype=float)
            p_eval = p_hat - p_hat[0] + np.asarray(p_true, dtype=float)[0]
            mosaic_metrics = metrics_vs_source(
                corr, p_eval, source_crop, border=BORDER,
                evaluation_positions=p_true)
            rec.update(mosaic_metrics)
            rec["seam_true"] = seam_error(corr, p_true, border=BORDER)
            rec["seam_est"] = seam_error(
                corr, np.round(p_eval).astype(int),
                border=BORDER)
        except Exception as exc:
            rec["status"] = "failed"
            rec["error"] = f"{type(exc).__name__}: {exc}"

        with out_path.open("w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        print(f"{case} {method}: {rec['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=str, default="all",
                        help="comma-separated case names or 'all'")
    parser.add_argument("--methods", type=str, default=",".join(PRIMARY_METHODS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    args = parser.parse_args()

    manifest = json.loads((args.bench / "manifest.json").read_text("utf-8"))
    source_crops = {}
    for c in manifest["crops"]:
        source_crops[c["id"]] = np.asarray(
            tifffile.imread(benchmark_path(args.bench, c["file"]))
        )

    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    if not methods:
        raise ValueError("at least one method is required")
    if len(methods) != len(set(methods)):
        raise ValueError("method list contains duplicates")
    unknown_methods = sorted(set(methods) - set(METHODS))
    if unknown_methods:
        raise ValueError(f"unknown methods: {', '.join(unknown_methods)}")
    if args.cases == "all":
        cases = [m for m in manifest["cases"]]
    else:
        wanted = {name.strip() for name in args.cases.split(",") if name.strip()}
        if not wanted:
            raise ValueError("case list is empty")
        cases = [m for m in manifest["cases"] if m["case"] in wanted]
        found = {m["case"] for m in cases}
        missing = sorted(wanted - found)
        if missing:
            raise ValueError(f"unknown cases: {', '.join(missing)}")

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for meta in cases:
        process_case(
            args.bench, meta, source_crops, out_dir, methods,
            device=args.device)


if __name__ == "__main__":
    main()
