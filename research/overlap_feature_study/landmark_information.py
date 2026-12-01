"""Oracle-correspondence diagnostic, not an attention or image-matching method.

For a 1024-pixel tile, undistorted coordinates are normalized by 512 pixels.
The synthetic camera is F_k(u) = u * (1 + k * ||u||**2). A planar scene is
observed by two same-lens tiles with a horizontal displacement. Correspondences
are supplied perfectly; the estimator sees noisy, distorted coordinates only.

This script isolates geometric information from actual detection and matching.
Independent Gaussian localization errors are added in each view. The estimator
jointly fits displacement and shared k using a forward prediction residual.
The per-case output, a grouped summary and a figure are deterministic for the
recorded software versions and random seeds. See LANDMARK_PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parent
HALF_TILE = 512.0
OVERLAPS = (0.10, 0.25, 0.50, 0.75, 0.95, 1.0)
POINT_COUNTS = (8, 32, 128)
DISTORTIONS = (-0.04, -0.008, 0.0, 0.008, 0.04)
SIGMA_PX = 0.25
K_BOUND = 0.05


def distort(points: np.ndarray, k: float) -> np.ndarray:
    return points * (1.0 + k * np.sum(points * points, axis=1, keepdims=True))


def undistort(points: np.ndarray, k: float) -> np.ndarray:
    """Invert the radial map by Newton iterations on the radial distance."""
    rd = np.linalg.norm(points, axis=1)
    ru = rd.copy()
    for _ in range(8):
        ru -= (ru + k * ru**3 - rd) / (1.0 + 3.0 * k * ru**2)
    return points * np.divide(ru, rd, out=np.ones_like(ru), where=rd > 1e-14)[:, None]


def prediction(params: np.ndarray, observed_a: np.ndarray) -> np.ndarray:
    dx, dy, k = params
    return distort(undistort(observed_a, k) - np.array([dx, dy]), k)


def residual(params: np.ndarray, observed_a: np.ndarray, observed_b: np.ndarray) -> np.ndarray:
    return ((prediction(params, observed_a) - observed_b) * HALF_TILE).ravel()


def visible_landmarks(rng: np.random.Generator, overlap: float, _k: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample common points visible in both views across all tested k values."""
    shift = np.array([2.0 * (1.0 - overlap), 0.0])
    selected = []
    for _ in range(100):
        # A fixed batch keeps the first 8 and 32 points nested within 128.
        samples = rng.random((1024, 2))
        p = np.column_stack((1 - 2 * overlap + 2 * overlap * samples[:, 0],
                             -0.95 + 1.9 * samples[:, 1]))
        # Positive k expands radius most, so this acceptance rule gives the
        # same coordinates for each k at a given overlap, point count and seed.
        max_k = max(DISTORTIONS)
        a = distort(p, max_k)
        b = distort(p - shift, max_k)
        good = (np.max(np.abs(a), axis=1) < 0.999) & (np.max(np.abs(b), axis=1) < 0.999)
        selected.extend(p[good])
        if len(selected) >= n:
            q = np.asarray(selected[:n])
            return q, q - shift
    raise RuntimeError(f"Insufficient visible features: overlap={overlap}, k={_k}")


def radial_information(a: np.ndarray, b: np.ndarray, true_shift: np.ndarray, true_k: float) -> float:
    """Norm of the k Jacobian after projecting out both translation columns.

    This diagnostic uses noiseless ground truth only *after* rendering. It is
    never supplied to the estimator. The value is in pixel residual per k unit.
    """
    theta = np.array([true_shift[0], true_shift[1], true_k])
    cols = []
    for j in range(3):
        step = np.zeros(3)
        step[j] = 1e-6
        cols.append((residual(theta + step, a, b) - residual(theta - step, a, b)) / (2e-6))
    jac = np.column_stack(cols)
    remaining = jac[:, 2] - jac[:, :2] @ np.linalg.lstsq(jac[:, :2], jac[:, 2], rcond=None)[0]
    return float(np.linalg.norm(remaining))


def heldout_warp_error(true_k: float, fitted_k: float) -> float:
    grid = np.linspace(-0.9, 0.9, 15)
    x, y = np.meshgrid(grid, grid)
    u = np.column_stack((x.ravel(), y.ravel()))
    estimate = undistort(distort(u, true_k), fitted_k)
    return float(np.sqrt(np.mean(np.sum((estimate - u) ** 2, axis=1))) * HALF_TILE)


def run_case(overlap: float, n: int, k: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ua, ub = visible_landmarks(rng, overlap, k, n)
    clean_a, clean_b = distort(ua, k), distort(ub, k)
    # Separate streams preserve paired localization errors as n increases.
    za = clean_a + np.random.default_rng(seed + 1_000_000).normal(0, SIGMA_PX / HALF_TILE, clean_a.shape)
    zb = clean_b + np.random.default_rng(seed + 2_000_000).normal(0, SIGMA_PX / HALF_TILE, clean_b.shape)
    shift = np.array([2 * (1 - overlap), 0.0])
    info = radial_information(clean_a, clean_b, shift, k)
    row = {"seed": seed, "overlap": overlap, "points": n, "true_k": k,
           "localization_sigma_px_per_view": SIGMA_PX,
           "radial_information_px_per_k": info}
    if overlap == 1.0:
        # A shared distortion cancels at identical view coordinates: the
        # radial parameter is unidentifiable, whatever an optimizer returns.
        delta = np.mean(za - zb, axis=0)
        row.update(status="unidentifiable_shared_k", estimated_k="", k_abs_error="",
                   translation_error_px=float(np.linalg.norm(delta) * HALF_TILE),
                   heldout_warp_rmse_px="", at_bound="", optimizer_success="")
        return row
    initial_shift = np.median(za - zb, axis=0)
    initial = np.array([initial_shift[0], initial_shift[1], 0.0])
    fit = least_squares(residual, initial, args=(za, zb),
                        bounds=([-2.5, -2.5, -K_BOUND], [2.5, 2.5, K_BOUND]),
                        max_nfev=100, xtol=1e-9, ftol=1e-9, gtol=1e-9)
    estimated_k = float(fit.x[2])
    row.update(status="ok" if fit.success else "optimizer_failure",
               estimated_k=estimated_k, k_abs_error=abs(estimated_k - k),
               translation_error_px=float(np.linalg.norm(fit.x[:2] - shift) * HALF_TILE),
               heldout_warp_rmse_px=heldout_warp_error(k, estimated_k),
               at_bound=abs(estimated_k) >= K_BOUND - 1e-4, optimizer_success=bool(fit.success))
    return row


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for overlap in OVERLAPS:
        for n in POINT_COUNTS:
            for k in DISTORTIONS:
                group = [r for r in rows if r["overlap"] == overlap and r["points"] == n and r["true_k"] == k]
                fitted = [r for r in group if r["status"] == "ok"]
                median = lambda name: float(np.median([r[name] for r in fitted])) if fitted else ""
                out.append({"overlap": overlap, "points": n, "true_k": k, "cases": len(group),
                            "fitted_cases": len(fitted),
                            "unidentifiable_cases": sum(r["status"] == "unidentifiable_shared_k" for r in group),
                            "optimizer_failures": sum(r["status"] == "optimizer_failure" for r in group),
                            "median_k_abs_error": median("k_abs_error"),
                            "median_translation_error_px": float(np.median([r["translation_error_px"] for r in group])),
                            "median_heldout_warp_rmse_px": median("heldout_warp_rmse_px"),
                            "bound_fraction_of_fits": float(np.mean([r["at_bound"] for r in fitted])) if fitted else "",
                            "median_information_px_per_k": float(np.median([r["radial_information_px_per_k"] for r in group]))})
    return out


def plot_summary(summary: list[dict], dest: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for n in POINT_COUNTS:
        groups = [r for r in summary if r["points"] == n and r["true_k"] == 0.008]
        xs = [100 * r["overlap"] for r in groups]
        axes[0].plot(xs, [r["median_information_px_per_k"] for r in groups], "o-", label=f"{n} matches")
        axes[1].plot(xs[:-1], [r["median_k_abs_error"] for r in groups[:-1]], "o-", label=f"{n} matches")
        axes[2].plot(xs, [r["median_translation_error_px"] for r in groups], "o-", label=f"{n} matches")
    axes[0].set_ylabel("Distortion information (px / k)")
    axes[1].set_ylabel("Median absolute k error")
    axes[2].set_ylabel("Median translation error (px)")
    for ax in axes:
        ax.set_xlabel("Nominal overlap (%)")
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("Oracle correspondences, shared k = 0.008; 100% overlap leaves k unidentifiable")
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--out", type=Path, default=ROOT / "landmark_results")
    args = parser.parse_args()
    if not 1 <= args.replicates <= 1000:
        parser.error("replicates must be between 1 and 1000")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [run_case(overlap, n, k, 31000 + seed)
            for overlap in OVERLAPS for n in POINT_COUNTS
            for k in DISTORTIONS for seed in range(args.replicates)]
    summary = summarize(rows)
    save_csv(args.out / "landmark_cases.csv", rows)
    save_csv(args.out / "landmark_summary.csv", summary)
    plot_summary(summary, args.out / "landmark_information.png")
    meta = {"purpose": "idealized shared-lens identifiability with oracle correspondences",
            "replicates": args.replicates, "seeds": [31000, 31000 + args.replicates - 1],
            "tile_width_px": int(2 * HALF_TILE), "overlap": OVERLAPS, "point_counts": POINT_COUNTS,
            "k_values": DISTORTIONS, "noise_sigma_px_per_view": SIGMA_PX,
            "fit_k_bound": K_BOUND, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
            "warning": "At 100% overlap shared k is unidentifiable and not estimated. No 0% overlap landmarks exist."}
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} cases and {len(summary)} condition summaries to {args.out}")


if __name__ == "__main__":
    main()
