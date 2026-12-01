"""Small, reproducible microscopy-derived overlap/registration probe.

This is a simulator driven by one public human-mitosis micrograph. The image
is cropped into overlapping tiles, then each tile is resampled under known
radial distortion. The copies are therefore not separately acquired tiles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
import scipy
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "mitosis.tif"
SOURCE_SHA256 = "2751ba667c4067c5d30817cff004aa06f6f6287f1cdbb5b8c9c6a500308cb456"
TILE_SIZE = 240
HALF = TILE_SIZE / 2.0
OVERLAPS = (0.10, 0.25, 0.50, 0.75, 0.90)
SIGNED_K = (-0.04, -0.008, 0.0, 0.008, 0.04)
Y_ORIGINS = (16, 136, 256)
MATCH_THRESHOLD_PX = 3.0
RANSAC_THRESHOLD_PX = 3.0
ACCURACY_THRESHOLD_PX = 2.0
INITIAL_K_GRID = (-0.04, -0.008, 0.0, 0.008, 0.04)


def stable_seed(*parts: Any) -> int:
    value = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def distort(points: np.ndarray, k1: float) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    r2 = np.sum(points * points, axis=-1, keepdims=True)
    return points * (1.0 + float(k1) * r2)


def undistort(points: np.ndarray, k1: float) -> np.ndarray:
    """Invert q = p(1 + k1*|p|^2) using Newton iterations on radius."""
    q = np.asarray(points, dtype=float)
    q_radius = np.linalg.norm(q, axis=-1)
    radius = q_radius.copy()
    converged = q_radius < 1e-12
    for _ in range(60):
        derivative = 1.0 + 3.0 * float(k1) * radius * radius
        if np.any(derivative <= 1e-8):
            raise ValueError("Radial inverse reached a non-monotone branch")
        step = (radius * (1.0 + float(k1) * radius * radius) - q_radius) / derivative
        radius = np.maximum(0.0, radius - step)
        converged |= np.abs(step) < 1e-12
        if bool(np.all(converged)):
            break
    if not np.all(converged):
        raise ValueError("Radial inverse did not converge")
    scale = np.ones_like(q_radius)
    nonzero = q_radius >= 1e-12
    scale[nonzero] = radius[nonzero] / q_radius[nonzero]
    return q * scale[..., None]


def render_tile(source: np.ndarray, origin: tuple[float, float], k1: float) -> np.ndarray:
    """Resample a source-plane tile as an observed distorted sensor image."""
    yy, xx = np.mgrid[0:TILE_SIZE, 0:TILE_SIZE]
    observed = np.column_stack([xx.ravel(), yy.ravel()])
    observed_norm = (observed - HALF) / HALF
    ideal_norm = undistort(observed_norm, k1)
    world = np.asarray(origin, dtype=float) + HALF + ideal_norm * HALF
    sampled = map_coordinates(
        source,
        [world[:, 1], world[:, 0]],
        order=1,
        mode="constant",
        cval=np.nan,
    ).reshape(TILE_SIZE, TILE_SIZE)
    if not np.all(np.isfinite(sampled)):
        raise ValueError("A rendered tile samples outside the source image")
    return sampled.astype(np.float32)


def extract_features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find bright blobs and make normalized 13x13 local descriptors."""
    dog = gaussian_filter(image, sigma=1.1) - gaussian_filter(image, sigma=2.2)
    maxima = dog == maximum_filter(dog, size=9, mode="nearest")
    ys, xs = np.where(maxima & (dog > 0.008))
    if len(xs) == 0:
        return np.empty((0, 2)), np.empty((0, 169))
    response_order = np.argsort(dog[ys, xs])[::-1]
    radius = 6
    accepted: list[tuple[int, int]] = []
    for index in response_order:
        y, x = int(ys[index]), int(xs[index])
        if y < radius or x < radius or y >= image.shape[0] - radius or x >= image.shape[1] - radius:
            continue
        if any((y - old_y) ** 2 + (x - old_x) ** 2 < 9.0**2 for old_y, old_x in accepted):
            continue
        accepted.append((y, x))
        if len(accepted) >= 1000:
            break
    points = np.asarray([[x, y] for y, x in accepted], dtype=float)
    descriptors = []
    for y, x in accepted:
        patch = image[y - radius : y + radius + 1, x - radius : x + radius + 1].astype(float)
        patch = patch - patch.mean()
        patch /= max(float(patch.std()), 1e-5)
        descriptors.append(patch.ravel())
    return points, np.asarray(descriptors, dtype=float)


def match_features(
    points_a: np.ndarray,
    descriptors_a: np.ndarray,
    points_b: np.ndarray,
    descriptors_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mutual-nearest descriptor pairs passing a two-sided ratio screen."""
    if len(descriptors_a) < 2 or len(descriptors_b) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    distances = cdist(descriptors_a, descriptors_b, metric="euclidean")
    nearest_b = np.argmin(distances, axis=1)
    two_a = np.partition(distances, 1, axis=1)[:, :2]
    ratio_a = two_a.min(axis=1) / np.maximum(two_a.max(axis=1), 1e-9)
    nearest_a = np.argmin(distances, axis=0)
    two_b = np.partition(distances, 1, axis=0)[:2, :]
    ratio_b = two_b.min(axis=0) / np.maximum(two_b.max(axis=0), 1e-9)
    idx_a = np.arange(len(points_a))
    keep = (
        (ratio_a < 0.88)
        & (nearest_a[nearest_b] == idx_a)
        & (ratio_b[nearest_b] < 0.88)
    )
    return points_a[keep], points_b[nearest_b[keep]]


def observed_to_world(points: np.ndarray, origin: tuple[float, float], k1: float) -> np.ndarray:
    points_norm = (np.asarray(points, dtype=float) - HALF) / HALF
    return np.asarray(origin, dtype=float) + HALF + undistort(points_norm, k1) * HALF


def world_to_observed(points: np.ndarray, origin: tuple[float, float], k1: float) -> np.ndarray:
    ideal_norm = (np.asarray(points, dtype=float) - np.asarray(origin, dtype=float) - HALF) / HALF
    return distort(ideal_norm, k1) * HALF + HALF


def apply_homography(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    mapped = homogeneous @ homography.T
    denom = mapped[:, 2]
    safe_denom = np.where(np.abs(denom) < 1e-10, np.nan, denom)
    return mapped[:, :2] / safe_denom[:, None]


def normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.mean(points, axis=0)
    mean_distance = np.mean(np.linalg.norm(points - center, axis=1))
    scale = math.sqrt(2.0) / max(float(mean_distance), 1e-9)
    matrix = np.array(
        [[scale, 0.0, -scale * center[0]], [0.0, scale, -scale * center[1]], [0.0, 0.0, 1.0]]
    )
    return apply_homography(points, matrix), matrix


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    if len(src) < 4:
        return None
    src_norm, t_src = normalize_points(src)
    dst_norm, t_dst = normalize_points(dst)
    rows = []
    for (x, y), (u, v) in zip(src_norm, dst_norm):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    try:
        matrix = np.asarray(rows, dtype=float)
        _, _, vt = np.linalg.svd(matrix, full_matrices=matrix.shape[0] < 9)
        result = np.linalg.inv(t_dst) @ vt[-1].reshape(3, 3) @ t_src
    except np.linalg.LinAlgError:
        return None
    if abs(result[2, 2]) < 1e-10:
        return None
    result /= result[2, 2]
    return result if np.all(np.isfinite(result)) else None


def ransac_homography(src: np.ndarray, dst: np.ndarray, seed: int) -> dict[str, Any]:
    count = len(src)
    empty = np.zeros(count, dtype=bool)
    if count < 4:
        return {"H": None, "inliers": empty}
    rng = np.random.default_rng(seed)
    best_h, best_inliers, best_median = None, empty, math.inf
    for _ in range(200):
        sample = rng.choice(count, size=4, replace=False)
        candidate = fit_homography(src[sample], dst[sample])
        if candidate is None:
            continue
        errors = np.linalg.norm(apply_homography(src, candidate) - dst, axis=1)
        inliers = np.isfinite(errors) & (errors <= RANSAC_THRESHOLD_PX)
        n_inliers = int(inliers.sum())
        median = float(np.median(errors[inliers])) if n_inliers else math.inf
        if n_inliers > int(best_inliers.sum()) or (n_inliers == int(best_inliers.sum()) and median < best_median):
            best_h, best_inliers, best_median = candidate, inliers, median
    if int(best_inliers.sum()) >= 4:
        refined = fit_homography(src[best_inliers], dst[best_inliers])
        if refined is not None:
            errors = np.linalg.norm(apply_homography(src, refined) - dst, axis=1)
            best_h = refined
            best_inliers = np.isfinite(errors) & (errors <= RANSAC_THRESHOLD_PX)
    return {"H": best_h, "inliers": best_inliers}


def ransac_offset(src: np.ndarray, dst: np.ndarray, threshold: float, seed: int) -> dict[str, Any]:
    count = len(src)
    empty = np.zeros(count, dtype=bool)
    if count == 0:
        return {"offset": None, "inliers": empty}
    offsets = np.asarray(dst, dtype=float) - np.asarray(src, dtype=float)
    rng = np.random.default_rng(seed)
    candidates = np.arange(count)
    if count > 200:
        candidates = rng.choice(count, 200, replace=False)
    best_offset, best_inliers, best_median = None, empty, math.inf
    for index in candidates:
        candidate = offsets[index]
        errors = np.linalg.norm(offsets - candidate, axis=1)
        inliers = errors <= threshold
        n_inliers = int(inliers.sum())
        median = float(np.median(errors[inliers])) if n_inliers else math.inf
        if n_inliers > int(best_inliers.sum()) or (n_inliers == int(best_inliers.sum()) and median < best_median):
            best_offset, best_inliers, best_median = candidate, inliers, median
    if best_offset is not None and best_inliers.any():
        best_offset = np.median(offsets[best_inliers], axis=0)
        best_inliers = np.linalg.norm(offsets - best_offset, axis=1) <= threshold
    return {"offset": best_offset, "inliers": best_inliers}


def radial_prediction(src_pixels: np.ndarray, offset: np.ndarray, k_a: float, k_b: float) -> np.ndarray:
    ideal_a = undistort((np.asarray(src_pixels, dtype=float) - HALF) / HALF, k_a)
    ideal_b = ideal_a + np.asarray(offset, dtype=float)
    return distort(ideal_b, k_b) * HALF + HALF


def fit_radial_translation(
    src: np.ndarray,
    dst: np.ndarray,
    mode: str,
    seed: int,
) -> dict[str, Any]:
    """Grid-start RANSAC plus robust fit of known shared/opposite radial family."""
    if len(src) < 4:
        return {"offset": None, "k_a": math.nan, "k_b": math.nan, "inliers": np.zeros(len(src), bool), "solver_success": False}
    src_norm = (np.asarray(src, dtype=float) - HALF) / HALF
    dst_norm = (np.asarray(dst, dtype=float) - HALF) / HALF
    candidates = [(ka, ka) for ka in INITIAL_K_GRID] if mode == "shared" else [
        (ka, kb) for ka in INITIAL_K_GRID for kb in INITIAL_K_GRID
    ]
    best = None
    for candidate_index, (ka, kb) in enumerate(candidates):
        ideal_a = undistort(src_norm, ka)
        ideal_b = undistort(dst_norm, kb)
        fit = ransac_offset(
            ideal_a,
            ideal_b,
            threshold=RANSAC_THRESHOLD_PX / HALF,
            seed=stable_seed(seed, candidate_index),
        )
        offset = fit["offset"]
        if offset is None:
            continue
        errors = np.linalg.norm((ideal_a + offset - ideal_b) * HALF, axis=1)
        inliers = np.isfinite(errors) & (errors <= RANSAC_THRESHOLD_PX)
        n_inliers = int(inliers.sum())
        median = float(np.median(errors[inliers])) if n_inliers else math.inf
        score = (n_inliers, -median)
        if n_inliers >= 4 and (best is None or score > best["score"]):
            best = {"offset": offset, "k_a": ka, "k_b": kb, "inliers": inliers, "score": score}
    if best is None:
        return {"offset": None, "k_a": math.nan, "k_b": math.nan, "inliers": np.zeros(len(src), bool), "solver_success": False}

    shared = mode == "shared"
    initial = np.r_[best["offset"], best["k_a"]] if shared else np.r_[best["offset"], best["k_a"], best["k_b"]]
    lower = np.r_[[-2.2, -2.2], -0.05] if shared else np.r_[[-2.2, -2.2], -0.05, -0.05]
    upper = np.r_[[2.2, 2.2], 0.05] if shared else np.r_[[2.2, 2.2], 0.05, 0.05]
    use = best["inliers"]

    def residual(params: np.ndarray) -> np.ndarray:
        ka = float(params[2])
        kb = ka if shared else float(params[3])
        predicted = radial_prediction(src[use], params[:2], ka, kb)
        return (predicted - dst[use]).ravel()

    try:
        fit = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=2.0,
            max_nfev=120,
        )
    except (ValueError, np.linalg.LinAlgError):
        return {"offset": None, "k_a": math.nan, "k_b": math.nan, "inliers": np.zeros(len(src), bool), "solver_success": False}
    ka = float(fit.x[2])
    kb = ka if shared else float(fit.x[3])
    errors = np.linalg.norm(radial_prediction(src, fit.x[:2], ka, kb) - dst, axis=1)
    inliers = np.isfinite(errors) & (errors <= RANSAC_THRESHOLD_PX)
    if int(inliers.sum()) < 4:
        return {"offset": fit.x[:2], "k_a": ka, "k_b": kb, "inliers": inliers, "solver_success": bool(fit.success)}
    return {"offset": fit.x[:2], "k_a": ka, "k_b": kb, "inliers": inliers, "solver_success": bool(fit.success)}


def registration_grid(
    origin_a: tuple[float, float],
    origin_b: tuple[float, float],
    k_a: float,
    k_b: float,
) -> tuple[np.ndarray, np.ndarray]:
    shift = origin_b[0] - origin_a[0]
    x = np.linspace(origin_b[0] + 0.25, origin_a[0] + TILE_SIZE - 0.25, 13)
    y = np.linspace(origin_a[1] + 0.25, origin_a[1] + TILE_SIZE - 0.25, 13)
    xx, yy = np.meshgrid(x, y)
    world = np.column_stack([xx.ravel(), yy.ravel()])
    obs_a = world_to_observed(world, origin_a, k_a)
    obs_b = world_to_observed(world, origin_b, k_b)
    valid = (
        (obs_a[:, 0] >= 2) & (obs_a[:, 0] <= TILE_SIZE - 3)
        & (obs_a[:, 1] >= 2) & (obs_a[:, 1] <= TILE_SIZE - 3)
        & (obs_b[:, 0] >= 2) & (obs_b[:, 0] <= TILE_SIZE - 3)
        & (obs_b[:, 1] >= 2) & (obs_b[:, 1] <= TILE_SIZE - 3)
    )
    if not np.any(valid):
        raise ValueError(f"No common evaluation points for shift={shift} px, k=({k_a}, {k_b})")
    return obs_a[valid], obs_b[valid]


def geometry_metrics(predicted: np.ndarray | None, truth: np.ndarray) -> tuple[float, float]:
    """Return RMSE over valid predictions and coverage of the fixed truth grid."""
    if predicted is None or len(truth) == 0:
        return math.nan, 0.0
    predicted = np.asarray(predicted, dtype=float)
    valid = np.isfinite(predicted).all(axis=1) & np.isfinite(truth).all(axis=1)
    valid &= (predicted[:, 0] >= 0) & (predicted[:, 0] <= TILE_SIZE - 1)
    valid &= (predicted[:, 1] >= 0) & (predicted[:, 1] <= TILE_SIZE - 1)
    coverage = float(np.mean(valid))
    if not np.any(valid):
        return math.nan, coverage
    errors = np.linalg.norm(predicted[valid] - truth[valid], axis=1)
    return float(np.sqrt(np.mean(errors**2))), coverage


def run_case(source: np.ndarray, y_origin: int, overlap: float, signed_k: float, mode: str) -> dict[str, Any]:
    shift = int(round(TILE_SIZE * (1.0 - overlap)))
    actual_overlap = (TILE_SIZE - shift) / TILE_SIZE
    origin_a = (16.0, float(y_origin))
    origin_b = (origin_a[0] + shift, origin_a[1])
    k_a = float(signed_k)
    k_b = float(signed_k if mode == "shared" else -signed_k)
    case_key = f"y{y_origin}_o{actual_overlap:.4f}_ka{k_a:+.3f}_kb{k_b:+.3f}_{mode}"
    image_a = render_tile(source, origin_a, k_a)
    image_b = render_tile(source, origin_b, k_b)
    points_a, desc_a = extract_features(image_a)
    points_b, desc_b = extract_features(image_b)
    match_a, match_b = match_features(points_a, desc_a, points_b, desc_b)
    world_a = observed_to_world(match_a, origin_a, k_a)
    world_b = observed_to_world(match_b, origin_b, k_b)
    match_errors = np.linalg.norm(world_a - world_b, axis=1)
    match_true = match_errors <= MATCH_THRESHOLD_PX

    seed = stable_seed("real-image-probe", case_key)
    translation_fit = ransac_offset(match_a, match_b, RANSAC_THRESHOLD_PX, seed)
    translation_ok = translation_fit["offset"] is not None and int(translation_fit["inliers"].sum()) >= 4
    homography_fit = ransac_homography(match_a, match_b, seed + 7)
    homography_ok = homography_fit["H"] is not None and int(homography_fit["inliers"].sum()) >= 4
    radial_fit = fit_radial_translation(match_a, match_b, mode, seed + 13)
    radial_ok = radial_fit["offset"] is not None and int(radial_fit["inliers"].sum()) >= 4

    eval_a, eval_b = registration_grid(origin_a, origin_b, k_a, k_b)
    translation_pred = eval_a + translation_fit["offset"] if translation_ok else None
    homography_pred = apply_homography(eval_a, homography_fit["H"]) if homography_ok else None
    radial_pred = radial_prediction(eval_a, radial_fit["offset"], radial_fit["k_a"], radial_fit["k_b"]) if radial_ok else None
    translation_rmse, translation_coverage = geometry_metrics(translation_pred, eval_b)
    homography_rmse, homography_coverage = geometry_metrics(homography_pred, eval_b)
    radial_rmse, radial_coverage = geometry_metrics(radial_pred, eval_b)
    trans_inliers = translation_fit["inliers"] if translation_ok else np.zeros(len(match_a), bool)
    homo_inliers = homography_fit["inliers"] if homography_ok else np.zeros(len(match_a), bool)
    radial_inliers = radial_fit["inliers"] if radial_ok else np.zeros(len(match_a), bool)

    return {
        "case_id": case_key,
        "source_sha256": SOURCE_SHA256,
        "y_origin_px": y_origin,
        "tile_width_px": TILE_SIZE,
        "tile_height_px": TILE_SIZE,
        "target_overlap_fraction": overlap,
        "actual_overlap_fraction": actual_overlap,
        "tile_shift_px": shift,
        "radial_mode": mode,
        "k_a_true": k_a,
        "k_b_true": k_b,
        "n_features_a": len(points_a),
        "n_features_b": len(points_b),
        "n_tentative_matches": len(match_a),
        "n_true_tentative_matches": int(match_true.sum()),
        "tentative_match_precision": float(match_true.mean()) if len(match_true) else math.nan,
        "true_match_threshold_px": MATCH_THRESHOLD_PX,
        "n_registration_eval_points": len(eval_a),
        "translation_success": translation_ok,
        "translation_inliers": int(trans_inliers.sum()),
        "translation_inlier_true_precision": float(match_true[trans_inliers].mean()) if trans_inliers.any() else math.nan,
        "translation_grid_rmse_px": translation_rmse,
        "translation_grid_coverage": translation_coverage,
        "translation_accurate": bool(translation_ok and translation_coverage >= 0.95 and math.isfinite(translation_rmse) and translation_rmse <= ACCURACY_THRESHOLD_PX),
        "translation_dx_px": float(translation_fit["offset"][0]) if translation_ok else math.nan,
        "translation_dy_px": float(translation_fit["offset"][1]) if translation_ok else math.nan,
        "homography_success": homography_ok,
        "homography_inliers": int(homo_inliers.sum()),
        "homography_inlier_true_precision": float(match_true[homo_inliers].mean()) if homo_inliers.any() else math.nan,
        "homography_grid_rmse_px": homography_rmse,
        "homography_grid_coverage": homography_coverage,
        "homography_accurate": bool(homography_ok and homography_coverage >= 0.95 and math.isfinite(homography_rmse) and homography_rmse <= ACCURACY_THRESHOLD_PX),
        "radial_success": radial_ok,
        "radial_inliers": int(radial_inliers.sum()),
        "radial_inlier_true_precision": float(match_true[radial_inliers].mean()) if radial_inliers.any() else math.nan,
        "radial_grid_rmse_px": radial_rmse,
        "radial_grid_coverage": radial_coverage,
        "radial_accurate": bool(radial_ok and radial_coverage >= 0.95 and math.isfinite(radial_rmse) and radial_rmse <= ACCURACY_THRESHOLD_PX),
        "radial_k_a_est": float(radial_fit["k_a"]) if radial_ok else math.nan,
        "radial_k_b_est": float(radial_fit["k_b"]) if radial_ok else math.nan,
        "radial_k_mean_abs_error": (abs(radial_fit["k_a"] - k_a) + abs(radial_fit["k_b"] - k_b)) / 2.0 if radial_ok else math.nan,
        "radial_solver_success": bool(radial_fit["solver_success"]),
    }


def make_summary(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["target_overlap_fraction", "actual_overlap_fraction", "radial_mode", "k_a_true", "k_b_true"]
    metrics = [
        "n_features_a", "n_features_b", "n_tentative_matches", "n_true_tentative_matches",
        "tentative_match_precision", "translation_success", "translation_inliers",
        "translation_inlier_true_precision", "translation_grid_rmse_px", "translation_grid_coverage", "translation_accurate",
        "homography_success", "homography_inliers", "homography_inlier_true_precision",
        "homography_grid_rmse_px", "homography_grid_coverage", "homography_accurate", "radial_success", "radial_inliers",
        "radial_inlier_true_precision", "radial_grid_rmse_px", "radial_grid_coverage", "radial_accurate",
        "radial_k_a_est", "radial_k_b_est", "radial_k_mean_abs_error",
    ]
    summary = raw.groupby(keys, dropna=False)[metrics].agg(["median", "mean"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "n_tile_pairs_from_same_source", raw.groupby(keys, dropna=False).size().values)
    return summary.reset_index()


def plot_results(raw: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    shared = raw[raw["radial_mode"] == "shared"]
    selected_k = (-0.04, -0.008, 0.0, 0.008, 0.04)
    for k in selected_k:
        part = shared[np.isclose(shared["k_a_true"], k)]
        grouped = part.groupby("actual_overlap_fraction")["n_true_tentative_matches"].median().sort_index()
        axes[0].plot(100 * grouped.index.to_numpy(), grouped.to_numpy(), marker="o", label=f"k={k:+.3f}")
    axes[0].set_xlabel("Tile overlap (%)")
    axes[0].set_ylabel("Median true descriptor matches")
    axes[0].set_title("Shared distortion: true matches")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, ncol=2)

    selected = shared[np.isclose(shared["k_a_true"], 0.008) | np.isclose(shared["k_a_true"], -0.008)]
    method_columns = {
        "Observed-space translation": "translation_grid_rmse_px",
        "Observed-space homography": "homography_grid_rmse_px",
        "Radial-aware translation": "radial_grid_rmse_px",
    }
    colors = {0.008: "#2b6cb0", -0.008: "#c05621"}
    markers = {"Observed-space translation": "o", "Observed-space homography": "s", "Radial-aware translation": "^"}
    for k in (0.008, -0.008):
        part = selected[np.isclose(selected["k_a_true"], k)]
        for label, column in method_columns.items():
            grouped = part.groupby("actual_overlap_fraction")[column].median().sort_index()
            axes[1].plot(
                100 * grouped.index.to_numpy(), np.maximum(grouped.to_numpy(), 0.001),
                marker=markers[label], color=colors[k], linestyle="-" if label == "Radial-aware translation" else "--",
                label=f"{label}, k={k:+.3f}",
            )
    axes[1].set_xlabel("Tile overlap (%)")
    axes[1].set_ylabel("Median held-out grid RMSE (px; log scale)")
    axes[1].set_title("Shared weak distortion: returned fits only (0.001 px floor)")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7)
    fig.suptitle("One public human-mitosis image; three vertically shifted crop pairs")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if not SOURCE.is_file():
        parser.error(f"source image not found: {SOURCE}")
    image_hash = sha256_file(SOURCE)
    if image_hash != SOURCE_SHA256:
        parser.error(f"source checksum mismatch: expected {SOURCE_SHA256}, got {image_hash}")
    with Image.open(SOURCE) as pil_image:
        if pil_image.mode != "L" or pil_image.size != (512, 512):
            parser.error(f"unexpected source image mode/size: {pil_image.mode}, {pil_image.size}")
        source = np.asarray(pil_image, dtype=np.float32) / 255.0

    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for y_origin in Y_ORIGINS:
        for overlap in OVERLAPS:
            for k in SIGNED_K:
                modes = ("shared",) if k == 0.0 else ("shared", "opposite")
                for mode in modes:
                    cases.append(run_case(source, y_origin, overlap, k, mode))
    raw = pd.DataFrame(cases)
    summary = make_summary(raw)
    raw.to_csv(args.out / "raw_cases.csv", index=False, float_format="%.8g")
    summary.to_csv(args.out / "condition_summary.csv", index=False, float_format="%.8g")
    plot_results(raw, args.out / "overlap_feature_metrics.png")
    metadata = {
        "purpose": "Small real-microscopy-derived simulation of tile overlap, blob features, and radial registration",
        "source_image": "scikit-image human_mitosis sample / data/mitosis.tif",
        "source_url": "https://gitlab.com/scikit-image/data/-/raw/2cdc5ce89b334d28f06a58c9f0ca21aa6992a5ba/AS_09125_050116030001_D03f00d0.tif",
        "source_sha256": image_hash,
        "source_shape_yx": [512, 512],
        "source_dtype": "uint8",
        "source_license": "CC0, attributed by scikit-image documentation to David Root",
        "tile_size_px": TILE_SIZE,
        "overlap_fractions_requested": OVERLAPS,
        "signed_radial_k1_values": SIGNED_K,
        "radial_normalization": "x=(px-120)/120, y=(py-120)/120, r^2=x^2+y^2; q=p*(1+k1*r^2)",
        "shared_mode": "k_a = k_b = signed_k1",
        "opposite_mode": "k_a = signed_k1; k_b = -signed_k1",
        "source_vertical_origins_px": Y_ORIGINS,
        "tile_pair_count": len(raw),
        "replication_note": "Each condition has three crop pairs from vertically shifted regions of the same image; these are repeated regions, not independent specimens or acquisitions.",
        "feature_detector": "Difference-of-Gaussians bright maxima; 9-pixel local maxima neighborhood; 9-pixel greedy separation; z-normalized 13x13 patches",
        "matching_rule": "Mutual nearest descriptor with two-sided Lowe ratio < 0.88",
        "true_match_rule": f"Undistort both matched points to source-image coordinates; error <= {MATCH_THRESHOLD_PX} px",
        "accurate_registration_rule": f"A returned model is counted accurate when it maps at least 95% of the fixed grid inside the target tile and held-out grid RMSE <= {ACCURACY_THRESHOLD_PX} px; failures remain separate.",
        "estimators": {
            "translation": "RANSAC translation in observed tile pixels",
            "homography": "RANSAC homography in observed tile pixels",
            "radial_aware": "Correct shared/opposite camera family supplied; grid-start radial-coefficient search plus robust known-plane translation fit",
        },
        "evaluation": "Held-out common source-coordinate grid mapped into each distorted tile; RMSE in observed pixels",
        "seed_policy": "Deterministic SHA256-derived seeds from case identity",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "pillow": PIL.__version__,
        "limitations": [
            "All tile pairs are crops resampled from one public microscopy image, not separately acquired real tiles.",
            "Three vertical crop bands are correlated observations from the same image and do not estimate specimen-to-specimen variability.",
            "The synthetic radial warp is known and smooth; it does not simulate camera calibration uncertainty, motion, parallax, chromatic effects, changing illumination, or acquisition noise beyond the source image.",
            "The radial-aware comparator is supplied the correct shared/opposite camera-family form and assumes pure translation on a plane; it is not the parent project stitcher or an attention model.",
            "No attention mechanism is implemented or evaluated.",
        ],
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(raw)} tile-pair cases and {len(summary)} condition summaries to {args.out}")


if __name__ == "__main__":
    main()
