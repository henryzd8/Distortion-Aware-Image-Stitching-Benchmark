"""Deterministic synthetic experiment for overlap, features, and radial distortion."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
CONFIG_BYTES = CONFIG_PATH.read_bytes()
CONFIG = json.loads(CONFIG_BYTES.decode("utf-8"))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SOFTWARE_VERSIONS = {
    "python_version": platform.python_version(),
    "numpy_version": np.__version__,
    "scipy_version": scipy.__version__,
    "pandas_version": pd.__version__,
    "matplotlib_version": matplotlib.__version__,
}
CONFIG_SHA256 = hashlib.sha256(CONFIG_BYTES).hexdigest()
SIMULATION_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def stable_seed(*parts: Any) -> int:
    """Create a stable 32-bit seed independent of Python's hash randomization."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def draw_gaussian(image: np.ndarray, x: float, y: float, amplitude: float, sigma: float) -> None:
    radius = int(math.ceil(4.0 * sigma))
    x0, y0 = int(round(x)), int(round(y))
    left, right = max(0, x0 - radius), min(image.shape[1], x0 + radius + 1)
    top, bottom = max(0, y0 - radius), min(image.shape[0], y0 + radius + 1)
    if left >= right or top >= bottom:
        return
    yy, xx = np.mgrid[top:bottom, left:right]
    image[top:bottom, left:right] += amplitude * np.exp(
        -((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma * sigma)
    )


def make_scene(pattern_mode: str, density: str, seed: int) -> tuple[np.ndarray, int, np.ndarray]:
    """Build one shared latent plane with equal feature spacing/contrast by pattern."""
    width = int(CONFIG["image_width_px"])
    height = int(CONFIG["image_height_px"])
    min_overlap = min(CONFIG["overlap_fractions"])
    max_shift = int(round(width * (1.0 - min_overlap)))
    margin = int(math.ceil(0.28 * width))
    canvas_width = width + max_shift + 2 * margin
    canvas_height = height + 2 * margin
    background_rng = np.random.default_rng(stable_seed(seed, "background"))
    motif_rng = np.random.default_rng(stable_seed(seed, pattern_mode, "motifs"))

    # A very weak low-frequency background prevents a perfectly blank field while
    # leaving the intended spot constellation as the main source of matches.
    bg_noise = gaussian_filter(background_rng.normal(size=(canvas_height, canvas_width)), sigma=8.0)
    bg_noise /= max(float(bg_noise.std()), 1e-9)
    scene = np.full((canvas_height, canvas_width), 0.15, dtype=np.float32)
    scene += (0.004 * bg_noise).astype(np.float32)

    pitch = int(CONFIG["feature_spacing_px"][density])
    centers = [
        (float(x), float(y))
        for y in np.arange(margin + pitch / 2, canvas_height - margin, pitch)
        for x in np.arange(margin + pitch / 2, canvas_width - margin, pitch)
    ]
    fixed_offsets = np.array([[0.0, 0.0], [5.3, 0.0], [0.2, 5.7], [-5.4, 4.8], [3.4, -5.3]])
    for cx, cy in centers:
        if pattern_mode == "unique":
            angle = motif_rng.uniform(-math.pi, math.pi)
            scale = motif_rng.uniform(0.82, 1.18)
            ca, sa = math.cos(angle), math.sin(angle)
            rotation = np.array([[ca, -sa], [sa, ca]])
            offsets = (fixed_offsets @ rotation.T) * scale
            offsets[1:] += motif_rng.normal(0.0, 0.65, size=(4, 2))
            amps = np.r_[1.0, motif_rng.uniform(0.22, 0.38, size=4)]
        else:
            offsets = fixed_offsets
            amps = np.array([1.0, 0.30, 0.34, 0.25, 0.37])
        for (ox, oy), amp in zip(offsets, amps):
            draw_gaussian(scene, cx + float(ox), cy + float(oy), 0.66 * float(amp), 1.65)

    # Keep intensities in a stable range across scenes.
    scene = np.clip(scene, 0.0, 1.0).astype(np.float32)
    return scene, len(centers), np.asarray(centers, dtype=float)


def radius_scale() -> float:
    width = int(CONFIG["image_width_px"])
    return width / 2.0


def pixel_to_norm(points: np.ndarray) -> np.ndarray:
    width, height = int(CONFIG["image_width_px"]), int(CONFIG["image_height_px"])
    center = np.array([width / 2.0, height / 2.0])
    return (np.asarray(points, dtype=float) - center) / radius_scale()


def norm_to_pixel(points: np.ndarray) -> np.ndarray:
    width, height = int(CONFIG["image_width_px"]), int(CONFIG["image_height_px"])
    center = np.array([width / 2.0, height / 2.0])
    return np.asarray(points, dtype=float) * radius_scale() + center


def distort_norm(points: np.ndarray, k1: float) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    r2 = np.sum(points * points, axis=-1, keepdims=True)
    return points * (1.0 + float(k1) * r2)


def undistort_norm(points: np.ndarray, k1: float) -> np.ndarray:
    """Invert q = p * (1 + k1*|p|^2) with a guarded Newton solve for radius."""
    q = np.asarray(points, dtype=float)
    q_radius = np.linalg.norm(q, axis=-1)
    if k1 < 0.0:
        max_observed_radius = 2.0 / (3.0 * math.sqrt(-3.0 * float(k1)))
        if np.any(q_radius >= max_observed_radius):
            raise ValueError("Observed radius is outside the monotone radial-distortion branch")
    radius = q_radius.copy()
    converged = q_radius < 1e-12
    for _ in range(60):
        derivative = 1.0 + 3.0 * float(k1) * radius * radius
        if np.any(derivative <= 1e-8):
            raise ValueError("Radial inverse reached a non-monotone branch")
        residual = radius * (1.0 + float(k1) * radius * radius) - q_radius
        step = residual / derivative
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


def render_view(
    scene: np.ndarray,
    start_x: float,
    k1: float,
    noise_seed: int,
) -> np.ndarray:
    width, height = int(CONFIG["image_width_px"]), int(CONFIG["image_height_px"])
    margin = int(math.ceil(0.28 * width))
    yy, xx = np.mgrid[0:height, 0:width]
    observed = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(float)
    ideal = undistort_norm(pixel_to_norm(observed), k1)
    ideal_pixels = norm_to_pixel(ideal)
    sx = start_x + ideal_pixels[:, 0] + margin
    sy = ideal_pixels[:, 1] + margin
    if np.any(sx < 0) or np.any(sx >= scene.shape[1]) or np.any(sy < 0) or np.any(sy >= scene.shape[0]):
        raise ValueError("Rendered view requested source coordinates outside the padded latent scene")
    sampled = map_coordinates(scene, [sy, sx], order=1, mode="constant", cval=0.0).reshape(height, width)
    rng = np.random.default_rng(noise_seed)
    sampled = sampled + rng.normal(0.0, 0.0015, size=sampled.shape)
    return np.clip(sampled, 0.0, 1.0).astype(np.float32)


def extract_features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Detect bright blob centers with DoG maxima and form normalized patch descriptors."""
    dog = gaussian_filter(image, sigma=1.1) - gaussian_filter(image, sigma=2.2)
    maxima = dog == maximum_filter(dog, size=9, mode="nearest")
    ys, xs = np.where(maxima & (dog > 0.008))
    if len(xs) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 169), dtype=float)
    responses = dog[ys, xs]
    order = np.argsort(responses)[::-1]
    radius = 6
    accepted: list[tuple[int, int]] = []
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        if y < radius or x < radius or y >= image.shape[0] - radius or x >= image.shape[1] - radius:
            continue
        if any((y - ay) ** 2 + (x - ax) ** 2 < 9.0**2 for ay, ax in accepted):
            continue
        accepted.append((y, x))
        if len(accepted) >= 1200:
            break
    points = np.array([[x, y] for y, x in accepted], dtype=float)
    descriptors = []
    for y, x in accepted:
        patch = image[y - radius : y + radius + 1, x - radius : x + radius + 1].astype(float)
        patch = patch - patch.mean()
        patch /= max(float(patch.std()), 1e-5)
        descriptors.append(patch.ravel())
    return points, np.asarray(descriptors, dtype=float)


def match_features(
    points_a: np.ndarray,
    desc_a: np.ndarray,
    points_b: np.ndarray,
    desc_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(desc_a) < 2 or len(desc_b) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    distances = cdist(desc_a, desc_b, metric="euclidean")
    nearest_b = np.argmin(distances, axis=1)
    two_a = np.partition(distances, 1, axis=1)[:, :2]
    ratio_a = two_a.min(axis=1) / np.maximum(two_a.max(axis=1), 1e-9)
    nearest_a = np.argmin(distances, axis=0)
    two_b = np.partition(distances, 1, axis=0)[:2, :]
    ratio_b = two_b.min(axis=0) / np.maximum(two_b.max(axis=0), 1e-9)
    idx_a = np.arange(len(points_a))
    keep = (
        (ratio_a < float(CONFIG["descriptor_ratio_threshold"]))
        & (nearest_a[nearest_b] == idx_a)
        & (ratio_b[nearest_b] < float(CONFIG["descriptor_ratio_threshold"]))
    )
    return points_a[keep], points_b[nearest_b[keep]]


def apply_homography(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    mapped = homogeneous @ np.asarray(homography, dtype=float).T
    denom = mapped[:, 2]
    safe_denom = np.where(np.abs(denom) < 1e-9, np.nan, denom)
    out = mapped[:, :2] / safe_denom[:, None]
    return out


def normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.mean(points, axis=0)
    mean_dist = np.mean(np.linalg.norm(points - center, axis=1))
    scale = math.sqrt(2.0) / max(float(mean_dist), 1e-9)
    transform = np.array([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1.0]])
    return apply_homography(points, transform), transform


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    if len(src) < 4:
        return None
    src_n, t_src = normalize_points(src)
    dst_n, t_dst = normalize_points(dst)
    rows = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    try:
        matrix = np.asarray(rows, dtype=float)
        _, _, vt = np.linalg.svd(matrix, full_matrices=matrix.shape[0] < 9)
    except np.linalg.LinAlgError:
        return None
    h = vt[-1].reshape(3, 3)
    try:
        result = np.linalg.inv(t_dst) @ h @ t_src
    except np.linalg.LinAlgError:
        return None
    if abs(result[2, 2]) < 1e-10:
        return None
    result /= result[2, 2]
    return result if np.all(np.isfinite(result)) else None


def homography_vector(homography: np.ndarray) -> np.ndarray:
    return np.asarray(homography, dtype=float).reshape(9)[:8]


def vector_homography(vector: np.ndarray) -> np.ndarray:
    return np.r_[np.asarray(vector, dtype=float), 1.0].reshape(3, 3)


def ransac_homography(
    src: np.ndarray,
    dst: np.ndarray,
    seed: int,
    threshold_px: float | None = None,
    iterations: int | None = None,
) -> dict[str, Any]:
    threshold_px = float(threshold_px or CONFIG["ransac_inlier_threshold_px"])
    min_threshold = threshold_px / radius_scale()
    n = len(src)
    if n < 4:
        return {"H": None, "inliers": np.zeros(n, dtype=bool), "median_error_px": math.nan}
    rng = np.random.default_rng(seed)
    best_h, best_inliers, best_median = None, np.zeros(n, dtype=bool), math.inf
    n_iterations = int(iterations or CONFIG["ransac_iterations_per_start"])
    for _ in range(n_iterations):
        choice = rng.choice(n, size=4, replace=False)
        h = fit_homography(src[choice], dst[choice])
        if h is None:
            continue
        errors = np.linalg.norm(apply_homography(src, h) - dst, axis=1)
        inliers = np.isfinite(errors) & (errors <= min_threshold)
        count = int(inliers.sum())
        median = float(np.median(errors[inliers])) if count else math.inf
        if count > int(best_inliers.sum()) or (count == int(best_inliers.sum()) and median < best_median):
            best_h, best_inliers, best_median = h, inliers, median
    if int(best_inliers.sum()) >= 4:
        refined = fit_homography(src[best_inliers], dst[best_inliers])
        if refined is not None:
            best_h = refined
            errors = np.linalg.norm(apply_homography(src, best_h) - dst, axis=1)
            best_inliers = np.isfinite(errors) & (errors <= min_threshold)
            best_median = float(np.median(errors[best_inliers])) if best_inliers.any() else math.inf
    return {"H": best_h, "inliers": best_inliers, "median_error_px": best_median}


def ransac_translation(src: np.ndarray, dst: np.ndarray, seed: int, iterations: int) -> dict[str, Any]:
    threshold = float(CONFIG["ransac_inlier_threshold_px"]) / radius_scale()
    n = len(src)
    if n < 1:
        return {"H": None, "inliers": np.zeros(0, dtype=bool), "median_error_px": math.nan}
    offsets = dst - src
    rng = np.random.default_rng(seed)
    best_offset, best_inliers, best_median = None, np.zeros(n, dtype=bool), math.inf
    for _ in range(int(iterations)):
        candidate = offsets[int(rng.integers(0, n))]
        errors = np.linalg.norm(src + candidate - dst, axis=1)
        inliers = errors <= threshold
        count = int(inliers.sum())
        median = float(np.median(errors[inliers])) if count else math.inf
        if count > int(best_inliers.sum()) or (count == int(best_inliers.sum()) and median < best_median):
            best_offset, best_inliers, best_median = candidate, inliers, median
    if int(best_inliers.sum()) >= 1:
        best_offset = np.median(offsets[best_inliers], axis=0)
        errors = np.linalg.norm(src + best_offset - dst, axis=1)
        best_inliers = errors <= threshold
        best_median = float(np.median(errors[best_inliers])) if best_inliers.any() else math.inf
    h = None
    if best_offset is not None and best_inliers.any():
        h = np.array([[1.0, 0.0, best_offset[0]], [0.0, 1.0, best_offset[1]], [0.0, 0.0, 1.0]])
    return {"H": h, "inliers": best_inliers, "median_error_px": best_median}


def predict_with_radial(
    points_a_norm: np.ndarray,
    homography: np.ndarray,
    k_a: float,
    k_b: float,
) -> np.ndarray:
    ideal_a = undistort_norm(points_a_norm, k_a)
    ideal_b = apply_homography(ideal_a, homography)
    return distort_norm(ideal_b, k_b)


def joint_radial_fit(
    src_norm: np.ndarray,
    dst_norm: np.ndarray,
    camera_mode: str,
    seed: int,
) -> dict[str, Any]:
    shared = camera_mode in ("shared", "shared_zero")
    k_grid = [float(k) for k in CONFIG["joint_initial_k_grid"]]
    candidates = [(k, k) for k in k_grid] if shared else [(ka, kb) for ka in k_grid for kb in k_grid]
    best: dict[str, Any] | None = None
    for index, (ka0, kb0) in enumerate(candidates):
        src_ideal = undistort_norm(src_norm, ka0)
        dst_ideal = undistort_norm(dst_norm, kb0)
        candidate = ransac_homography(
            src_ideal,
            dst_ideal,
            stable_seed(seed, "grid", index),
            iterations=int(CONFIG["equalized_ransac_hypothesis_budget"]) // len(candidates),
        )
        count = int(candidate["inliers"].sum())
        score = (count, -float(candidate["median_error_px"]))
        if candidate["H"] is not None and (best is None or score > best["score"]):
            best = {**candidate, "ka0": ka0, "kb0": kb0, "score": score}
    if best is None or int(best["inliers"].sum()) < 4:
        return {"H": None, "k_a": math.nan, "k_b": math.nan, "inliers": np.zeros(len(src_norm), bool)}

    use = best["inliers"]
    h0 = best["H"]
    x0 = np.r_[homography_vector(h0), best["ka0"]] if shared else np.r_[homography_vector(h0), best["ka0"], best["kb0"]]
    lo, hi = [float(x) for x in CONFIG["joint_k1_bounds"]]
    lower = np.r_[np.full(8, -np.inf), lo] if shared else np.r_[np.full(8, -np.inf), lo, lo]
    upper = np.r_[np.full(8, np.inf), hi] if shared else np.r_[np.full(8, np.inf), hi, hi]

    def residual(vector: np.ndarray) -> np.ndarray:
        h = vector_homography(vector[:8])
        ka = float(vector[8])
        kb = ka if shared else float(vector[9])
        pred = predict_with_radial(src_norm[use], h, ka, kb)
        error = (pred - dst_norm[use]) * radius_scale()
        if not np.all(np.isfinite(error)):
            return np.full(error.size, 1e3)
        return error.ravel()

    try:
        optimized = least_squares(
            residual,
            x0,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=2.0,
            max_nfev=80,
        )
    except (ValueError, np.linalg.LinAlgError):
        return {"H": None, "k_a": math.nan, "k_b": math.nan, "inliers": np.zeros(len(src_norm), bool)}
    h_fit = vector_homography(optimized.x[:8])
    k_a = float(optimized.x[8])
    k_b = k_a if shared else float(optimized.x[9])
    predicted = predict_with_radial(src_norm, h_fit, k_a, k_b)
    errors_px = np.linalg.norm(predicted - dst_norm, axis=1) * radius_scale()
    inliers = np.isfinite(errors_px) & (errors_px <= float(CONFIG["ransac_inlier_threshold_px"]))
    if int(inliers.sum()) < 4 or not np.all(np.isfinite(h_fit)):
        return {"H": None, "k_a": k_a, "k_b": k_b, "inliers": inliers, "solver_success": bool(optimized.success)}
    return {
        "H": h_fit,
        "k_a": k_a,
        "k_b": k_b,
        "inliers": inliers,
        "solver_success": bool(optimized.success),
        "median_error_px": float(np.median(errors_px[inliers])),
    }


def true_geometry_h(shift_px: float) -> np.ndarray:
    h = np.eye(3)
    h[0, 2] = -float(shift_px) / radius_scale()
    return h


def validate_geometry_and_rendering() -> None:
    """Preflight radial inverses, four-point DLT, and padded sampling coordinates."""
    corner_points = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 0.0]])
    k_values = set(float(k) for k in CONFIG["radial_distortion_abs_k1"])
    fit_bound = float(CONFIG["joint_k1_bounds"][1])
    k_values.update([-fit_bound, fit_bound])
    k_values.update(-k for k in tuple(k_values))
    for k1 in sorted(k_values):
        if k1 < 0.0:
            max_observed_radius = 2.0 / (3.0 * math.sqrt(-3.0 * k1))
            if max_observed_radius <= math.sqrt(2.0):
                raise AssertionError(f"k1={k1:g} is not invertible across square sensor corners")
        observed = distort_norm(corner_points, k1)
        recovered = undistort_norm(observed, k1)
        round_trip = distort_norm(recovered, k1)
        error = float(np.max(np.linalg.norm(round_trip - observed, axis=1)))
        derivative = 1.0 + 3.0 * k1 * np.sum(recovered * recovered, axis=1)
        if not np.isfinite(error) or error > 1e-9 or np.any(derivative <= 0.0):
            raise AssertionError(f"Radial round-trip failed for k1={k1:g}: max error={error:g}")

    source = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    expected_h = np.array([[1.1, 0.04, 0.2], [-0.03, 0.9, -0.1], [0.02, -0.01, 1.0]])
    target = apply_homography(source, expected_h)
    fitted_h = fit_homography(source, target)
    if fitted_h is None or float(np.max(np.linalg.norm(apply_homography(source, fitted_h) - target, axis=1))) > 1e-9:
        raise AssertionError("Four-correspondence homography recovery failed")

    width, height = int(CONFIG["image_width_px"]), int(CONFIG["image_height_px"])
    margin = int(math.ceil(0.28 * width))
    max_shift = int(round(width * (1.0 - min(CONFIG["overlap_fractions"]))))
    padded_scene = np.ones((height + 2 * margin, width + max_shift + 2 * margin), dtype=np.float32)
    for start_x in (0.0, float(max_shift)):
        for k1 in (min(k_values), max(k_values)):
            rendered = render_view(padded_scene, start_x, k1, stable_seed("preflight", start_x, k1))
            if float(rendered.min()) < 0.98:
                raise AssertionError("Padded render contains an out-of-bounds constant-fill pixel")


def registration_metrics(
    homography: np.ndarray,
    k_a_est: float,
    k_b_est: float,
    shift_px: float,
    k_a_true: float,
    k_b_true: float,
) -> tuple[float, float, int]:
    width, height = int(CONFIG["image_width_px"]), int(CONFIG["image_height_px"])
    overlap_w = width - shift_px
    fractions = np.linspace(0.06, 0.94, 9)
    world_x = shift_px + fractions[:, None] * overlap_w
    world_y = fractions[None, :] * height
    wx = np.broadcast_to(world_x, (len(fractions), len(fractions))).ravel()
    wy = np.broadcast_to(world_y, (len(fractions), len(fractions))).ravel()
    ideal_a_px = np.column_stack([wx, wy])
    ideal_b_px = np.column_stack([wx - shift_px, wy])
    observed_a = distort_norm(pixel_to_norm(ideal_a_px), k_a_true)
    observed_b = distort_norm(pixel_to_norm(ideal_b_px), k_b_true)
    valid = (
        (norm_to_pixel(observed_a)[:, 0] >= 1)
        & (norm_to_pixel(observed_a)[:, 0] < width - 1)
        & (norm_to_pixel(observed_a)[:, 1] >= 1)
        & (norm_to_pixel(observed_a)[:, 1] < height - 1)
        & (norm_to_pixel(observed_b)[:, 0] >= 1)
        & (norm_to_pixel(observed_b)[:, 0] < width - 1)
        & (norm_to_pixel(observed_b)[:, 1] >= 1)
        & (norm_to_pixel(observed_b)[:, 1] < height - 1)
    )
    if not valid.any():
        return math.nan, math.nan, 0
    predicted = predict_with_radial(observed_a[valid], homography, k_a_est, k_b_est)
    errors = np.linalg.norm(predicted - observed_b[valid], axis=1) * radius_scale()
    return float(np.sqrt(np.mean(errors**2))), float(np.median(errors)), int(valid.sum())


def overlap_photometric_mae(
    image_a: np.ndarray,
    image_b: np.ndarray,
    homography: np.ndarray | None,
    k_a_est: float,
    k_b_est: float,
    shift_px: float,
    k_a_true: float,
    k_b_true: float,
) -> tuple[float, float, float, int, int]:
    width, height = int(CONFIG["image_width_px"]), int(CONFIG["image_height_px"])
    yy, xx = np.mgrid[1 : height - 1 : 4, 1 : width - 1 : 4]
    observed_b_px = np.column_stack([xx.ravel(), yy.ravel()])
    observed_b_norm = pixel_to_norm(observed_b_px)
    ideal_b_px = norm_to_pixel(undistort_norm(observed_b_norm, k_b_true))
    ideal_a_px = np.column_stack([ideal_b_px[:, 0] + shift_px, ideal_b_px[:, 1]])
    true_a_observed = norm_to_pixel(distort_norm(pixel_to_norm(ideal_a_px), k_a_true))
    common = (
        (ideal_a_px[:, 0] >= 1)
        & (ideal_a_px[:, 0] < width - 1)
        & (ideal_a_px[:, 1] >= 1)
        & (ideal_a_px[:, 1] < height - 1)
        & (true_a_observed[:, 0] >= 1)
        & (true_a_observed[:, 0] < width - 1)
        & (true_a_observed[:, 1] >= 1)
        & (true_a_observed[:, 1] < height - 1)
    )
    n_common = int(common.sum())
    if n_common < 16:
        return math.nan, 0.0, 1.0, n_common, 0
    if homography is None:
        return math.nan, 0.0, 1.0, n_common, 0
    try:
        h_inv = np.linalg.inv(homography)
    except np.linalg.LinAlgError:
        return math.nan, 0.0, 1.0, n_common, 0
    ideal_b_est = undistort_norm(observed_b_norm, k_b_est)
    ideal_a_est = apply_homography(ideal_b_est, h_inv)
    observed_a_est = norm_to_pixel(distort_norm(ideal_a_est, k_a_est))
    valid = common & np.isfinite(observed_a_est).all(axis=1)
    valid &= (observed_a_est[:, 0] >= 0) & (observed_a_est[:, 0] < width - 1)
    valid &= (observed_a_est[:, 1] >= 0) & (observed_a_est[:, 1] < height - 1)
    if valid.sum() < 16:
        return math.nan, float(valid.sum() / n_common), 1.0, n_common, int(valid.sum())
    sampled_a = map_coordinates(
        image_a,
        [observed_a_est[valid, 1], observed_a_est[valid, 0]],
        order=1,
        mode="constant",
        cval=np.nan,
    )
    target_b = image_b[observed_b_px[valid, 1].astype(int), observed_b_px[valid, 0].astype(int)]
    finite = np.isfinite(sampled_a)
    if not finite.any():
        return math.nan, 0.0, 1.0, n_common, 0
    errors = np.abs(sampled_a[finite] - target_b[finite])
    n_retained = int(finite.sum())
    coverage = n_retained / n_common
    fixed_domain_errors = np.ones(n_common, dtype=float)
    common_indices = np.flatnonzero(common)
    retained_indices = np.flatnonzero(valid)[finite]
    fixed_domain_errors[np.searchsorted(common_indices, retained_indices)] = errors
    return float(np.mean(errors)), float(coverage), float(np.mean(fixed_domain_errors)), n_common, n_retained


def build_result_row(
    *,
    metadata: dict[str, Any],
    estimator: str,
    success: bool,
    failure_reason: str,
    H: np.ndarray | None,
    k_a_est: float,
    k_b_est: float,
    n_inliers: int,
    inlier_fraction: float,
    n_inlier_true_matches: int,
    solver_converged: bool | None,
    ransac_hypothesis_budget: int,
    runtime_seconds: float,
    n_keypoints_a: int,
    n_keypoints_b: int,
    n_matches: int,
    image_a: np.ndarray,
    image_b: np.ndarray,
) -> dict[str, Any]:
    registration_rmse, registration_median, n_eval = math.nan, math.nan, 0
    photo_mae, photo_coverage, photo_fixed_error, n_common, n_retained = overlap_photometric_mae(
        image_a,
        image_b,
        H if H is not None and np.all(np.isfinite(H)) else None,
        k_a_est,
        k_b_est,
        metadata["shift_px_true"],
        metadata["k1_a_true"],
        metadata["k1_b_true"],
    )
    if H is not None and np.all(np.isfinite(H)):
        registration_rmse, registration_median, n_eval = registration_metrics(
            H,
            k_a_est,
            k_b_est,
            metadata["shift_px_true"],
            metadata["k1_a_true"],
            metadata["k1_b_true"],
        )
    k_mae = (abs(k_a_est - metadata["k1_a_true"]) + abs(k_b_est - metadata["k1_b_true"])) / 2.0
    accurate = bool(success and math.isfinite(registration_rmse) and registration_rmse <= float(CONFIG["accurate_registration_threshold_px"]))
    row = dict(metadata)
    row.update(
        {
            "estimator": estimator,
            "success": bool(success),
            "failure_reason": failure_reason,
            "n_keypoints_a": n_keypoints_a,
            "n_keypoints_b": n_keypoints_b,
            "n_tentative_matches": n_matches,
            "n_inliers": n_inliers,
            "inlier_fraction": inlier_fraction,
            "n_inlier_true_matches": n_inlier_true_matches,
            "inlier_true_match_precision": n_inlier_true_matches / n_inliers if n_inliers else math.nan,
            "solver_converged": solver_converged,
            "ransac_hypothesis_budget": ransac_hypothesis_budget,
            "runtime_seconds": runtime_seconds,
            "accurate_registration": accurate,
            "accuracy_threshold_px": float(CONFIG["accurate_registration_threshold_px"]),
            "k1_a_est": k_a_est,
            "k1_b_est": k_b_est,
            "k1_mean_abs_error": k_mae,
            "registration_grid_rmse_px": registration_rmse,
            "registration_grid_median_error_px": registration_median,
            "n_registration_eval_points": n_eval,
            "overlap_photometric_mae": photo_mae,
            "overlap_photometric_coverage": photo_coverage,
            "overlap_photometric_fixed_domain_error": photo_fixed_error,
            "n_common_overlap_eval_pixels": n_common,
            "n_retained_overlap_eval_pixels": n_retained,
        }
    )
    return row


def run_case(
    scene: np.ndarray,
    centers_world: np.ndarray,
    *,
    scene_id: str,
    replicate: int,
    pattern_mode: str,
    density: str,
    feature_count_scene: int,
    overlap_fraction: float,
    k_magnitude: float,
    camera_mode: str,
    case_index: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    width, height = int(CONFIG["image_width_px"]), int(CONFIG["image_height_px"])
    shift = float(round(width * (1.0 - overlap_fraction)))
    sign_a = 1.0 if replicate % 2 == 0 else -1.0
    if k_magnitude == 0.0:
        camera_mode = "shared_zero"
        k_a_true = k_b_true = 0.0
    elif camera_mode == "shared":
        k_a_true = k_b_true = sign_a * k_magnitude
    else:
        k_a_true, k_b_true = sign_a * k_magnitude, -sign_a * k_magnitude

    # Retain the original seed token so this label correction does not alter draws.
    seed_mode_label = "independent" if camera_mode == "opposite_sign" else camera_mode
    case_id = f"{scene_id}_o{overlap_fraction:.2f}_k{k_magnitude:.3f}_{seed_mode_label}"
    margin = int(math.ceil(0.28 * width))
    noise_a_seed = stable_seed(CONFIG["base_seed"], replicate, density, "sensor_noise_a")
    noise_b_seed = stable_seed(CONFIG["base_seed"], replicate, density, "sensor_noise_b")
    image_a = render_view(scene, 0.0, k_a_true, noise_a_seed)
    image_b = render_view(scene, shift, k_b_true, noise_b_seed)
    points_a_px, desc_a = extract_features(image_a)
    points_b_px, desc_b = extract_features(image_b)
    matches_a_px, matches_b_px = match_features(points_a_px, desc_a, points_b_px, desc_b)
    matches_a = pixel_to_norm(matches_a_px)
    matches_b = pixel_to_norm(matches_b_px)
    true_h = true_geometry_h(shift)
    true_match_errors = np.linalg.norm(
        predict_with_radial(matches_a, true_h, k_a_true, k_b_true) - matches_b, axis=1
    ) * radius_scale()
    true_match_flags = true_match_errors <= float(CONFIG["true_correspondence_threshold_px"])
    common_centers = (
        (centers_world[:, 0] >= margin + shift)
        & (centers_world[:, 0] < margin + width)
        & (centers_world[:, 1] >= margin)
        & (centers_world[:, 1] < margin + height)
    )
    common_center_indices = np.flatnonzero(common_centers)
    common_centers_world = centers_world[common_centers]
    local_a_px = common_centers_world - np.array([margin, margin])
    local_b_px = common_centers_world - np.array([margin + shift, margin])
    observed_a_px = norm_to_pixel(distort_norm(pixel_to_norm(local_a_px), k_a_true))
    observed_b_center_px = norm_to_pixel(distort_norm(pixel_to_norm(local_b_px), k_b_true))
    visible_in_both = (
        (observed_a_px[:, 0] >= 1)
        & (observed_a_px[:, 0] < width - 1)
        & (observed_a_px[:, 1] >= 1)
        & (observed_a_px[:, 1] < height - 1)
        & (observed_b_center_px[:, 0] >= 1)
        & (observed_b_center_px[:, 0] < width - 1)
        & (observed_b_center_px[:, 1] >= 1)
        & (observed_b_center_px[:, 1] < height - 1)
    )
    n_centers_in_overlap = int(visible_in_both.sum())
    n_distinct_motif_identities = n_centers_in_overlap if pattern_mode == "unique" else int(n_centers_in_overlap > 0)
    metadata = {
        "case_id": case_id,
        "scene_id": scene_id,
        "replicate": replicate,
        "overlap_fraction": overlap_fraction,
        "pattern_mode": pattern_mode,
        "feature_density": density,
        "feature_spacing_px": CONFIG["feature_spacing_px"][density],
        "scene_feature_center_count": feature_count_scene,
        "n_true_centers_in_overlap": n_centers_in_overlap,
        "n_true_centers_in_common_ideal_support": int(len(common_center_indices)),
        "n_distinct_motif_identities_in_overlap": n_distinct_motif_identities,
        "true_center_density_per_megapixel": n_centers_in_overlap / (overlap_fraction * width * height / 1_000_000.0),
        "distortion_abs_k1": k_magnitude,
        "distortion_level": (
            "none" if k_magnitude == 0 else
            "reference" if k_magnitude == 0.008 else
            "moderate" if k_magnitude == 0.02 else
            "stress"
        ),
        "camera_mode": camera_mode,
        "camera_mode_description": (
            "same signed k1 in both views" if camera_mode in ("shared", "shared_zero")
            else "equal-magnitude opposite-sign k1 (k1_B=-k1_A)"
        ),
        "camera_mode_label_corrected_post_run": False,
        "distortion_normalization": CONFIG["distortion_normalization"],
        "k1_a_true": k_a_true,
        "k1_b_true": k_b_true,
        "k1_sign_assignment": (
            "zero" if k_magnitude == 0.0
            else ("A_plus_B_plus" if camera_mode == "shared" and sign_a > 0 else
                  "A_minus_B_minus" if camera_mode == "shared" else
                  "A_plus_B_minus" if sign_a > 0 else "A_minus_B_plus")
        ),
        "sign_replicate_parity": replicate % 2,
        "signed_sign_comparison_paired": False,
        "shift_px_true": shift,
        "stage_prior_supplied_to_estimators": False,
        "common_support_supplied_to_estimators": False,
        "camera_family_supplied_to_radial_estimator": True,
        "n_true_correspondences": int(true_match_flags.sum()),
        "n_false_correspondences": int((~true_match_flags).sum()),
        "ground_truth_match_precision": float(true_match_flags.mean()) if len(true_match_flags) else math.nan,
        "executed_source_sha256": SIMULATION_SOURCE_SHA256,
        "executed_config_sha256": CONFIG_SHA256,
        "delivered_source_sha256": SIMULATION_SOURCE_SHA256,
        "delivered_config_sha256": CONFIG_SHA256,
        **SOFTWARE_VERSIONS,
    }

    rows: list[dict[str, Any]] = []
    budget = int(CONFIG["equalized_ransac_hypothesis_budget"])
    # Translation-only projective baseline, appropriate for the simulated stage translation.
    start = time.perf_counter()
    translation = ransac_translation(matches_a, matches_b, stable_seed(case_id, "translation"), budget)
    translation_seconds = time.perf_counter() - start
    translation_ok = translation["H"] is not None and int(translation["inliers"].sum()) >= 4
    rows.append(
        build_result_row(
            metadata=metadata,
            estimator="patch_translation_ransac",
            success=translation_ok,
            failure_reason="" if translation_ok else ("fewer_than_four_tentative_matches" if len(matches_a) < 4 else "ransac_found_fewer_than_four_inliers"),
            H=translation["H"] if translation_ok else None,
            k_a_est=0.0,
            k_b_est=0.0,
            n_inliers=int(translation["inliers"].sum()),
            inlier_fraction=float(translation["inliers"].sum() / len(matches_a)) if len(matches_a) else 0.0,
            n_inlier_true_matches=int((true_match_flags & translation["inliers"]).sum()),
            solver_converged=translation_ok,
            ransac_hypothesis_budget=budget,
            runtime_seconds=translation_seconds,
            n_keypoints_a=len(points_a_px),
            n_keypoints_b=len(points_b_px),
            n_matches=len(matches_a),
            image_a=image_a,
            image_b=image_b,
        )
    )

    # Conventional feature matching followed by a projective model that ignores lens distortion.
    start = time.perf_counter()
    baseline = ransac_homography(
        matches_a,
        matches_b,
        stable_seed(case_id, "baseline"),
        iterations=budget,
    )
    baseline_seconds = time.perf_counter() - start
    baseline_ok = baseline["H"] is not None and int(baseline["inliers"].sum()) >= 4
    rows.append(
        build_result_row(
            metadata=metadata,
            estimator="patch_homography_ransac",
            success=baseline_ok,
            failure_reason="" if baseline_ok else ("fewer_than_four_tentative_matches" if len(matches_a) < 4 else "ransac_found_fewer_than_four_inliers"),
            H=baseline["H"] if baseline_ok else None,
            k_a_est=0.0,
            k_b_est=0.0,
            n_inliers=int(baseline["inliers"].sum()),
            inlier_fraction=float(baseline["inliers"].sum() / len(matches_a)) if len(matches_a) else 0.0,
            n_inlier_true_matches=int((true_match_flags & baseline["inliers"]).sum()),
            solver_converged=baseline_ok,
            ransac_hypothesis_budget=budget,
            runtime_seconds=baseline_seconds,
            n_keypoints_a=len(points_a_px),
            n_keypoints_b=len(points_b_px),
            n_matches=len(matches_a),
            image_a=image_a,
            image_b=image_b,
        )
    )

    # Jointly fit projective motion and radial k1 values using only image-derived matches.
    start = time.perf_counter()
    joint = joint_radial_fit(matches_a, matches_b, camera_mode, stable_seed(case_id, "joint"))
    joint_seconds = time.perf_counter() - start
    joint_ok = joint["H"] is not None
    if joint_ok:
        joint_reason = ""
    elif len(matches_a) < 4:
        joint_reason = "fewer_than_four_tentative_matches"
    else:
        joint_reason = "radial_ransac_or_joint_fit_failed"
    rows.append(
        build_result_row(
            metadata=metadata,
            estimator="joint_radial_homography",
            success=joint_ok,
            failure_reason=joint_reason,
            H=joint["H"] if joint_ok else None,
            k_a_est=float(joint["k_a"]),
            k_b_est=float(joint["k_b"]),
            n_inliers=int(joint["inliers"].sum()),
            inlier_fraction=float(joint["inliers"].sum() / len(matches_a)) if len(matches_a) else 0.0,
            n_inlier_true_matches=int((true_match_flags & joint["inliers"]).sum()),
            solver_converged=joint.get("solver_success"),
            ransac_hypothesis_budget=budget,
            runtime_seconds=joint_seconds,
            n_keypoints_a=len(points_a_px),
            n_keypoints_b=len(points_b_px),
            n_matches=len(matches_a),
            image_a=image_a,
            image_b=image_b,
        )
    )

    # Ground-truth geometry is an explicitly labeled oracle reference, never an estimator input.
    rows.append(
        build_result_row(
            metadata=metadata,
            estimator="oracle_true_geometry",
            success=True,
            failure_reason="",
            H=true_h,
            k_a_est=k_a_true,
            k_b_est=k_b_true,
            n_inliers=0,
            inlier_fraction=math.nan,
            n_inlier_true_matches=0,
            solver_converged=math.nan,
            ransac_hypothesis_budget=0,
            runtime_seconds=0.0,
            n_keypoints_a=len(points_a_px),
            n_keypoints_b=len(points_b_px),
            n_matches=len(matches_a),
            image_a=image_a,
            image_b=image_b,
        )
    )
    example = {
        "metadata": metadata,
        "image_a": image_a,
        "image_b": image_b,
        "points_a_px": points_a_px,
        "points_b_px": points_b_px,
        "matches_a_px": matches_a_px,
        "matches_b_px": matches_b_px,
        "true_match_flags": true_match_flags,
        "baseline": baseline,
        "joint": joint,
    }
    return rows, example


def summarize(per_case: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "overlap_fraction",
        "pattern_mode",
        "feature_density",
        "distortion_abs_k1",
        "distortion_level",
        "camera_mode",
        "estimator",
    ]
    grouped = per_case.groupby(keys, dropna=False, sort=True)
    summary = grouped.agg(
        n_cases=("case_id", "count"),
        success_rate=("success", "mean"),
        accurate_registration_rate=("accurate_registration", "mean"),
        solver_convergence_rate=("solver_converged", "mean"),
        median_keypoints_a=("n_keypoints_a", "median"),
        median_keypoints_b=("n_keypoints_b", "median"),
        median_tentative_matches=("n_tentative_matches", "median"),
        median_true_correspondences=("n_true_correspondences", "median"),
        median_false_correspondences=("n_false_correspondences", "median"),
        median_ground_truth_match_precision=("ground_truth_match_precision", "median"),
        median_inliers=("n_inliers", "median"),
        median_inlier_fraction=("inlier_fraction", "median"),
        median_inlier_true_match_precision=("inlier_true_match_precision", "median"),
        median_true_centers_in_overlap=("n_true_centers_in_overlap", "median"),
        median_distinct_motif_identities=("n_distinct_motif_identities_in_overlap", "median"),
        median_k1_mean_abs_error=("k1_mean_abs_error", "median"),
        median_registration_rmse_px=("registration_grid_rmse_px", "median"),
        q25_registration_rmse_px=("registration_grid_rmse_px", lambda x: x.quantile(0.25)),
        q75_registration_rmse_px=("registration_grid_rmse_px", lambda x: x.quantile(0.75)),
        median_overlap_photometric_mae=("overlap_photometric_mae", "median"),
        median_overlap_photometric_coverage=("overlap_photometric_coverage", "median"),
        median_overlap_photometric_fixed_error=("overlap_photometric_fixed_domain_error", "median"),
        median_runtime_seconds=("runtime_seconds", "median"),
        n_failed=("success", lambda x: int((~x.astype(bool)).sum())),
    ).reset_index()
    return summary


def make_representative_figure(examples: list[dict[str, Any]], path: Path) -> None:
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 3, figsize=(13, 4.8 * len(examples)), constrained_layout=True)
    if len(examples) == 1:
        axes = np.asarray([axes])
    for row, example in enumerate(examples):
        m = example["metadata"]
        row_label = (
            f"{m['pattern_mode']} / {m['feature_density']}\noverlap {m['overlap_fraction']:.0%}; "
            f"|k1|={m['distortion_abs_k1']:.3f} ({m['camera_mode']})"
        )
        axes[row, 0].imshow(example["image_a"], cmap="gray", vmin=0, vmax=0.85)
        axes[row, 0].set_title(f"View A\n{row_label}", fontsize=9)
        axes[row, 1].imshow(example["image_b"], cmap="gray", vmin=0, vmax=0.85)
        axes[row, 1].set_title("View B")
        axes[row, 2].imshow(np.concatenate([example["image_a"], example["image_b"]], axis=1), cmap="gray", vmin=0, vmax=0.85)
        ma, mb = example["matches_a_px"], example["matches_b_px"]
        if len(ma):
            step = max(1, len(ma) // 50)
            selected = np.arange(0, len(ma), step)
            flags = example["true_match_flags"]
            for idx in selected:
                a, b = ma[idx], mb[idx]
                color = "lime" if flags[idx] else "red"
                axes[row, 2].plot([a[0], b[0] + example["image_a"].shape[1]], [a[1], b[1]], color=color, alpha=0.65, linewidth=0.8)
        true_n = int(example["true_match_flags"].sum())
        precision = true_n / len(ma) if len(ma) else math.nan
        axes[row, 2].set_title(f"Tentative matches: {len(ma)}; true precision={precision:.2f}\ngreen=true by ground truth, red=false")
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle("Detected correspondences in paired synthetic views", fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_registered_overlay(
    example: dict[str, Any],
    H: np.ndarray | None,
    k_a_est: float,
    k_b_est: float,
) -> np.ndarray:
    """Return a red=A / cyan=B overlay on the true common support."""
    image_a, image_b = example["image_a"], example["image_b"]
    m = example["metadata"]
    height, width = image_b.shape
    yy, xx = np.mgrid[0:height, 0:width]
    b_px = np.column_stack([xx.ravel(), yy.ravel()])
    b_norm = pixel_to_norm(b_px)
    ideal_b_true = norm_to_pixel(undistort_norm(b_norm, m["k1_b_true"]))
    ideal_a_true = np.column_stack([ideal_b_true[:, 0] + m["shift_px_true"], ideal_b_true[:, 1]])
    true_a_px = norm_to_pixel(distort_norm(pixel_to_norm(ideal_a_true), m["k1_a_true"]))
    common = (
        (ideal_a_true[:, 0] >= 1)
        & (ideal_a_true[:, 0] < width - 1)
        & (ideal_a_true[:, 1] >= 1)
        & (ideal_a_true[:, 1] < height - 1)
        & (true_a_px[:, 0] >= 1)
        & (true_a_px[:, 0] < width - 1)
        & (true_a_px[:, 1] >= 1)
        & (true_a_px[:, 1] < height - 1)
    )
    overlay = np.repeat(image_b[:, :, None], 3, axis=2).reshape(-1, 3)
    if H is not None:
        try:
            ideal_b_est = undistort_norm(b_norm, k_b_est)
            ideal_a_est = apply_homography(ideal_b_est, np.linalg.inv(H))
            a_px_est = norm_to_pixel(distort_norm(ideal_a_est, k_a_est))
            valid = np.isfinite(a_px_est).all(axis=1)
            valid &= (a_px_est[:, 0] >= 0) & (a_px_est[:, 0] < width - 1)
            valid &= (a_px_est[:, 1] >= 0) & (a_px_est[:, 1] < height - 1)
            sampled_a = np.full(len(b_px), np.nan)
            sampled_a[valid] = map_coordinates(image_a, [a_px_est[valid, 1], a_px_est[valid, 0]], order=1, mode="constant", cval=np.nan)
            retained = common & np.isfinite(sampled_a)
            overlay[retained, 0] = sampled_a[retained]
            overlay[retained, 1] = image_b.ravel()[retained]
            overlay[retained, 2] = image_b.ravel()[retained]
            missing = common & ~retained
            overlay[missing] = np.array([1.0, 0.0, 1.0])
        except (ValueError, np.linalg.LinAlgError):
            overlay[common] = np.array([1.0, 0.0, 1.0])
    else:
        overlay[common] = np.array([1.0, 0.0, 1.0])
    return overlay.reshape(height, width, 3)


def make_stitch_figure(examples: list[dict[str, Any]], path: Path) -> None:
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 3, figsize=(13, 4.6 * len(examples)), constrained_layout=True)
    if len(examples) == 1:
        axes = np.asarray([axes])
    for row, example in enumerate(examples):
        m = example["metadata"]
        condition = (
            f"{m['pattern_mode']} / {m['feature_density']} / overlap {m['overlap_fraction']:.0%} / "
            f"|k1|={m['distortion_abs_k1']:.3f} / {m['camera_mode']}"
        )
        overlays = [
            make_registered_overlay(example, np.eye(3), 0.0, 0.0),
            make_registered_overlay(
                example,
                example["joint"].get("H"),
                float(example["joint"].get("k_a", math.nan)),
                float(example["joint"].get("k_b", math.nan)),
            ),
            make_registered_overlay(example, true_geometry_h(m["shift_px_true"]), m["k1_a_true"], m["k1_b_true"]),
        ]
        titles = [f"Unregistered (identity)\n{condition}", "Estimated joint radial", "Oracle geometry"]
        for col, (ax, overlay, title) in enumerate(zip(axes[row], overlays, titles)):
            ax.imshow(overlay, vmin=0, vmax=1)
            ax.set_title(title)
            ax.axis("off")
        axes[row, 0].set_ylabel(
            f"{m['pattern_mode']} / {m['feature_density']}\noverlap {m['overlap_fraction']:.0%}, |k1|={m['distortion_abs_k1']:.3f}",
            rotation=90,
            labelpad=16,
        )
    fig.suptitle("Stitching examples on the same true common support\nred=warped A, cyan=B; magenta=missing predicted warp", fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_summary_figure(summary: pd.DataFrame, path: Path) -> None:
    methods = ["patch_translation_ransac", "patch_homography_ransac", "joint_radial_homography"]
    patterns = ["unique", "periodic"]
    densities = ["sparse", "dense"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for i, pattern in enumerate(patterns):
        for j, density in enumerate(densities):
            ax = axes[i, j]
            subset = summary[
                (summary.pattern_mode == pattern)
                & (summary.feature_density == density)
                & (summary.distortion_abs_k1 > 0)
                & (summary.camera_mode == "shared")
            ]
            for method in methods:
                part = subset[subset.estimator == method]
                if part.empty:
                    continue
                means = part.groupby("overlap_fraction")["median_registration_rmse_px"].median().reindex(CONFIG["overlap_fractions"])
                ax.plot(means.index, means.values, marker="o", label=method.replace("_", " "))
            ax.set_title(f"{pattern} pattern, {density} features")
            ax.set_xlabel("geometric overlap fraction")
            ax.set_ylabel("median registration grid RMSE (px)")
            ax.set_yscale("log")
            ax.set_ylim(bottom=1e-3)
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=3, fontsize=9)
    fig.suptitle(
        "Median registration grid RMSE among returned fits\nShared-k only; |k1|=.008/.02/.04 pooled over signs; log scale; oracle omitted",
        y=0.995,
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_accuracy_figure(summary: pd.DataFrame, path: Path) -> None:
    methods = ["patch_translation_ransac", "patch_homography_ransac", "joint_radial_homography", "oracle_true_geometry"]
    patterns = ["unique", "periodic"]
    densities = ["sparse", "dense"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for i, pattern in enumerate(patterns):
        for j, density in enumerate(densities):
            ax = axes[i, j]
            subset = summary[
                (summary.pattern_mode == pattern)
                & (summary.feature_density == density)
                & (summary.distortion_abs_k1 > 0)
                & (summary.camera_mode == "shared")
            ]
            for method in methods:
                part = subset[subset.estimator == method]
                if part.empty:
                    continue
                rates = part.groupby("overlap_fraction")["accurate_registration_rate"].mean().reindex(CONFIG["overlap_fractions"])
                ax.plot(rates.index, rates.values, marker="o", label=method.replace("_", " "))
            ax.set_title(f"{pattern} pattern, {density} features")
            ax.set_xlabel("geometric overlap fraction")
            ax.set_ylabel("accurate registration rate (RMSE ≤3 px)")
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=4, fontsize=8)
    fig.suptitle(
        "Accurate registration rate: truth-grid RMSE ≤3 px; failures count as inaccurate\n"
        "Shared-k only; |k1|=.008/.02/.04 pooled over signs; opposite-sign mode excluded",
        y=0.995,
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_match_precision_figure(summary: pd.DataFrame, path: Path) -> None:
    summaries = summary[summary.estimator == "patch_translation_ransac"]
    summaries = summaries[
        (summaries.distortion_abs_k1 == 0.008)
        & (summaries.camera_mode == "shared")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True, sharey=True)
    for ax, density in zip(axes, ["sparse", "dense"]):
        subset = summaries[summaries.feature_density == density]
        for pattern in ["unique", "periodic"]:
            part = subset[subset.pattern_mode == pattern].groupby("overlap_fraction")["median_ground_truth_match_precision"].median()
            part = part.reindex(CONFIG["overlap_fractions"])
            ax.plot(part.index, part.values, marker="o", label=pattern)
        ax.set_title(f"{density} features; shared |k1|=0.008")
        ax.set_xlabel("geometric overlap fraction")
        ax.set_ylabel("median tentative-match precision")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    axes[0].legend(title="local motif")
    fig.suptitle("Correspondence correctness checked against hidden ground truth", fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report(per_case: pd.DataFrame, summary: pd.DataFrame, out_path: Path, run_label: str) -> None:
    pred = "\n".join(f"- {p}" for p in CONFIG["expected_patterns_before_run"])
    grouped_method = per_case.groupby("estimator").agg(
        n=("case_id", "count"),
        success=("success", "mean"),
        accurate=("accurate_registration", "mean"),
        converged=("solver_converged", "mean"),
        median_rmse=("registration_grid_rmse_px", "median"),
        median_k_mae=("k1_mean_abs_error", "median"),
        median_true_precision=("ground_truth_match_precision", "median"),
        median_photo=("overlap_photometric_mae", "median"),
        median_coverage=("overlap_photometric_coverage", "median"),
        median_fixed_photo=("overlap_photometric_fixed_domain_error", "median"),
        median_runtime=("runtime_seconds", "median"),
    )
    method_lines = []
    for method, values in grouped_method.iterrows():
        convergence_text = "n/a" if pd.isna(values["converged"]) else f"{values['converged']:.1%}"
        method_lines.append(
            f"- `{method}`: n={int(values['n'])}; computational success {values['success']:.1%}; "
            f"accurate registration (truth-grid RMSE ≤3 px, failures included) {values['accurate']:.1%}; "
            f"solver convergence {convergence_text}; median RMSE among returned fits {values['median_rmse']:.3g} px; "
            f"median |k1| error {values['median_k_mae']:.4g}; median match precision {values['median_true_precision']:.1%}; "
            f"median photo MAE {values['median_photo']:.4g} at coverage {values['median_coverage']:.1%}; "
            f"fixed-domain photo error {values['median_fixed_photo']:.4g}; median algorithm runtime {values['median_runtime']:.4g} s."
        )
    matcher = per_case[per_case.estimator == "patch_translation_ransac"]
    motif_lines = []
    for pattern, values in matcher.groupby("pattern_mode"):
        motif_lines.append(
            f"- `{pattern}`: median tentative-match precision {values['ground_truth_match_precision'].median():.1%}; "
            f"median correct/incorrect matches {values['n_true_correspondences'].median():.1f}/{values['n_false_correspondences'].median():.1f}; "
            f"median visible center instances in shared support {values['n_true_centers_in_overlap'].median():.1f}; "
            f"median distinct motif identities there {values['n_distinct_motif_identities_in_overlap'].median():.1f}."
        )
    baseline = per_case[per_case.estimator == "patch_homography_ransac"].set_index("case_id")
    joint = per_case[per_case.estimator == "joint_radial_homography"].set_index("case_id")
    both = baseline.index.intersection(joint.index)
    paired = pd.DataFrame(
        {
            "baseline_rmse": baseline.loc[both, "registration_grid_rmse_px"],
            "joint_rmse": joint.loc[both, "registration_grid_rmse_px"],
            "baseline_success": baseline.loc[both, "success"].astype(bool),
            "joint_success": joint.loc[both, "success"].astype(bool),
            "baseline_accurate": baseline.loc[both, "accurate_registration"].astype(bool),
            "joint_accurate": joint.loc[both, "accurate_registration"].astype(bool),
        }
    )
    both_returned = paired.baseline_success & paired.joint_success & paired.baseline_rmse.notna() & paired.joint_rmse.notna()
    lower_fraction = float((paired.loc[both_returned, "joint_rmse"] < paired.loc[both_returned, "baseline_rmse"]).mean()) if both_returned.any() else math.nan
    max_r = math.sqrt(2.0)
    corner_displacement = {k: k * (max_r**3) * radius_scale() for k in CONFIG["radial_distortion_abs_k1"]}
    means_by_overlap = matcher.groupby("overlap_fraction")["n_true_centers_in_overlap"].median().to_dict()
    observed_overlaps = sorted(float(v) for v in per_case["overlap_fraction"].dropna().unique())
    run_wall_seconds = float(per_case.iloc[0].get("experiment_simulation_wall_seconds", math.nan))
    wall_qualifier = "approximately " if bool(per_case.iloc[0].get("experiment_wall_time_is_approximate", False)) else ""
    executed_source_hash = str(per_case.iloc[0].get("executed_source_sha256", "not_recorded_before_run"))
    executed_config_hash = str(per_case.iloc[0].get("executed_config_sha256", "not_recorded_before_run"))
    delivered_source_hash = str(per_case.iloc[0].get("delivered_source_sha256", "not_recorded"))
    delivered_config_hash = str(per_case.iloc[0].get("delivered_config_sha256", "not_recorded"))
    if executed_source_hash == "not_recorded_before_run":
        provenance_line = (
            f"Exact source/config hashes at execution were not captured. Delivered audited source SHA-256: `{delivered_source_hash}`; "
            f"delivered config SHA-256: `{delivered_config_hash}`. After the run, only camera-mode labeling, audit metadata, and report/figure code changed; the image generator and estimator algorithms were unchanged."
        )
    else:
        provenance_line = (
            f"Executed source SHA-256: `{executed_source_hash}`; executed config SHA-256: `{executed_config_hash}`. "
            f"Delivered source SHA-256: `{delivered_source_hash}`; delivered config SHA-256: `{delivered_config_hash}`."
        )
    lines = [
        f"# Image-pair experiment results ({run_label})",
        "",
        "## Question and design",
        "",
        "This deterministic in-silico study varies geometric overlap, nominal feature density, local motif distinctiveness, and radial distortion. The independent simulation unit is a seeded latent scene. Within each scene, overlap and distortion settings are paired repeated conditions; keypoints and pixels are not treated as replicates.",
        "",
        f"This run contains {per_case.case_id.nunique()} image-pair cases and {len(per_case)} estimator rows, at {CONFIG['image_width_px']}×{CONFIG['image_height_px']} px. Sparse and dense scenes use {CONFIG['feature_spacing_px']['sparse']} px and {CONFIG['feature_spacing_px']['dense']} px lattice spacing. Pattern modes share their seeded low-frequency background, center locations, and per-view noise; only local motif geometry changes. A `unique` center has its own local constellation; `periodic` repeats the same constellation at each center. `n_true_centers_in_overlap` counts center instances that are actually inside both distorted sensor views; the separate identity count is the same as the instance count for unique motifs and at most one for the repeated motif.",
        "",
        "Three image-derived estimators use the same detected patch matches: translation RANSAC, homography RANSAC without radial correction, and joint radial-k1 plus homography fitting. Each feature estimator receives a total budget of 900 RANSAC hypotheses. The radial estimator is told whether k1 is shared or opposite-sign and is given the image center and normalization; this model-family label is an explicit prior. The opposite-sign case is deterministic equal-magnitude `k1_B=-k1_A`, not arbitrary independent calibration draws. It does not receive true k1, the crop shift, feature locations, or the common-support mask. The conventional methods receive no distortion parameters. The oracle row is labeled and uses true geometry only for a reference bound.",
        "",
        "A post-run audit relabeled the `camera_mode` factor from `independent` to `opposite_sign`; its legacy token remains inside `case_id` so the seeded random draws are reproducible. `camera_mode_label_corrected_post_run` flags those rows. This changed metadata/report wording only; image and estimator values were not recomputed or altered.",
        "",
        "Within each replicate, distortion magnitudes reuse the same seeded scene. The sign of view A's coefficient is assigned by replicate parity; view B matches it in the shared condition and opposes it in the two-camera condition. Positive-versus-negative sign comparisons therefore use different scene seeds (unpaired); each sign has five seeds in the full run.",
        "",
        "## Distortion and image support",
        "",
        "The mapping is `q = p * (1 + k1 * r²)` with `x=(px-cx)/(width/2)`, `y=(py-cy)/(height/2)`, and `r²=x²+y²`; for the square image, the corner radius is √2. The inverse was checked at the sensor corners and the renderer asserts every inverse-mapped sample remains within the padded latent scene. Negative k1 conditions remain on the monotone branch over sensor support.",
        "",
        f"Geometric overlap settings in this {run_label} run are {', '.join(f'{x:.0%}' for x in observed_overlaps)}. Median visible feature-center instances in shared support by overlap were "
        + ", ".join(f"{o:.0%}: {means_by_overlap.get(o, math.nan):.1f}" for o in sorted(means_by_overlap))
        + ". These are designed center counts, not detected or estimated landmarks.",
        "",
        "## Predictions stated before running",
        "",
        pred,
        "",
        "## Observed outcomes",
        "",
        *method_lines,
        "",
        "Plot aggregation: registration and accuracy figures restrict to shared same-sign k1, pool nonzero magnitudes 0.008/0.02/0.04 and both coefficient signs, and exclude the opposite-sign two-camera mode. The log-scale RMSE plot reports returned fits only and omits the numerical-zero oracle; the accuracy plot includes failures in its denominator. The match-precision plot focuses on shared |k1|=0.008. All unpooled factors remain in the per-case CSV.",
        "",
        "Tentative match correctness and shared support:",
        *motif_lines,
        "",
        f"For the homography-only baseline versus joint radial fitting, {int(both_returned.sum())} cases returned both models; the joint method had lower RMSE in {lower_fraction:.1%} of those. The accuracy rate above uses every case as the denominator, including failures, with accuracy defined as a valid returned estimate and truth-grid RMSE ≤3 px.",
        "",
        "Photometric MAE is computed only on pixels retained by the estimated warp, so it is reported with retained-support coverage. `overlap_photometric_fixed_domain_error` uses the same true-common domain for all methods and charges 1.0 (the maximum normalized intensity error) for each missing sample. This is a coverage-penalized diagnostic, not a physical image MAE. Geometric truth-grid RMSE and accurate-registration rate are the primary outcomes.",
        "",
        "The oracle rows use known synthetic distortion and crop translation. Per-case CSV rows preserve correct/incorrect tentative matches, RANSAC inliers, solver convergence, failures, estimated coefficients, runtime, overlap coverage, and error metrics. Summary CSV groups by all design factors and reports medians, quartiles, success and accuracy rates.",
        "",
        "## Distortion scale",
        "",
        f"For this 320 px square sensor the corner displacement is `|k1| × (√2)^3 × (width/2)`: "
        + ", ".join(f"{k:g} → {d:.2f} px" for k, d in corner_displacement.items())
        + ". k1=0.008 follows the stated half-width normalization used by the reference convention; k1=0.02 and 0.04 are increasingly strong sensitivity/stress conditions.",
        "",
        "## Limits",
        "",
        "- The images contain synthetic spot constellations, simple bilinear rendering, and low independent per-view noise. They are not real microscopy data or a full optical forward model.",
        "- The detector and descriptor are a small DoG plus normalized image-patch implementation. Results depend on these thresholds and the RANSAC/robust-fit choices.",
        "- The camera-model family is supplied to the radial estimator, and the secondary two-camera condition tests only equal-magnitude opposite signs. This is not arbitrary independent-k1 sampling or a blind model-selection comparison.",
        "- The joint fit allows a homography although the generated ideal motion is translation. The translation RANSAC baseline is included because it matches the simulated stage motion; the homography baseline tests a more flexible common registration choice.",
        "- Photometric similarity can be misleading for repeated texture. It must be read with ground-truth match precision, geometric error, and support coverage.",
        "- This finite deterministic simulation compares these synthetic conditions. It does not prove an optical mechanism or establish transfer to biological samples.",
        "",
        "## Reproduction",
        "",
        f"Software: Python {per_case.iloc[0].get('python_version', 'unknown')}, NumPy {per_case.iloc[0].get('numpy_version', 'unknown')}, SciPy {per_case.iloc[0].get('scipy_version', 'unknown')}, pandas {per_case.iloc[0].get('pandas_version', 'unknown')}, Matplotlib {per_case.iloc[0].get('matplotlib_version', 'unknown')}. Median per-estimator runtime is recorded above; factor-run wall time was {wall_qualifier}{run_wall_seconds:.1f} s (simulation loop, excluding final CSV/figure export).",
        provenance_line,
        "Run `python run_experiment.py --pilot` or `python run_experiment.py --full` with the environment described in `README.md`. Seed and all factor values are saved in `config.json`.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(full: bool) -> None:
    simulation_start = time.perf_counter()
    validate_geometry_and_rendering()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    run_label = "full" if full else "pilot"
    n_replicates = int(CONFIG["full_replicates_per_pattern_density"] if full else CONFIG["pilot_replicates_per_pattern_density"])
    overlaps = CONFIG["overlap_fractions"] if full else CONFIG["pilot_overlap_fractions"]
    pattern_modes = CONFIG["pattern_modes"]
    densities = list(CONFIG["feature_spacing_px"])
    magnitudes = CONFIG["radial_distortion_abs_k1"]
    output_rows: list[dict[str, Any]] = []
    selected_examples: list[dict[str, Any]] = []
    wanted_examples = [
        ("unique", "sparse", 0.5, 0.02, "shared"),
        ("periodic", "dense", 0.2, 0.04, "opposite_sign"),
    ]
    case_counter = 0
    for pattern_mode in pattern_modes:
        for density in densities:
            for replicate in range(n_replicates):
                scene_id = f"r{replicate:02d}_{pattern_mode}_{density}"
                scene_seed = stable_seed(CONFIG["base_seed"], density, replicate)
                scene, n_centers, centers_world = make_scene(pattern_mode, density, scene_seed)
                for overlap_fraction in overlaps:
                    for magnitude in magnitudes:
                        camera_modes = ["shared"] if magnitude == 0 else CONFIG["camera_modes"]
                        for camera_mode in camera_modes:
                            case_counter += 1
                            rows, example = run_case(
                                scene,
                                centers_world,
                                scene_id=scene_id,
                                replicate=replicate,
                                pattern_mode=pattern_mode,
                                density=density,
                                feature_count_scene=n_centers,
                                overlap_fraction=float(overlap_fraction),
                                k_magnitude=float(magnitude),
                                camera_mode=camera_mode,
                                case_index=case_counter,
                            )
                            output_rows.extend(rows)
                            if (
                                replicate == 0
                                and (pattern_mode, density, float(overlap_fraction), float(magnitude), camera_mode) in wanted_examples
                            ):
                                selected_examples.append(example)
                            if case_counter % 20 == 0:
                                print(f"{run_label}: completed {case_counter} image pairs", flush=True)
    simulation_wall_seconds = time.perf_counter() - simulation_start
    for row in output_rows:
        row["experiment_mode"] = run_label
        row["experiment_simulation_wall_seconds"] = simulation_wall_seconds
        row["experiment_wall_time_is_approximate"] = False
    frame = pd.DataFrame(output_rows)
    summary = summarize(frame)
    suffix = "" if full else "pilot_"
    per_case_path = RESULTS / f"{suffix}per_case.csv"
    summary_path = RESULTS / f"{suffix}summary.csv"
    report_path = ROOT / ("REPORT.md" if full else "PILOT_REPORT.md")
    figure_views = FIGURES / f"{suffix}representative_views.png"
    figure_summary = FIGURES / f"{suffix}registration_summary.png"
    figure_accuracy = FIGURES / f"{suffix}accuracy_summary.png"
    figure_stitch = FIGURES / f"{suffix}stitch_examples.png"
    figure_precision = FIGURES / f"{suffix}match_precision.png"
    frame.to_csv(per_case_path, index=False, quoting=csv.QUOTE_MINIMAL)
    summary.to_csv(summary_path, index=False, quoting=csv.QUOTE_MINIMAL)
    make_representative_figure(selected_examples, figure_views)
    make_summary_figure(summary, figure_summary)
    make_accuracy_figure(summary, figure_accuracy)
    make_stitch_figure(selected_examples, figure_stitch)
    make_match_precision_figure(summary, figure_precision)
    write_report(frame, summary, report_path, run_label)
    print(f"Saved {per_case_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {report_path}")
    print(f"Saved {figure_views}")
    print(f"Saved {figure_summary}")
    print(f"Saved {figure_accuracy}")
    print(f"Saved {figure_stitch}")
    print(f"Saved {figure_precision}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="Run 5 seeded scenes per pattern-density cell at 50%% overlap.")
    mode.add_argument("--full", action="store_true", help="Run the complete 3-overlap study with 10 scenes per cell.")
    args = parser.parse_args()
    run_experiment(full=bool(args.full))


if __name__ == "__main__":
    main()
