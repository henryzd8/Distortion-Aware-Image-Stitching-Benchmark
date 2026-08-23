

import json
from pathlib import Path

import numpy as np

from analysis.analyze_results import (
    check_complete,
    check_results,
    load_all,
    paired_deltas,
    position_reference_rows,
)
from distortcorrect_stitcher_gpu import (
    DistortCorrectStitcher,
    DistortCorrectStitcherGPU,
)
from scripts.run_experiments import check_manifest
from sequential_stitcher_gpu import SequentialStitcher, SequentialStitcherGPU


ROOT = Path(__file__).resolve().parent


def test_cpu_and_cuda_classes_are_distinct():
    assert DistortCorrectStitcher is not DistortCorrectStitcherGPU
    assert SequentialStitcher is not SequentialStitcherGPU


def test_cpu_sequential_pipeline_runs():
    rng = np.random.default_rng(7)
    source = rng.random((64, 96), dtype=np.float32)
    tiles = np.stack((source[:, :64], source[:, 32:96]))
    positions = np.array([[0, 0], [0, 32]])
    result = SequentialStitcher(
        interpolation_order=1,
        gamma_schedule=[1.0],
        boundary_frac=0.35,
        local_search=0,
        border=4,
    ).run(tiles, positions, do_sharpen=False)
    assert result.positions.shape == positions.shape
    assert result.tiles.shape == tiles.shape
    assert result.mosaic.ndim == 2


def _manifest_for(manifest, cases):
    manifest = dict(manifest)
    manifest["cases"] = [c for c in manifest["cases"] if c["case"] in cases]
    manifest["case_count"] = len(manifest["cases"])
    return manifest


def _check_dir(
    manifest,
    rel_dir,
    methods,
    case_filter = None,
):
    cases = [c for c in manifest["cases"]]
    if case_filter is not None:
        cases = [c for c in cases if case_filter(c)]
    names = {c["case"] for c in cases}
    sub_manifest = _manifest_for(manifest, names)
    rows = load_all(ROOT / rel_dir, sub_manifest)
    check_complete(rows, sub_manifest, methods)
    check_results(rows)
    return rows


def test_primary_results_are_complete_and_paired():
    manifest = json.loads((ROOT / "benchmark" / "manifest.json").read_text())
    check_manifest(ROOT / "benchmark", manifest)
    methods = ("dcs_paper_style", "sequential_paper_matched")
    rows = load_all(ROOT / "results" / "distortcorrect", manifest)
    rows.extend(load_all(ROOT / "results" / "sequential", manifest))
    check_complete(rows, manifest, methods)
    check_results(rows)
    deltas = paired_deltas(rows, *methods)
    assert len(deltas) == manifest["case_count"]


def test_primary_result_filenames_match_batch_runner():
    manifest = json.loads((ROOT / "benchmark" / "manifest.json").read_text())
    expected = {case["case"] for case in manifest["cases"]}
    for directory, method in (
        ("distortcorrect", "dcs_paper_style"),
        ("sequential", "sequential_paper_matched"),
    ):
        actual = {
            path.name
            for path in (ROOT / "results" / directory).glob("*.json")
        }
        assert actual == {
            f"{case}__{method}.json" for case in expected
        }


def test_result_filenames_match_record_identity():
    directories = (
        "results/distortcorrect", "results/sequential",
        "results/ablation_feedback", "results/ablation_prestitch",
        "results/ablation_search", "results/ablation_known_k1",
        "results/ablation_joint_known_k1", "results/ablation_k1_magnitude",
    )
    for directory in directories:
        for path in (ROOT / directory).glob("*.json"):
            record = json.loads(path.read_text())
            assert path.name == (
                f"{record['case']}__{record['method']}.json"
            )


def test_feedback_ablation_is_complete():
    manifest = json.loads((ROOT / "benchmark" / "manifest.json").read_text())
    methods = ("dcs_paper_iter_1", "dcs_paper_iter_2",
               "dcs_paper_iter_5", "dcs_paper_iter_10")
    rows = _check_dir(manifest, "results/ablation_feedback", methods)
    assert len(rows) == manifest["case_count"] * len(methods)


def test_prestitch_ablation_is_complete():
    manifest = json.loads((ROOT / "benchmark" / "manifest.json").read_text())
    methods = ("dcs_paper_no_prestitch", "sequential_paper_no_prestitch")
    rows = _check_dir(manifest, "results/ablation_prestitch", methods)
    assert len(rows) == manifest["case_count"] * len(methods)


def test_search_ablation_is_complete_on_distorted_cases():
    manifest = json.loads((ROOT / "benchmark" / "manifest.json").read_text())
    methods = ("sequential_paper_bound_010", "sequential_paper_bound_020")
    rows = _check_dir(manifest, "results/ablation_search", methods,
                      case_filter=lambda c: abs(c["k1_true"]) > 1e-12)
    assert len(rows) == 24 * len(methods)


def test_known_k1_control_is_complete_on_distorted_cases():
    manifest = json.loads((ROOT / "benchmark" / "manifest.json").read_text())
    methods = ("known_k1_sequential",)
    rows = _check_dir(manifest, "results/ablation_known_k1", methods,
                      case_filter=lambda c: abs(c["k1_true"]) > 1e-12)
    assert len(rows) == 24


def test_joint_known_k1_injects_the_true_k1():
    # The known-coefficient control must drive the cumulative correction to the injected
    # coefficient regardless of the search, without changing the loop shape.
    rng = np.random.default_rng(7)
    source = rng.random((64, 96), dtype=np.float32)
    tiles = np.stack((source[:, :64], source[:, 32:96]))
    positions = np.array([[0, 0], [0, 32]])
    st = DistortCorrectStitcher(
        interpolation_order=1,
        n_iterations=3,
        boundary_frac=0.35,
        local_search=0,
        border=4,
        pre_stitch_gamma_schedule=[],
        known_k1=0.004,
    )
    result = st.run(tiles, positions, do_sharpen=False)
    k1_total = float(np.sum(np.asarray(result.k1_history)[:, 0]))
    assert abs(k1_total - 0.004) < 1e-12
    assert result.k1_history[0][0] == 0.004  # full residual on the first step


def test_joint_known_k1_results_are_complete_on_distorted_cases():
    manifest = json.loads((ROOT / "benchmark" / "manifest.json").read_text())
    methods = ("joint_known_k1",)
    rows = _check_dir(
        manifest,
        "results/ablation_joint_known_k1",
        methods,
        case_filter=lambda c: abs(c["k1_true"]) > 1e-12,
    )
    assert len(rows) == 24


def test_k1_magnitude_results_are_complete():
    bench = ROOT / "benchmark_k1_magnitude"
    manifest = json.loads((bench / "manifest.json").read_text())
    check_manifest(bench, manifest)
    methods = (
        "dcs_paper_style",
        "sequential_paper_matched",
        "sequential_paper_no_prestitch",
    )
    rows = load_all(ROOT / "results/ablation_k1_magnitude", manifest)
    check_complete(rows, manifest, methods)
    check_results(rows)
    assert len(rows) == manifest["case_count"] * len(methods)


def test_position_reference_sensitivity_matches_paper():
    manifest = json.loads((ROOT / "benchmark" / "manifest.json").read_text())
    methods = ("dcs_paper_style", "sequential_paper_matched")
    rows = load_all(ROOT / "results/distortcorrect", manifest)
    rows += load_all(ROOT / "results/sequential", manifest)
    values = position_reference_rows(rows, manifest, methods)
    by_method = {
        method: {row[1]: row[3] for row in values if row[0] == method}
        for method in methods
    }
    joint_refs = [v for k, v in by_method[methods[0]].items()
                  if k.startswith("tile_")]
    seq_refs = [v for k, v in by_method[methods[1]].items()
                if k.startswith("tile_")]
    assert np.allclose([min(joint_refs), max(joint_refs)], [3.51, 5.57],
                       atol=0.01)
    assert np.allclose([min(seq_refs), max(seq_refs)], [5.75, 9.20],
                       atol=0.01)
    assert np.isclose(by_method[methods[0]]["optimal_translation"], 3.50,
                      atol=0.01)
    assert np.isclose(by_method[methods[1]]["optimal_translation"], 5.74,
                      atol=0.01)


def main():
    test_cpu_and_cuda_classes_are_distinct()
    test_cpu_sequential_pipeline_runs()
    test_primary_results_are_complete_and_paired()
    test_primary_result_filenames_match_batch_runner()
    test_result_filenames_match_record_identity()
    test_feedback_ablation_is_complete()
    test_prestitch_ablation_is_complete()
    test_search_ablation_is_complete_on_distorted_cases()
    test_known_k1_control_is_complete_on_distorted_cases()
    test_joint_known_k1_injects_the_true_k1()
    test_joint_known_k1_results_are_complete_on_distorted_cases()
    test_k1_magnitude_results_are_complete()
    test_position_reference_sensitivity_matches_paper()
    print("benchmark checks passed")


if __name__ == "__main__":
    main()
