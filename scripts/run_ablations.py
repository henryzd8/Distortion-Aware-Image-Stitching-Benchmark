

import argparse
import json
import subprocess
import sys
from pathlib import Path

FEEDBACK_METHODS = [
    "dcs_paper_iter_1", "dcs_paper_iter_2",
    "dcs_paper_iter_5", "dcs_paper_iter_10",
]
PRESTITCH_METHODS = [
    "dcs_paper_no_prestitch", "sequential_paper_no_prestitch",
]
SEARCH_METHODS = [
    "sequential_paper_bound_010", "sequential_paper_bound_020",
]
KNOWN_K1_METHODS = ["known_k1_sequential"]
JOINT_KNOWN_K1_METHODS = ["joint_known_k1"]


def distorted_cases(manifest):
    return ",".join(
        c["case"] for c in manifest["cases"]
        if abs(c["k1_true"]) > 1e-12
    )


def all_cases(manifest):
    return ",".join(c["case"] for c in manifest["cases"])


def run(
    python,
    bench,
    out,
    methods,
    cases,
    device,
    dry_run,
):
    cmd = [python, "-B", "-m", "scripts.run_experiments", "--bench", str(bench),
           "--out", str(out), "--methods", ",".join(methods),
           "--cases", cases, "--device", device, "--workers", "1"]
    if dry_run:
        cmd.append("--dry-run")
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=Path, default=Path("benchmark"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--out-root", type=Path, default=Path("results"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = json.loads((args.bench / "manifest.json").read_text("utf-8"))
    all_c = all_cases(manifest)
    dist_c = distorted_cases(manifest)

    run(args.python, args.bench, args.out_root / "ablation_feedback",
        FEEDBACK_METHODS, all_c, args.device, args.dry_run)
    run(args.python, args.bench, args.out_root / "ablation_prestitch",
        PRESTITCH_METHODS, all_c, args.device, args.dry_run)
    run(args.python, args.bench, args.out_root / "ablation_search",
        SEARCH_METHODS, dist_c, args.device, args.dry_run)
    run(args.python, args.bench, args.out_root / "ablation_known_k1",
        KNOWN_K1_METHODS, dist_c, args.device, args.dry_run)
    run(args.python, args.bench, args.out_root / "ablation_joint_known_k1",
        JOINT_KNOWN_K1_METHODS, dist_c, args.device, args.dry_run)
    print("all ablations complete", flush=True)


if __name__ == "__main__":
    main()
