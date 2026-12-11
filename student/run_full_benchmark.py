"""Student benchmark (per-half and out-of-fold full-D).

Per seed the database is halved. For each half the teacher is exported, Stage 2 labels are fitted
and a model is trained. Evaluation runs both:
- per-half (`eval`, -> results.csv): each model applied to the other half against that half's teacher
- full-D (`eval-full`, -> results_full.csv): half0 simplified with model_half1 and half1 with
  model_half0, merged and scored on full D with the exact same workloads, floors, and total budget
  as all full-D baselines and the teacher.

Finished steps are skipped by marker files, so use a fresh --root after any code change. Develop
on a pseudo split (--pseudo-split, the real query pool is never read), then run the fresh seeds
once.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from train_student import train_and_export

ROOT = Path(__file__).resolve().parent.parent
STUDENT_TOOL = ROOT / "build-release/engine/student_tool"


def run_cpp(*args: object) -> None:
    cmd = [str(STUDENT_TOOL), *map(str, args)]
    print(f"  $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def record_timing(timings_csv: Path, seed: int, step: str, seconds: float) -> None:
    timings_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not timings_csv.exists()
    with timings_csv.open("a") as f:
        if write_header:
            f.write("seed,step,seconds\n")
        f.write(f"{seed},{step},{seconds:.3f}\n")


def once(marker: Path, timings_csv: Path, seed: int, step_name: str, step) -> None:
    if marker.exists():
        print(f"  (done: {marker.name})", flush=True)
        return
    t0 = time.perf_counter()
    step()
    record_timing(timings_csv, seed, step_name, time.perf_counter() - t0)
    marker.touch()


def run_seed(
    seed: int,
    root: Path,
    pseudo: int | None,
    config: Path | None,
    range_robustness: bool,
    export_dir: Path | None,
) -> None:
    tag = (f"p{pseudo}_" if pseudo else "") + f"seed_{seed}"
    seed_dir = root / tag
    timings_csv = root / "timings.csv"
    common = ["--seed", seed] + (["--pseudo-split", pseudo] if pseudo else [])
    common += ["--config", config] if config else []
    export_extra = ["--export-dir", export_dir / tag] if export_dir else []
    print(f"\n=== seed {seed}{f' pseudo {pseudo}' if pseudo else ''} -> {seed_dir}", flush=True)

    for half in (0, 1):
        half_dir = seed_dir / f"half{half}"
        half_dir.mkdir(parents=True, exist_ok=True)
        once(half_dir / "export.done", timings_csv, seed, f"export_half{half}",
             lambda: run_cpp("export", "--split", f"half{half}", *common, "--out-dir", half_dir,
                             *export_extra))
        once(half_dir / "labels.done", timings_csv, seed, f"score_presets_half{half}",
             lambda: run_cpp("score-presets", "--split", f"half{half}", *common, "--out-dir", half_dir))

    models = {}
    for half in (0, 1):
        models[half] = seed_dir / f"model_half{half}.bin"
        marker = models[half].with_suffix(".done")
        if marker.exists():
            print(f"  (done: {marker.name})", flush=True)
        else:
            timings: dict[str, float] = {}
            train_and_export(seed_dir / f"half{half}", models[half], seed=seed + half,
                             timings_out=timings)
            record_timing(timings_csv, seed, f"train_half{half}_stage1", timings["stage1_s"])
            record_timing(timings_csv, seed, f"train_half{half}_stage2", timings["stage2_s"])
            record_timing(timings_csv, seed, f"train_half{half}_total", timings["total_s"])
            marker.touch()
    for train_half, test_half in ((0, 1), (1, 0)):
        once(seed_dir / f"eval_{train_half}on{test_half}.done", timings_csv, seed,
             f"eval_{train_half}on{test_half}",
             lambda: run_cpp("eval", "--split", f"half{test_half}", *common,
                             "--model", models[train_half],
                             "--teacher-dir", seed_dir / f"half{test_half}",
                             "--csv", root / "results.csv",
                             *export_extra))
    full_extra = (["--range-robustness"] if range_robustness else []) + export_extra
    once(seed_dir / "eval_full.done", timings_csv, seed, "eval_full",
         lambda: run_cpp("eval-full", *common,
                         "--model-half0", models[0],
                         "--model-half1", models[1],
                         "--csv", root / "results_full.csv",
                         *full_extra))


def main() -> None:
    global STUDENT_TOOL
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="7,99,123,2024,777")
    parser.add_argument("--pseudo-split", type=int, default=None)
    parser.add_argument("--config", type=Path, default=None, help="default: engine/configs/geolife.json")
    parser.add_argument("--tool", type=Path, default=STUDENT_TOOL, help="a pinned copy allows rebuilding meanwhile")
    parser.add_argument("--range-robustness", action="store_true",
                        help="also run seg1k/pt500/pt2k/gauss1k range robustness on eval-full")
    parser.add_argument("--export-dir", type=Path, default=None,
                        help="export frontend Parquet traces/workloads/results per seed")
    args = parser.parse_args()
    STUDENT_TOOL = args.tool.resolve()

    config = args.config.resolve() if args.config else None
    export_dir = args.export_dir.resolve() if args.export_dir else None
    for seed in [int(value) for value in args.seeds.split(",")]:
        run_seed(seed, args.root.resolve(), args.pseudo_split, config, args.range_robustness,
                 export_dir)


if __name__ == "__main__":
    main()
