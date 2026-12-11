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
from pathlib import Path

from train_student import train_and_export

ROOT = Path(__file__).resolve().parent.parent
STUDENT_TOOL = ROOT / "build-release/engine/student_tool"


def run_cpp(*args: object) -> None:
    cmd = [str(STUDENT_TOOL), *map(str, args)]
    print(f"  $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def once(marker: Path, step) -> None:
    if marker.exists():
        print(f"  (done: {marker.name})", flush=True)
        return
    step()
    marker.touch()


def run_seed(
    seed: int, root: Path, pseudo: int | None, config: Path | None, range_robustness: bool
) -> None:
    seed_dir = root / ((f"p{pseudo}_" if pseudo else "") + f"seed_{seed}")
    common = ["--seed", seed] + (["--pseudo-split", pseudo] if pseudo else [])
    common += ["--config", config] if config else []
    print(f"\n=== seed {seed}{f' pseudo {pseudo}' if pseudo else ''} -> {seed_dir}", flush=True)

    for half in (0, 1):
        half_dir = seed_dir / f"half{half}"
        half_dir.mkdir(parents=True, exist_ok=True)
        once(half_dir / "export.done",
             lambda: run_cpp("export", "--split", f"half{half}", *common, "--out-dir", half_dir))
        once(half_dir / "labels.done",
             lambda: run_cpp("score-presets", "--split", f"half{half}", *common, "--out-dir", half_dir))

    models = {}
    for half in (0, 1):
        models[half] = seed_dir / f"model_half{half}.bin"
        once(models[half].with_suffix(".done"),
             lambda: train_and_export(seed_dir / f"half{half}", models[half], seed=seed + half))
    for train_half, test_half in ((0, 1), (1, 0)):
        once(seed_dir / f"eval_{train_half}on{test_half}.done",
             lambda: run_cpp("eval", "--split", f"half{test_half}", *common,
                             "--model", models[train_half],
                             "--teacher-dir", seed_dir / f"half{test_half}",
                             "--csv", root / "results.csv"))
    full_extra = ["--range-robustness"] if range_robustness else []
    once(seed_dir / "eval_full.done",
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
    args = parser.parse_args()
    STUDENT_TOOL = args.tool.resolve()

    config = args.config.resolve() if args.config else None
    for seed in [int(value) for value in args.seeds.split(",")]:
        run_seed(seed, args.root.resolve(), args.pseudo_split, config, args.range_robustness)


if __name__ == "__main__":
    main()
