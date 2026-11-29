"""Same-size student benchmark.

Per seed the database is halved. For each half the teacher is exported, Stage 2 labels are fitted
and a model is trained; each model is then evaluated on the other half as a database of its own,
against the teacher run on that half. The CSV's split column names the half evaluated on.

Finished steps are skipped by marker files, so use a fresh --root after any code change.
Select tau on a pseudo split (--pseudo-split, the real query pool is never read), then run the
fresh seeds once with that tau.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from train_student import train_and_export

ROOT = Path(__file__).resolve().parent.parent
STUDENT_TOOL = ROOT / "build-release/engine/student_tool"


def run_cpp(*args: str) -> None:
    cmd = [str(STUDENT_TOOL), *map(str, args)]
    print(f"  $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def once(marker: Path, step) -> None:
    if marker.exists():
        print(f"  (done: {marker.name})", flush=True)
        return
    step()
    marker.touch()


def run_seed(seed: int, root: Path, taus: list[float], pseudo: int | None, config: Path | None) -> None:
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
             lambda: run_cpp("fit-simplex", "--split", f"half{half}", *common, "--out-dir", half_dir))

    for tau in taus:
        models = {}
        for half in (0, 1):
            models[half] = seed_dir / f"model_half{half}_tau{tau:g}.bin"
            once(models[half].with_suffix(".done"),
                 lambda: train_and_export(seed_dir / f"half{half}", models[half], tau, seed=seed + half))
        csv_path = root / f"results_tau{tau:g}.csv"
        for train_half, test_half in ((0, 1), (1, 0)):
            once(seed_dir / f"eval_{train_half}on{test_half}_tau{tau:g}.done",
                 lambda: run_cpp("eval", "--split", f"half{test_half}", *common,
                                 "--model", models[train_half],
                                 "--teacher-dir", seed_dir / f"half{test_half}",
                                 "--csv", csv_path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="7,99,123,2024,777")
    parser.add_argument("--taus", type=str, required=True)
    parser.add_argument("--pseudo-split", type=int, default=None)
    parser.add_argument("--config", type=Path, default=None, help="default: engine/configs/geolife.json")
    args = parser.parse_args()

    taus = [float(value) for value in args.taus.split(",")]
    config = args.config.resolve() if args.config else None
    for seed in [int(value) for value in args.seeds.split(",")]:
        run_seed(seed, args.root.resolve(), taus, args.pseudo_split, config)


if __name__ == "__main__":
    main()
