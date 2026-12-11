#!/usr/bin/env python3
"""
Student trainer. Reads a `student_tool export` + `score-presets` directory and writes one binary
model for the C++ side.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model_file import save_model
from stage1 import EPOCHS as STAGE1_EPOCHS
from stage1 import train_stage1
from stage2 import EPOCHS as STAGE2_EPOCHS
from stage2 import train_stage2


def load_export(export_dir: Path):
    meta = json.loads((export_dir / "meta.json").read_text())
    num_trajs, num_features = int(meta["num_trajs"]), int(meta["num_features"])
    features = np.fromfile(export_dir / "features.bin", dtype=np.float32).reshape(num_trajs, num_features)
    lengths = np.fromfile(export_dir / "lengths.bin", dtype=np.uint32).astype(np.int64)
    shares = [float(share) for share in meta["train_shares"]]
    budgets = {
        share: np.fromfile(export_dir / f"teacher_budgets_{share:g}.bin", dtype=np.uint32).astype(np.int64)
        for share in shares
    }
    presets = np.array(json.loads((export_dir / "presets.json").read_text()), dtype=np.float64)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0), lengths, budgets, presets


def write_history(out_model: Path, histories: dict[str, list[tuple[float, float]]]) -> None:
    lines = ["stage,epoch,loss,learning_rate"]
    for stage, history in histories.items():
        lines += [f"{stage},{epoch},{loss:.8g},{lr:.8g}" for epoch, (loss, lr) in enumerate(history, 1)]
    out_model.with_name(out_model.name + ".training.csv").write_text("\n".join(lines) + "\n")


def train_and_export(
    train_dir: Path,
    out_model: Path,
    seed: int,
    epochs_s1: int = STAGE1_EPOCHS,
    epochs_s2: int = STAGE2_EPOCHS,
    timings_out: dict[str, float] | None = None,
) -> Path:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    features, lengths, budgets, presets = load_export(train_dir)
    t_start = time.perf_counter()
    budget_net, s1_mean, s1_std, s1_history = train_stage1(features, lengths, budgets, epochs_s1, seed, device)
    t_stage1 = time.perf_counter()
    weight_net, s2_mean, s2_std, fixed_preset, s2_history = train_stage2(
        train_dir, features, lengths, budgets, len(presets), epochs_s2, seed, device
    )
    t_stage2 = time.perf_counter()
    save_model(
        out_model, budget_net, s1_mean, s1_std, weight_net, s2_mean, s2_std,
        np.log(presets).astype(np.float32), presets[fixed_preset].astype(np.float32),
    )
    write_history(out_model, {"stage1": s1_history, "stage2": s2_history})
    if timings_out is not None:
        timings_out["stage1_s"] = t_stage1 - t_start
        timings_out["stage2_s"] = t_stage2 - t_stage1
        timings_out["total_s"] = t_stage2 - t_start
    print(
        f"Saved {out_model} ({out_model.stat().st_size / 1024:.1f} KB) | "
        f"fixed preset {presets[fixed_preset].tolist()} | S1 {t_stage1 - t_start:.1f}s, S2 {t_stage2 - t_stage1:.1f}s"
    )
    return out_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--out-model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_and_export(args.train_dir, args.out_model, args.seed)


if __name__ == "__main__":
    main()
