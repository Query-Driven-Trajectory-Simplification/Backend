#!/usr/bin/env python3
"""
Student trainer. Reads a `student_tool export` + `score-presets` directory and writes one binary
model for the C++ side.

Stage 1: an MLP predicts each trajectory's decreasing log marginal-value curve; water-filling at
one price turns the curves into budgets. Trained through the water-filling to reproduce the
teacher's budgets at every training share at once.
Stage 2: an MLP predicts a distribution over selector presets. Targets come from the teacher's own
per-trajectory value of each preset's output (score-presets): softmax of the fraction of the best
preset's gain each preset loses, divided by tau, weighted by how much value the choice decides.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ANCHORS = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512], dtype=np.float32)
LOG_ANCHORS = np.log(ANCHORS)
MODEL_MAGIC = 0x53544431  # "STD1"
MODEL_VERSION = 2  # 2: fixed preset weights at the end
# Stage 1 curves and water-filling. Must match the constants of the same name in
# engine/include/backend/engine/student/student_model.hpp and water_filling.hpp
MIN_CURVE_DROP = 1e-2
TAIL_SLOPE_GUARD = 1e-3
MAX_TAIL_LOG = 4.0
ETA_SEARCH_BELOW = 15.0
ETA_SEARCH_ABOVE = 2.0
BISECTION_STEPS = 44
# Stage 2 target temperature, chosen on pseudo split 1001 from {0.001, 0.003, 0.01, 0.03}; J4 was
# flat across them
TAU = 0.003


def load_export(export_dir: Path):
    meta = json.loads((export_dir / "meta.json").read_text())
    num_trajs, num_features = int(meta["num_trajs"]), int(meta["num_features"])
    features = np.fromfile(export_dir / "features.bin", dtype=np.float32).reshape(num_trajs, num_features)
    lengths = np.fromfile(export_dir / "lengths.bin", dtype=np.uint32).astype(np.int64)
    shares = [float(share) for share in meta["train_shares"]]
    presets = np.array(json.loads((export_dir / "presets.json").read_text()), dtype=np.float64)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0), lengths, shares, presets


def standardize(features: np.ndarray):
    mean = features.mean(axis=0).astype(np.float32)
    std = np.where(features.std(axis=0) < 1e-6, 1.0, features.std(axis=0)).astype(np.float32)
    return (features - mean) / std, mean, std


def build_mlp(dims: list[int], dropout_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for layer_idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[layer_idx], dims[layer_idx + 1]))
        if layer_idx + 1 < len(dims) - 1:
            layers += [nn.LayerNorm(dims[layer_idx + 1]), nn.SiLU()]
            if layer_idx < dropout_layers:
                layers.append(nn.Dropout(0.05))
    return nn.Sequential(*layers)


class MonotoneMarginalCurveNet(nn.Module):
    """Predicts strictly decreasing log-marginal-utility curves across log budget anchors."""

    def __init__(self, in_dim: int, hidden: int = 64, num_anchors: int = len(ANCHORS)):
        super().__init__()
        self.net = build_mlp([in_dim, hidden, hidden, num_anchors], dropout_layers=2)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        start = raw[:, :1]
        drops = F.softplus(raw[:, 1:]) + MIN_CURVE_DROP  # strictly positive drops enforce monotonicity
        return torch.cat([start, start - torch.cumsum(drops, dim=1)], dim=1)


def eval_continuous_budget(
    marginal_curves: torch.Tensor, eta: torch.Tensor, lengths: torch.Tensor, log_anchors: torch.Tensor
):
    # Mirrors continuous_budget_for_curve in water_filling.cpp
    frac = torch.clamp(
        (marginal_curves[:, :-1] - eta) / (marginal_curves[:, :-1] - marginal_curves[:, 1:]), 0.0, 1.0
    )
    log_budget = log_anchors[0] + (frac * (log_anchors[1:] - log_anchors[:-1]).unsqueeze(0)).sum(dim=1)
    last_slope = (marginal_curves[:, -2] - marginal_curves[:, -1]) / (log_anchors[-1] - log_anchors[-2])
    tail = torch.clamp(
        (marginal_curves[:, -1] - eta) / (last_slope + TAIL_SLOPE_GUARD), min=0.0, max=MAX_TAIL_LOG
    )
    return torch.minimum(torch.clamp(torch.exp(log_budget + tail), min=2.0), lengths.float())


def differentiable_water_filling(
    marginal_curves: torch.Tensor, lengths: torch.Tensor, total_budget: float, log_anchors: torch.Tensor
):
    """1D Lagrangian water-filling with exact Implicit Function Theorem (IFT) backward pass."""
    with torch.no_grad():
        # Same bounds and steps as bisect_water_level in water_filling.cpp
        low_eta = marginal_curves.min() - ETA_SEARCH_BELOW
        high_eta = marginal_curves.max() + ETA_SEARCH_ABOVE
        for _ in range(BISECTION_STEPS):
            mid_eta = 0.5 * (low_eta + high_eta)
            if eval_continuous_budget(marginal_curves, mid_eta, lengths, log_anchors).sum() > total_budget:
                low_eta = mid_eta
            else:
                high_eta = mid_eta
        eta_star = 0.5 * (low_eta + high_eta)

    # IFT: since F(curves, eta*) = sum(b_i) - B = 0, d(eta*)/d(curves) = -(dF/d(curves)) / (dF/d(eta))
    eta_var = eta_star.detach().requires_grad_(True)
    dF_deta = torch.autograd.grad(
        eval_continuous_budget(marginal_curves.detach(), eta_var, lengths, log_anchors).sum(), eta_var
    )[0].detach().clamp(max=-1e-3)
    constraint_residual = (
        eval_continuous_budget(marginal_curves, eta_star.detach(), lengths, log_anchors).sum() - total_budget
    )
    eta_ift = eta_star.detach() - constraint_residual / dF_deta
    return eval_continuous_budget(marginal_curves, eta_ift, lengths, log_anchors)


def train_stage1(
    features: np.ndarray,
    lengths: np.ndarray,
    budgets: dict[float, np.ndarray],
    epochs: int,
    seed: int,
    device: str,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    norm_features, mean, std = standardize(features)
    features_t = torch.from_numpy(norm_features).to(device)
    lengths_t = torch.from_numpy(lengths).to(device)
    log_anchors_t = torch.from_numpy(LOG_ANCHORS).to(device)
    targets = {
        share: (torch.from_numpy(budget.astype(np.float32)).to(device), float(budget.sum()))
        for share, budget in budgets.items()
    }

    model = MonotoneMarginalCurveNet(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        marginal_curves = model(features_t)
        loss = torch.tensor(0.0, device=device)
        for target_budgets, total_budget in targets.values():
            pred_budgets = differentiable_water_filling(marginal_curves, lengths_t, total_budget, log_anchors_t)
            loss = loss + F.huber_loss(torch.log(pred_budgets), torch.log(target_budgets), delta=0.25)
            loss = loss + 0.15 * F.l1_loss(pred_budgets, target_budgets) / (target_budgets.mean() + 1e-6)
        loss = loss / len(targets) + 1e-4 * ((marginal_curves[:, :-1] - marginal_curves[:, 1:]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
    model.eval()
    return model, mean, std


def stage2_targets(train_dir: Path, share: float, budgets: np.ndarray, num_presets: int, tau: float):
    """Soft targets and weights over presets for trajectories whose preset choice matters.

    r_p = (s_p - max s) / (max s - s_endpoints) is the fraction of the best preset's gain over
    endpoints only that preset p loses; target = softmax(r / tau). Weight = max s - min s, the
    teacher value the choice decides."""
    scores = np.fromfile(train_dir / f"preset_scores_{share:g}.bin", dtype=np.float64).reshape(-1, num_presets)
    base = np.fromfile(train_dir / f"label_base_{share:g}.bin", dtype=np.float64).reshape(-1, 2)
    best, worst = scores.max(axis=1), scores.min(axis=1)
    gain = best - base[:, 0]
    active = (budgets > 2) & (gain > 1e-12) & (best - worst > 1e-15)
    rel = (scores[active] - best[active, None]) / gain[active, None]
    logits = np.clip(rel / tau, -30.0, 0.0)
    probs = np.exp(logits)
    return active, probs / probs.sum(axis=1, keepdims=True), (best - worst)[active], scores


def train_stage2(
    train_dir: Path,
    features: np.ndarray,
    lengths: np.ndarray,
    budgets: dict[float, np.ndarray],
    num_presets: int,
    tau: float,
    epochs: int,
    seed: int,
    device: str,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    feature_blocks, target_probs, sample_weights = [], [], []
    total_scores = np.zeros(num_presets)
    for share, teacher_budgets in budgets.items():
        active, probs, stake, scores = stage2_targets(train_dir, share, teacher_budgets, num_presets, tau)
        total_scores += scores.sum(axis=0)
        budget_f = np.maximum(2.0, teacher_budgets[active].astype(np.float32))
        length_f = np.maximum(2.0, lengths[active].astype(np.float32))
        feature_blocks.append(
            np.hstack([features[active], np.stack([np.log(budget_f), budget_f / length_f, np.log(length_f / budget_f)], axis=1)])
        )
        target_probs.append(probs)
        sample_weights.append(stake / stake.mean())  # each share counts equally
        print(f"  stage 2 share {share:g}: {active.sum()} of {len(active)} trajectories with a choice")

    norm_features, mean, std = standardize(np.vstack(feature_blocks))
    features_t = torch.from_numpy(norm_features).to(device)
    probs_t = torch.from_numpy(np.vstack(target_probs).astype(np.float32)).to(device)
    weights_t = torch.from_numpy(np.concatenate(sample_weights).astype(np.float32)).to(device)
    weights_t = weights_t / weights_t.mean()

    model = build_mlp([norm_features.shape[1], 64, 64, num_presets], dropout_layers=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    num_samples = len(norm_features)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(num_samples, device=device)
        for batch_start in range(0, num_samples, 1024):
            batch_idx = perm[batch_start : batch_start + 1024]
            loss = (
                -(probs_t[batch_idx] * F.log_softmax(model(features_t[batch_idx]), dim=1)).sum(dim=1)
                * weights_t[batch_idx]
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    # Fixed-weight baseline: the preset with the highest total teacher value on the labels
    fixed_preset = int(total_scores.argmax())
    return model, mean, std, fixed_preset


def save_model(
    out_path: Path,
    budget_net,
    s1_mean,
    s1_std,
    weight_net,
    s2_mean,
    s2_std,
    log_presets: np.ndarray,
    fixed_weights: np.ndarray,
):
    def write_u32(out_file, val: int) -> None:
        out_file.write(struct.pack("<I", int(val)))

    def write_f32(out_file, arr: np.ndarray) -> None:
        out_file.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())

    def write_seq(out_file, seq: nn.Sequential) -> None:
        modules, layers, idx = list(seq), [], 0
        while idx < len(modules):
            if isinstance(modules[idx], nn.Linear):
                layernorm = (
                    modules[idx + 1]
                    if (idx + 1 < len(modules) and isinstance(modules[idx + 1], nn.LayerNorm))
                    else None
                )
                layers.append((modules[idx], layernorm))
                idx += 2 if layernorm is not None else 1
            else:
                idx += 1
        write_u32(out_file, len(layers))
        for linear, layernorm in layers:
            write_u32(out_file, linear.in_features)
            write_u32(out_file, linear.out_features)
            write_u32(out_file, 1 if layernorm is not None else 0)
            write_f32(out_file, linear.weight.detach().cpu().numpy())
            write_f32(out_file, linear.bias.detach().cpu().numpy())
            if layernorm is not None:
                write_f32(out_file, layernorm.weight.detach().cpu().numpy())
                write_f32(out_file, layernorm.bias.detach().cpu().numpy())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as out_file:
        write_u32(out_file, MODEL_MAGIC)
        write_u32(out_file, MODEL_VERSION)

        write_u32(out_file, len(s1_mean))
        write_u32(out_file, len(LOG_ANCHORS))
        write_f32(out_file, s1_mean)
        write_f32(out_file, s1_std)
        write_f32(out_file, LOG_ANCHORS)
        write_seq(out_file, budget_net.net)

        write_u32(out_file, len(s2_mean))
        write_u32(out_file, len(log_presets))
        write_f32(out_file, s2_mean)
        write_f32(out_file, s2_std)
        write_f32(out_file, log_presets)
        write_seq(out_file, weight_net)
        write_f32(out_file, fixed_weights)


def train_and_export(
    train_dir: Path,
    out_model: Path,
    tau: float = TAU,
    epochs_s1: int = 350,
    epochs_s2: int = 60,
    seed: int = 42,
) -> Path:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    features, lengths, shares, presets = load_export(train_dir)
    budgets = {
        share: np.fromfile(train_dir / f"teacher_budgets_{share:g}.bin", dtype=np.uint32).astype(np.int64)
        for share in shares
    }
    t_start = time.perf_counter()
    budget_net, s1_mean, s1_std = train_stage1(features, lengths, budgets, epochs_s1, seed, device)
    t_stage1 = time.perf_counter()
    weight_net, s2_mean, s2_std, fixed_preset = train_stage2(
        train_dir, features, lengths, budgets, len(presets), tau, epochs_s2, seed, device
    )
    t_stage2 = time.perf_counter()
    save_model(
        out_model, budget_net, s1_mean, s1_std, weight_net, s2_mean, s2_std,
        np.log(presets).astype(np.float32), presets[fixed_preset].astype(np.float32),
    )
    print(
        f"Saved {out_model} ({out_model.stat().st_size / 1024:.1f} KB) | tau {tau:g} | "
        f"fixed preset {presets[fixed_preset].tolist()} | S1 {t_stage1 - t_start:.1f}s, S2 {t_stage2 - t_stage1:.1f}s"
    )
    return out_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--out-model", type=Path, required=True)
    parser.add_argument("--tau", type=float, default=TAU)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_and_export(args.train_dir, args.out_model, args.tau, seed=args.seed)


if __name__ == "__main__":
    main()
