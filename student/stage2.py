"""
Stage 2: selector weights. An MLP predicts a distribution over selector presets, trained on the
teacher's own value of each preset's output (score-presets).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import build_mlp, standardize

# Target temperature, chosen on pseudo split 1001 from {0.001, 0.003, 0.01, 0.03}; J4 was flat
# across them
TAU = 0.003

EPOCHS = 60
HIDDEN = 64
LEARNING_RATE = 2e-3
MIN_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 1024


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

    model = build_mlp([norm_features.shape[1], HIDDEN, HIDDEN, num_presets], dropout_layers=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=MIN_LEARNING_RATE)

    num_samples = len(norm_features)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(num_samples, device=device)
        for batch_start in range(0, num_samples, BATCH_SIZE):
            batch_idx = perm[batch_start : batch_start + BATCH_SIZE]
            loss = (
                -(probs_t[batch_idx] * F.log_softmax(model(features_t[batch_idx]), dim=1)).sum(dim=1)
                * weights_t[batch_idx]
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    # The fixed-weight baseline
    fixed_preset = int(total_scores.argmax())
    return model, mean, std, fixed_preset
