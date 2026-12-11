"""
Stage 2: selector weights. An MLP predicts a distribution over selector presets, trained with
cross-entropy on the preset with the highest teacher value (score-presets).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    HIDDEN,
    LEARNING_RATE,
    MIN_LEARNING_RATE,
    WEIGHT_DECAY,
    build_mlp,
    standardize,
)

EPOCHS = 60
BATCH_SIZE = 1024
TIE_TOLERANCE = 1e-12


def stage2_targets(train_dir: Path, share: float, budgets: np.ndarray, num_presets: int):
    """Best-preset targets (ties split uniformly) for trajectories whose preset choice matters."""
    scores = np.fromfile(train_dir / f"preset_scores_{share:g}.bin", dtype=np.float64).reshape(-1, num_presets)
    best, worst = scores.max(axis=1), scores.min(axis=1)
    active = (budgets > 2) & (best - worst > TIE_TOLERANCE)
    ties = (scores[active] >= best[active, None] - TIE_TOLERANCE).astype(np.float64)
    return active, ties / ties.sum(axis=1, keepdims=True), scores


def train_stage2(
    train_dir: Path,
    features: np.ndarray,
    lengths: np.ndarray,
    budgets: dict[float, np.ndarray],
    num_presets: int,
    epochs: int,
    seed: int,
    device: str,
):
    torch.manual_seed(seed)
    feature_blocks, target_probs = [], []
    total_scores = np.zeros(num_presets)
    for share, teacher_budgets in budgets.items():
        active, probs, scores = stage2_targets(train_dir, share, teacher_budgets, num_presets)
        total_scores += scores.sum(axis=0)
        budget_f = np.maximum(2.0, teacher_budgets[active].astype(np.float32))
        length_f = np.maximum(2.0, lengths[active].astype(np.float32))
        feature_blocks.append(
            np.hstack([features[active], np.stack([np.log(budget_f), budget_f / length_f], axis=1)])
        )
        target_probs.append(probs)
        print(f"  stage 2 share {share:g}: {active.sum()} of {len(active)} trajectories with a choice")

    norm_features, mean, std = standardize(np.vstack(feature_blocks))
    features_t = torch.from_numpy(norm_features).to(device)
    probs_t = torch.from_numpy(np.vstack(target_probs).astype(np.float32)).to(device)

    model = build_mlp([norm_features.shape[1], HIDDEN, HIDDEN, num_presets], dropout_layers=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=MIN_LEARNING_RATE)

    num_samples = len(norm_features)
    history = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        perm = torch.randperm(num_samples, device=device)
        for batch_start in range(0, num_samples, BATCH_SIZE):
            batch_idx = perm[batch_start : batch_start + BATCH_SIZE]
            loss = -(probs_t[batch_idx] * F.log_softmax(model(features_t[batch_idx]), dim=1)).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_idx)
        history.append((epoch_loss / num_samples, scheduler.get_last_lr()[0]))
        scheduler.step()
    model.eval()
    # The fixed-weight baseline
    fixed_preset = int(total_scores.argmax())
    return model, mean, std, fixed_preset, history
