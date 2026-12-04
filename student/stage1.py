"""
Stage 1: budgets. An MLP predicts each trajectory's decreasing log marginal-value curve;
water-filling at one price turns the curves into budgets. Training jointly learns one price per
training share so the curves reproduce the teacher's budgets at every training share at once; at
inference time, binary search in water_filling.cpp finds the exact price for any target budget.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import build_mlp, standardize

ANCHORS = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512], dtype=np.float32)
LOG_ANCHORS = np.log(ANCHORS)

# Curves. Must match the constants of the same name in
# engine/include/backend/engine/student/student_model.hpp and water_filling.hpp
MIN_CURVE_DROP = 1e-2
TAIL_SLOPE_GUARD = 1e-3
MAX_TAIL_LOG = 4.0

# Training only
EPOCHS = 800
HIDDEN = 64
LEARNING_RATE = 2e-3
ETA_LEARNING_RATE = 1e-2  # per-share price scalars track the curve scale without weight decay
MIN_LEARNING_RATE = 1e-4  # where the cosine schedule ends
WEIGHT_DECAY = 1e-4
HUBER_DELTA = 0.25
L1_WEIGHT = 0.15
SMOOTHNESS_WEIGHT = 1e-4
GRAD_CLIP = 5.0


class MonotoneMarginalCurveNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = HIDDEN, num_anchors: int = len(ANCHORS)):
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


def train_stage1(
    features: np.ndarray,
    lengths: np.ndarray,
    budgets: dict[float, np.ndarray],
    epochs: int,
    seed: int,
    device: str,
):
    torch.manual_seed(seed)
    norm_features, mean, std = standardize(features)
    features_t = torch.from_numpy(norm_features).to(device)
    lengths_t = torch.from_numpy(lengths).to(device)
    log_anchors_t = torch.from_numpy(LOG_ANCHORS).to(device)

    shares = sorted(budgets.keys())
    target_budgets = [
        torch.from_numpy(budgets[share].astype(np.float32)).to(device) for share in shares
    ]

    model = MonotoneMarginalCurveNet(features.shape[1]).to(device)
    # One learnable cutoff price per training share, initialized in decreasing log-share order
    etas = nn.Parameter(
        torch.tensor([-np.log(share / shares[0]) for share in shares], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
            {"params": [etas], "lr": ETA_LEARNING_RATE, "weight_decay": 0.0},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=MIN_LEARNING_RATE)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        marginal_curves = model(features_t)
        loss = torch.tensor(0.0, device=device)
        for share_idx, target in enumerate(target_budgets):
            pred_budgets = eval_continuous_budget(marginal_curves, etas[share_idx], lengths_t, log_anchors_t)
            # Main term: the error in log budgets, robust to a few large misses
            loss = loss + F.huber_loss(torch.log(pred_budgets), torch.log(target), delta=HUBER_DELTA)
            # The error in points, relative to the mean budget, so large budgets count too
            loss = loss + L1_WEIGHT * F.l1_loss(pred_budgets, target) / (target.mean() + 1e-6)
        # Average over shares, plus a small penalty on large drops between anchors
        loss = loss / len(target_budgets)
        loss = loss + SMOOTHNESS_WEIGHT * ((marginal_curves[:, :-1] - marginal_curves[:, 1:]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()
    model.eval()
    return model, mean, std
