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

ANCHORS = np.array([2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], dtype=np.float32)
LOG_ANCHORS = np.log(ANCHORS)

# Must match kMinCurveDrop in engine/include/backend/engine/student/student_model.hpp
MIN_CURVE_DROP = 1e-2

# Training only
EPOCHS = 800
HIDDEN = 64
LEARNING_RATE = 2e-3
MIN_LEARNING_RATE = 1e-4  # where the cosine schedule ends
WEIGHT_DECAY = 1e-4
HUBER_DELTA = 0.25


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
    return torch.minimum(torch.clamp(torch.exp(log_budget), min=2.0), lengths.float())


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
        list(model.parameters()) + [etas], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=MIN_LEARNING_RATE)

    model.train()
    history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        marginal_curves = model(features_t)
        loss = torch.tensor(0.0, device=device)
        for share_idx, target in enumerate(target_budgets):
            pred_budgets = eval_continuous_budget(marginal_curves, etas[share_idx], lengths_t, log_anchors_t)
            loss = loss + F.huber_loss(torch.log(pred_budgets), torch.log(target), delta=HUBER_DELTA)
        loss = loss / len(target_budgets)
        loss.backward()
        history.append((loss.item(), scheduler.get_last_lr()[0]))
        optimizer.step()
        scheduler.step()
    model.eval()
    return model, mean, std, history
