"""Helpers both stages use: feature standardization and the MLP."""

from __future__ import annotations

import numpy as np
import torch.nn as nn

HIDDEN = 64
DROPOUT = 0.05
LEARNING_RATE = 2e-3
MIN_LEARNING_RATE = 1e-4  # where the cosine schedule ends
WEIGHT_DECAY = 1e-4


def standardize(features: np.ndarray):
    mean = features.mean(axis=0).astype(np.float32)
    std = features.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return (features - mean) / std, mean, std


def build_mlp(dims: list[int], dropout_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for layer_idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[layer_idx], dims[layer_idx + 1]))
        if layer_idx + 1 < len(dims) - 1:
            layers += [nn.LayerNorm(dims[layer_idx + 1]), nn.SiLU()]
            if layer_idx < dropout_layers:
                layers.append(nn.Dropout(DROPOUT))
    return nn.Sequential(*layers)
