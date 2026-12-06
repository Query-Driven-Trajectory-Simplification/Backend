"""Writes the binary model file that load_model in engine/src/student/student_model.cpp reads."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch.nn as nn

from stage1 import LOG_ANCHORS

# Must match kModelMagic and kModelVersion in student_model.hpp
MODEL_MAGIC = 0x53544431  # "STD1"
MODEL_VERSION = 3


def save_model(
    out_path: Path,
    budget_net: nn.Module,
    s1_mean: np.ndarray,
    s1_std: np.ndarray,
    weight_net: nn.Sequential,
    s2_mean: np.ndarray,
    s2_std: np.ndarray,
    log_presets: np.ndarray,
    fixed_weights: np.ndarray,
) -> None:
    def write_u32(out_file, val: int) -> None:
        out_file.write(struct.pack("<I", int(val)))

    def write_f32(out_file, arr: np.ndarray) -> None:
        out_file.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())

    def write_seq(out_file, seq: nn.Sequential) -> None:
        # Each Linear, with the LayerNorm right after it if there is one
        modules = list(seq)
        layers = [
            (module, next_module if isinstance(next_module, nn.LayerNorm) else None)
            for module, next_module in zip(modules, modules[1:] + [None])
            if isinstance(module, nn.Linear)
        ]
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
