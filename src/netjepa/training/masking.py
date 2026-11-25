"""Masking and pooling helpers for JEPA pretraining (taken over unchanged from the
removed v1 phase-1 trainer)."""
from __future__ import annotations

import random

import torch


def adaptive_mask(true_len: int, short_thresh: int = 30,
                  short_ratio: float = 0.30,
                  normal_ratio: float = 0.50) -> tuple[list[int], list[int]]:
    """One contiguous masked block: ``short_ratio`` of the positions for flows
    shorter than ``short_thresh`` packets, ``normal_ratio`` otherwise.
    Returns ``(visible, masked)`` position lists."""
    ratio    = short_ratio if true_len < short_thresh else normal_ratio
    n_masked = max(1, int(true_len * ratio))
    start    = random.randint(0, true_len - n_masked)
    masked   = list(range(start, start + n_masked))
    visible  = [i for i in range(true_len) if i not in set(masked)]
    return visible, masked


def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool encoder tokens over valid (non-pad) positions. mask: True=real."""
    w = mask.float().unsqueeze(-1)               # (B, T, 1)
    return (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
