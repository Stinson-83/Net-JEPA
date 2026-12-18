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


# ── Stage 3: the fixed JEPA mask sampler ────────────────────────────────────────────────────────
from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402


@dataclass
class MaskBatch:
    """Per-flow visible (context) and target packet indices, padded to the batch maximum.
    ``*_idx`` are positions in the original sequence; ``*_valid`` mark real entries."""
    ctx_idx: torch.Tensor      # [B, Nc] long
    ctx_valid: torch.Tensor    # [B, Nc] bool
    tgt_idx: torch.Tensor      # [B, Nt] long
    tgt_valid: torch.Tensor    # [B, Nt] bool

    def to(self, device) -> 'MaskBatch':
        return MaskBatch(*(t.to(device) for t in (self.ctx_idx, self.ctx_valid, self.tgt_idx, self.tgt_valid)))


def n_targets(L: int, r: float) -> int:
    """n_t = clip(round(r * L), 1, L - 4) (validation 03, Level 1). For L <= 5 the upper bound
    L - 4 is below 1, so n_t = 1 (the context keeps >= min(4, L - 1) packets); L = 1 has no
    target (one packet cannot be split)."""
    if L < 2:
        return 0
    return int(min(max(round(r * L), 1), max(L - 4, 1)))


def n_spans(L: int, n_t: int) -> int:
    """M = 1 (L < 12) | 2 (12 <= L < 32) | 3 (L >= 32), never more spans than targets."""
    m = 1 if L < 12 else 2 if L < 32 else 3
    return max(1, min(m, n_t))


def sample_flow_mask(L: int, rng: np.random.Generator, r_lo: float = 0.25, r_hi: float = 0.40):
    """One flow: (context positions, target positions), both sorted, disjoint, inside [0, L).
    No rejection: span lengths are a random composition of n_t into M parts, and the M spans are
    placed by drawing M sorted gap positions among the L - n_t context slots (stars and bars), so
    spans never overlap (adjacent spans simply merge)."""
    n_t = n_targets(L, float(rng.uniform(r_lo, r_hi)))
    if n_t == 0:
        return np.arange(L), np.zeros(0, np.int64)
    m = n_spans(L, n_t)
    cuts = np.sort(rng.choice(np.arange(1, n_t), m - 1, replace=False)) if m > 1 else np.zeros(0, np.int64)
    lens = np.diff(np.concatenate([[0], cuts, [n_t]]))
    free = L - n_t
    gaps = np.sort(rng.integers(0, free + 1, size=m))                # context packets before each span
    starts = gaps + np.concatenate([[0], np.cumsum(lens)[:-1]])
    tgt = np.concatenate([np.arange(s, s + n) for s, n in zip(starts, lens)])
    is_t = np.zeros(L, bool)
    is_t[tgt] = True
    return np.flatnonzero(~is_t), np.flatnonzero(is_t)


def sample_masks(lengths, rng: np.random.Generator, max_len: int = 64, **kw) -> MaskBatch:
    """Masks for a batch of flows with ``lengths`` real packets (clipped to ``max_len``)."""
    pairs = [sample_flow_mask(int(min(L, max_len)), rng, **kw) for L in lengths]
    nc = max(1, max(len(c) for c, _ in pairs))
    nt = max(1, max(len(t) for _, t in pairs))
    B = len(pairs)
    ci, cv = torch.zeros(B, nc, dtype=torch.long), torch.zeros(B, nc, dtype=torch.bool)
    ti, tv = torch.zeros(B, nt, dtype=torch.long), torch.zeros(B, nt, dtype=torch.bool)
    for b, (c, t) in enumerate(pairs):
        ci[b, :len(c)], cv[b, :len(c)] = torch.as_tensor(c), True
        ti[b, :len(t)], tv[b, :len(t)] = torch.as_tensor(t), True
    return MaskBatch(ci, cv, ti, tv)
