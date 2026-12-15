"""Network-behaviour augmentations on a v2 packet sequence (numpy, raw X).

Network-behaviour augmentations (Horowicz et al., IEEE TNSM 2024): timing rescale and packet
loss. They act on the unnormalised X of Step 6, where
``X[:, 2] = log1p(gap_ms) / 10`` and ``X[:, 3]`` marks the first packet.

Packets never move: a dropped packet only becomes invisible (mask False, row zeroed), and the
next surviving packet's gap spans it, so position i is the same packet in both views."""
from __future__ import annotations

import numpy as np

IDX_IAT, IDX_FIRST = 2, 3


def degrade(x: np.ndarray, mask: np.ndarray, rng: np.random.RandomState,
            iat_scale_prob: float = 0.8, iat_scale_min: float = 0.5, iat_scale_max: float = 1.5,
            drop_prob: float = 0.5, drop_max_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Return a degraded copy of (x [N, F], mask [N])."""
    x, mask = x.copy(), mask.copy()
    n = int(mask.sum())
    gaps = np.expm1(x[:n, IDX_IAT] * 10.0)
    if rng.rand() < iat_scale_prob:
        gaps = gaps * rng.uniform(iat_scale_min, iat_scale_max)
    keep = np.ones(n, bool)
    if n >= 4 and rng.rand() < drop_prob:
        run = rng.randint(1, max(2, int(n * drop_max_frac) + 1))
        start = rng.randint(1, n - run + 1)              # the first packet is never dropped
        keep[start:start + run] = False
    if not keep.all():
        # a surviving packet's gap spans the packets dropped just before it
        carried = np.zeros(n)
        acc = 0.0
        for i in range(n):
            if keep[i]:
                carried[i] = gaps[i] + acc
                acc = 0.0
            else:
                acc += gaps[i]
        x[:n, IDX_IAT] = np.log1p(carried) / 10.0
        x[:n][~keep] = 0.0
        mask[:n] = keep
    else:
        x[:n, IDX_IAT] = np.log1p(gaps) / 10.0
    return x.astype(np.float32), mask
