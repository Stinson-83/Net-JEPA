"""GUARD (read-only): the JEPA mask sampler terminates and returns valid masks for every length."""
import signal

import numpy as np
import pytest

torch = pytest.importorskip('torch')


def _alarm(*_):
    raise TimeoutError('sample_masks did not terminate')


def test_valid_masks_for_every_length_1_to_64():
    from netjepa.training.masking import sample_masks
    rng = np.random.default_rng(0)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(60)
    try:
        for L in range(1, 65):
            for _ in range(50):
                m = sample_masks([L, 64, 1], rng, max_len=64)
                ci = m.ctx_idx[0][m.ctx_valid[0]]
                ti = m.tgt_idx[0][m.tgt_valid[0]]
                ctx, tgt = ci.tolist(), ti.tolist()
                assert all(0 <= i < L for i in ctx + tgt), (L, ctx, tgt)      # never padding
                assert len(set(ctx)) == len(ctx) and len(set(tgt)) == len(tgt)
                assert not set(ctx) & set(tgt), (L, ctx, tgt)                  # disjoint
                assert len(ctx) >= min(4, L - 1), (L, ctx)
                if L >= 2:
                    assert len(tgt) >= 1, (L, tgt)
                assert m.ctx_idx.shape[0] == m.tgt_idx.shape[0] == 3
                assert m.ctx_valid.dtype == torch.bool and m.tgt_valid.dtype == torch.bool
    finally:
        signal.alarm(0)
