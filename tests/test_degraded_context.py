"""Stage 5: the degraded context view (v1 degradation) keeps positions and hides dropped packets."""
import numpy as np
import torch

from netjepa.datasets.augment_v2 import degrade
from netjepa.model.flow_jepa import FlowJEPA, FlowMAE, degraded_context
from netjepa.training.masking import sample_masks


def _batch(b=6, L=40, f=13, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, 64, f, generator=g)
    m = torch.zeros(b, 64, dtype=torch.bool)
    m[:, :L] = True
    return x * m[..., None], m


def test_dropped_packets_are_invisible_to_context():
    x, m = _batch()
    masks = sample_masks(m.sum(1).numpy(), np.random.default_rng(0), max_len=64)
    md = m.clone()
    md[:, 5:12] = False                                  # a loss burst
    dm = degraded_context(masks, md)
    hidden = (masks.ctx_idx >= 5) & (masks.ctx_idx < 12) & masks.ctx_valid
    assert hidden.any()
    assert not (dm.ctx_valid & hidden).any()
    assert torch.equal(dm.ctx_idx, masks.ctx_idx) and torch.equal(dm.tgt_idx, masks.tgt_idx)
    model = FlowJEPA(13).eval()
    xd = x.clone()
    a = model.context_latents(xd, m, dm)
    xd2 = xd.clone(); xd2[:, 5:12] = 99.0                # what a dropped packet holds cannot matter
    b = model.context_latents(xd2, m, dm)
    assert torch.allclose(a[dm.ctx_valid], b[dm.ctx_valid], atol=1e-5)


def test_targets_stay_clean():
    x, m = _batch()
    masks = sample_masks(m.sum(1).numpy(), np.random.default_rng(1), max_len=64)
    torch.manual_seed(0)
    for model in (FlowJEPA(13), FlowMAE(13)):
        out = model.loss(x, m, masks, x * 0.5, m)
        assert torch.isfinite(out['loss'])


def test_degrade_keeps_positions():
    x = np.zeros((64, 13), np.float32); m = np.zeros(64, bool); m[:30] = True
    x[:30, 2] = np.log1p(np.arange(30)) / 10; x[0, 3] = 1
    xd, md = degrade(x, m, np.random.RandomState(3), drop_prob=1.0, iat_scale_prob=0.0)
    assert md[0] and md.sum() < 30 and not md[30:].any()
    assert (xd[~md] == 0).all()
