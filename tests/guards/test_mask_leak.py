"""GUARD (read-only): the context encoder and predictor never see masked or padded packets."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')


def test_perturbing_hidden_packets_leaves_context_outputs_identical():
    from netjepa.model.flow_jepa import FlowJEPA
    from netjepa.training.masking import sample_masks
    torch.manual_seed(0)
    lengths = [64, 30, 9, 5]
    x_mask = torch.zeros(4, 64, dtype=torch.bool)
    for b, L in enumerate(lengths):
        x_mask[b, :L] = True
    x = torch.randn(4, 64, 15) * x_mask.unsqueeze(-1)
    masks = sample_masks(lengths, np.random.default_rng(1), max_len=64)
    model = FlowJEPA(n_features=15).eval()

    visible = torch.zeros(4, 64, dtype=torch.bool)
    for b in range(4):
        visible[b, masks.ctx_idx[b][masks.ctx_valid[b]]] = True
    noise = torch.randn_like(x) * 100.0
    x2 = torch.where(visible.unsqueeze(-1), x, x + noise)        # change every hidden packet
    assert not torch.equal(x, x2)

    with torch.no_grad():
        c1, c2 = model.context_latents(x, x_mask, masks), model.context_latents(x2, x_mask, masks)
        p1, p2 = model.predict(x, x_mask, masks), model.predict(x2, x_mask, masks)
    cv, tv = masks.ctx_valid, masks.tgt_valid                  # padding rows are unconstrained
    assert torch.equal(c1[cv], c2[cv]), 'context encoder output depends on masked / padded packets'
    assert torch.equal(p1[tv], p2[tv]), 'predictor output depends on masked / padded packets'
