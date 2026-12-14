"""GUARD (read-only): the augmented online view never moves packets, so a position refers to the
same packet in the online and the target view. Only column 2 (log gap) may change."""
import numpy as np
import pytest

IAT = 2


def _check(x, mask, x_deg, mask_deg):
    assert x_deg.shape == x.shape and mask_deg.shape == mask.shape
    assert not (mask_deg & ~mask).any(), 'augmentation revealed a padding slot'
    keep = [c for c in range(x.shape[1]) if c != IAT]
    vis = np.asarray(mask_deg, bool)
    assert np.array_equal(np.asarray(x_deg)[vis][:, keep], np.asarray(x)[vis][:, keep]), \
        'a visible packet in the online view is not the packet at that position in the target view'


def test_degrade_keeps_packets_at_their_positions():
    from netjepa.datasets.augment_v2 import degrade
    rng = np.random.RandomState(0)
    for trial in range(300):
        L = 4 + trial % 61
        x = np.zeros((64, 15), np.float32)
        x[:L, 0] = np.arange(1, L + 1) / 100.0                    # unique id per packet
        x[:L, 1] = np.where(np.arange(L) % 2, 1.0, -1.0)
        x[:L, IAT] = np.random.RandomState(trial).rand(L)
        mask = np.zeros(64, bool)
        mask[:L] = True
        x_deg, mask_deg = degrade(x, mask, rng, drop_prob=1.0, drop_max_frac=0.3)
        _check(x, mask, x_deg, mask_deg)


def test_dataset_views_are_aligned(synthetic_run_dir):
    pytest.importorskip('torch')
    from netjepa.datasets.v2 import FlowDatasetV2
    ds = FlowDatasetV2(synthetic_run_dir, 0, 'pretrain', augment=True, normalise=False,
                       aug_kwargs={'drop_prob': 1.0, 'drop_max_frac': 0.3})
    assert len(ds) > 0
    for i in range(len(ds)):
        it = ds[i]
        _check(it['X'].numpy(), it['X_mask'].numpy(), it['X_deg'].numpy(), it['X_deg_mask'].numpy())
