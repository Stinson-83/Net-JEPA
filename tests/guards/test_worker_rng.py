"""GUARD (read-only): DataLoader workers, and successive epochs, draw different augmentations."""
import pytest

torch = pytest.importorskip('torch')


def _epoch(loader):
    return [b['X_deg'].clone() for b in loader]


def test_workers_and_epochs_draw_different_augmentations(synthetic_run_dir):
    from torch.utils.data import DataLoader, Subset
    from netjepa.datasets.v2 import FlowDatasetV2
    ds = FlowDatasetV2(synthetic_run_dir, 0, 'pretrain', augment=True,
                       aug_kwargs={'iat_scale_prob': 1.0, 'drop_prob': 1.0})
    idx = max(range(len(ds)), key=lambda i: int(ds[i]['X_mask'].sum()))   # the longest flow
    same_item = Subset(ds, [idx] * 8)
    loader = DataLoader(same_item, batch_size=1, num_workers=2, shuffle=False)

    e1 = _epoch(loader)
    by_worker = [e1[0::2], e1[1::2]]          # DataLoader alternates batches between the 2 workers
    assert any(not torch.equal(a, b) for a, b in zip(*by_worker)), \
        'both workers produced the same augmentation stream'
    e2 = _epoch(loader)
    assert any(not torch.equal(a, b) for a, b in zip(e1, e2)), \
        'two epochs produced identical augmentations'
