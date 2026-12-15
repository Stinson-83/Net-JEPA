"""PyTorch side (skipped when torch is not installed)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'netjepa_prep' / 'v2'))

from test_step7 import capture  # noqa: E402


@pytest.fixture(scope='module')
def run_dir(tmp_path_factory):
    import v2_harness
    caps = {}
    for i in range(24):
        cls = 'web' if i % 2 == 0 else 'vod'
        caps[f'{cls}_{i:02d}'] = (capture(i, cls), 'srca' if i % 4 < 2 else 'srcb')
    r = v2_harness.make_pipeline(tmp_path_factory.mktemp('dv2'))(
        caps, steps='1-7', class_map={'web': 'web_browsing', 'vod': 'video_on_demand'},
        overrides=['step5.dominance.enabled=false', 'step7.pretrain_min_pkts=2'])
    return r.ctx.run_dir


def test_dataset_items_and_samplers(run_dir):
    from netjepa.datasets.v2 import FlowDatasetV2, make_class_balanced_sampler, make_pretrain_sampler
    ds = FlowDatasetV2(run_dir, 0, 'finetune')
    item = ds[0]
    assert item['X'].shape == (64, 13) and item['X_mask'].dtype == torch.bool
    assert item['B'].shape == (16, 4) and item['H'].shape == (26,) and item['S'].shape == (19,)
    assert item['P'].shape == (5,) and item['label'].item() in (0, 1, 2) and 'P_valid' not in item
    assert not item['X'][~item['X_mask']].any()
    assert len(list(make_class_balanced_sampler(ds))) == len(ds)
    pre = FlowDatasetV2(run_dir, 0, 'pretrain', augment=True)
    assert 'X_deg' in pre[0] and len(list(make_pretrain_sampler(pre))) == len(pre)
    cap = FlowDatasetV2(run_dir, 0, 'test', label_mode='capture')
    assert cap.classes == ['video_on_demand', 'web_browsing'] and len(cap) > len(FlowDatasetV2(run_dir, 0, 'test'))


def test_adapter_runs_model_on_v2_batches(run_dir):
    from torch.utils.data import DataLoader
    from netjepa.adapters.v2 import NetJEPAV2
    from netjepa.datasets.v2 import FlowDatasetV2
    ds = FlowDatasetV2(run_dir, 0, 'pretrain', augment=True)
    batch = next(iter(DataLoader(ds, batch_size=4)))
    for kind, ctx_dim in (('none', 50), ('mlp', 82), ('transformer', 82)):
        model = NetJEPAV2(ds.shapes, burst_encoder=kind)
        assert model.core.flow_ctx_dim == ctx_dim
        assert model.forward_online(batch, degraded=True).shape == (4, 64, 128)
        assert model.forward_target(batch).shape == (4, 64, 128)
        model.eval()
        emb = model.forward_downstream(batch)
        assert emb.shape == (4, 128) and torch.isfinite(emb).all()


def test_adapter_without_host_context_ignores_P(run_dir):
    from torch.utils.data import DataLoader
    from netjepa.adapters.v2 import NetJEPAV2
    from netjepa.datasets.v2 import FlowDatasetV2
    ds = FlowDatasetV2(run_dir, 0, 'pretrain')
    batch = next(iter(DataLoader(ds, batch_size=4)))
    torch.manual_seed(0)
    model = NetJEPAV2(ds.shapes, burst_encoder='mlp', use_host_context=False).eval()
    assert model.core.flow_ctx_dim == 82 - 5
    other = dict(batch, P=torch.randn_like(batch['P']) * 100)
    assert torch.equal(model.forward_downstream(batch), model.forward_downstream(other))
