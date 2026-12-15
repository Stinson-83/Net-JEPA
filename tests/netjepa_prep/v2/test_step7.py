import json

import numpy as np
import pytest

import make_synthetic_pcaps as syn
from netjepa_prep.v2.store import FeatureStore, load_pool, load_scalers, pool_table, standardise


def capture(i: int, cls: str):
    sni = 'test.example' if cls == 'web' else 'media.app.example'
    t = syn.Tcp(sport=40000 + i, t0=1000.0 + i).handshake()
    t.send('c', syn.tls_record(syn.client_hello(sni))).ack('s')
    base = 250 if cls == 'web' else 1100                 # the two classes differ in packet size
    for k in range(6 + i % 5):
        t.send('s', bytes([k]) * (base + 5 * i + 10 * k)).send('c', b'\x09' * (60 + i))
    app = t.fin().pkts
    dns = syn.udp_flow(s='8.8.8.8', sport=5000 + i, dport=53, t0=999.0 + i, sizes=(40, 90), dirs=[1, -1])
    other = syn.udp_flow(sport=52000 + i, dport=40000, t0=1001.0 + i, sizes=(200,) * (10 + i % 3), dirs=None)
    return app + dns + other


@pytest.fixture
def run7(pipeline):
    caps = {}
    for i in range(24):
        cls = 'web' if i % 2 == 0 else 'vod'
        caps[f'{cls}_{i:02d}'] = (capture(i, cls), 'srca' if i % 4 < 2 else 'srcb')
    return pipeline(caps, steps='1-7', class_map={'web': 'web_browsing', 'vod': 'video_on_demand'},
                    overrides=['step5.dominance.enabled=false'])


def test_capture_level_split(run7):
    splits = json.loads(run7.ctx.resolve('splits.json').read_text())
    assert set(splits['seeds']) == {'0', '1', '2'}
    m = run7.manifest.set_index('capture_id')
    for seed, split in splits['seeds'].items():
        assert set(split.values()) == {'train', 'val', 'test'}
        assert len(split) == 24
        for cls in ('web_browsing', 'video_on_demand'):
            parts = {split[c] for c in m.index[m['capture_class'] == cls]}
            assert parts == {'train', 'val', 'test'}
        t = pool_table(run7.ctx, int(seed))
        assert (t.groupby('capture_id')['split'].nunique() == 1).all()       # a capture is never split
        assert (t['split'] == t['capture_id'].map(split)).all()
    assert splits['seeds']['0'] != splits['seeds']['1']
    assert set(splits['loso']) == {'srca', 'srcb'}


def test_pools(run7):
    t = pool_table(run7.ctx, 0)
    in_pool = lambda p: t['pool'].str.split(',').map(lambda ps: p in ps)     # noqa: E731
    assert set(t.loc[in_pool('pretrain'), 'split']) == {'train'}             # no test capture in pretraining
    assert set(t.loc[in_pool('finetune'), 'split']) == {'train'}
    assert set(t.loc[in_pool('val'), 'split']) == {'val'} and set(t.loc[in_pool('test'), 'split']) == {'test'}
    assert set(t.loc[in_pool('finetune'), 'label']) == {'web_browsing', 'video_on_demand', 'Background'}
    assert set(t.loc[in_pool('test_uncertain'), 'label_group']) == {'uncertain'}
    assert (t.loc[in_pool('pretrain'), 'n_data_pkts'] >= 8).all()
    assert 'uncertain' in set(t.loc[in_pool('pretrain'), 'label_group'])
    ids = run7.ctx.resolve('pools', '0', 'finetune.txt').read_text().split()
    assert sorted(ids) == sorted(t.loc[in_pool('finetune'), 'flow_id'])
    labels = json.loads(run7.ctx.resolve('labels.json').read_text())
    assert labels['classes'] == ['video_on_demand', 'web_browsing', 'Background']


def test_label_fraction_subsets_are_nested(run7):
    read = lambda n: set(run7.ctx.resolve('pools', '0', f'{n}.txt').read_text().split())   # noqa: E731
    s10, s25, s50, full = read('finetune_10'), read('finetune_25'), read('finetune_50'), read('finetune')
    assert s10 and s10 <= s25 <= s50 <= full and len(s50) < len(full)


def test_scalers_fitted_on_finetune_only(run7):
    ft = load_pool(run7.ctx, 0, 'finetune')
    sc = load_scalers(run7.ctx, 0)
    assert sc['n_fit_flows'] == len(ft['flow_id'])
    assert np.allclose(sc['S']['mean'], ft['S'].mean(axis=0), atol=1e-5)
    assert np.allclose(sc['X']['mean'][0], ft['X'][ft['X_mask']][:, 0].mean(), atol=1e-5)
    assert sc['X']['mean'][1] == 0 and sc['X']['std'][1] == 1                # direction is not rescaled
    z = standardise(ft, sc)
    assert np.allclose(z['S'].mean(axis=0), 0, atol=1e-3)
    assert not z['X'][~ft['X_mask']].any()                                   # padding stays zero
    test = load_pool(run7.ctx, 0, 'test')
    assert set(test['label_id']) <= {0, 1, 2} and len(test['flow_id']) > 0
    assert set(np.unique(ft['source'])) == {'srca', 'srcb'}


def test_stats_and_store(run7):
    md = run7.ctx.resolve('dataset_stats.md').read_text()
    assert 'Label cleaning' in md and 'Seed 0' in md
    store = FeatureStore(run7.ctx)
    some = store.index['flow_id'].iloc[[5, 1, 9]].tolist()
    assert store.load(some)['flow_id'].tolist() == some


def test_frozen_split_maps_capture_keys_to_fold_parts(tmp_path):
    import json
    import pandas as pd
    from netjepa_prep.v2.folds import make_folds, save_folds
    from netjepa_prep.v2.step7_assemble import frozen_split
    keys = [f's:c{i}' for i in range(15)]
    caps = pd.DataFrame({'capture_key': keys, 'source': 's', 'app': ['a', 'b', 'c'] * 5,
                         'traffic_class': ['a', 'b', 'c'] * 5, 'group': keys})
    path = tmp_path / 'folds.json'
    save_folds(make_folds(caps, seed=0), path)
    F = json.loads(path.read_text())
    v2caps = pd.DataFrame({'capture_id': [f'id{i}' for i in range(16)], 'source': 's',
                           'path': [f'/x/c{i}.pcap' for i in range(16)]})
    for k in range(3):
        sp = frozen_split(v2caps, k, path)
        assert sp['id15'] == 'unused'                                    # not in the folds file
        assert {f'id{i}' for i in range(15) if sp[f'id{i}'] == 'test'} == \
               {f'id{c[3:]}' for c in F['folds'][k]['test']}
