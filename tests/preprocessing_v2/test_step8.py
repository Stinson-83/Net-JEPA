import json

import numpy as np
import pandas as pd
import pytest

from netjepa.preprocessing_v2.cli import main
from netjepa.preprocessing_v2.step8_checks.robustness import perturb
from test_step7 import capture

FAST = ['step8.classifier=rf', 'step8.n_values=[8,64]', 'step8.idle_timeouts_s=[30,60]',
        'step8.burst_gaps_ms=[50,200]', 'step8.context_windows_s=[60]', 'step8.robustness_rates=[0.1]',
        'step5.dominance.enabled=false']


@pytest.fixture(scope='module')
def run8(tmp_path_factory):
    import conftest
    tmp = tmp_path_factory.mktemp('s8')
    caps = {}
    for i in range(24):
        cls = 'web' if i % 2 == 0 else 'vod'
        caps[f'{cls}_{i:02d}'] = (capture(i, cls), 'srca' if i % 4 < 2 else 'srcb')
    run = conftest.make_pipeline(tmp)
    return run(caps, steps='1-7', class_map={'web': 'web_browsing', 'vod': 'video_on_demand'}, overrides=FAST)


def report(r, name):
    return pd.read_csv(r.ctx.report(f'step8_{name}.csv'))


def check(r, name):
    main(['check', name, '--run-dir', str(r.ctx.run_dir)])


def test_ablation_and_probes(run8):
    check(run8, 'ablation')
    ab = report(run8, 'ablation')
    assert len(ab) == 12 and ab.loc[ab['variant'] == 'all', 'accuracy'].iloc[0] > 0.9
    check(run8, 'source_probe')
    sp = report(run8, 'source_probe')
    assert set(sp['scope']) == {'ALL', 'web_browsing', 'video_on_demand'} and (sp['chance'] == 0.5).all()
    check(run8, 'capture_probe')          # too few labelled flows per synthetic capture to score
    assert run8.ctx.report('step8_capture_probe.csv').is_file()


def test_reruns(run8):
    check(run8, 'accuracy_vs_n')
    assert report(run8, 'accuracy_vs_n')['n_packets'].tolist() == [8, 64]
    derived = run8.ctx.run_dir / 'derived' / 'n8'
    assert json.loads((derived / 'feature_schema.json').read_text())['shapes']['X'] == [8, 15]
    assert not (derived / 'packets_flow').exists()                 # upstream artifacts are reused
    check(run8, 'sensitivity')
    s = report(run8, 'sensitivity')
    assert len(s) == 5 and s['n_test'].min() > 0


def test_robustness_and_mixed(run8):
    check(run8, 'robustness')
    rb = report(run8, 'robustness')
    assert rb['perturbation'].tolist() == ['clean', 'loss', 'retransmission', 'reordering']
    assert rb['n_test'].min() > 0
    check(run8, 'mixed_capture')
    mx = report(run8, 'mixed_capture')
    assert set(mx['test_set']) == {'single_app', 'mixed'} and mx['n_test'].min() > 0
    merged = pd.read_parquet(run8.ctx.run_dir / 'derived' / 'mixed' / 'manifest.parquet')
    assert merged['mixed_apps'].all() and len(merged) >= 1


def test_perturbations():
    df = pd.DataFrame({'ts': np.arange(1000) * 0.01, 'payload_len': [100, 0] * 500})
    rng = np.random.RandomState(0)
    lost = perturb(df, 'loss', 0.2, rng)
    assert 850 < len(lost) < 950 and (lost['payload_len'] == 0).sum() == 500
    assert 1050 < len(perturb(df, 'retransmission', 0.2, rng)) < 1150
    re = perturb(df, 'reordering', 0.2, rng)
    assert len(re) == 1000 and re['ts'].is_monotonic_increasing


def test_v1_export_on_same_split(run8):
    main(['check', 'v1_v2', '--run-dir', str(run8.ctx.run_dir)])
    out = run8.ctx.run_dir / 'v1_export' / 'seed0'
    train, test = pd.read_parquet(out / 'pretrain.parquet'), pd.read_parquet(out / 'test.parquet')
    split = json.loads(run8.ctx.resolve('splits.json').read_text())['seeds']['0']
    assert {split[c] for c in train['source_file']} == {'train'}
    assert {split[c] for c in test['source_file']} == {'test'}
    assert np.asarray(train['packet_sequence'].iloc[0].tolist()).shape == (64, 9)
    assert len(train['flow_context'].iloc[0]) == 15
    assert (run8.ctx.report('step8_v1_v2.md')).is_file()
