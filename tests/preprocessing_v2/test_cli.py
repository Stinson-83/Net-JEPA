import numpy as np
import pytest
import yaml

import make_synthetic_pcaps as syn
from netjepa.preprocessing_v2.cli import main, parse_steps
from netjepa.preprocessing_v2.config import RunContext, load_config
from netjepa.preprocessing_v2.store import FeatureStore


def test_parse_steps():
    assert parse_steps('1-3,6') == [1, 2, 3, 6]
    with pytest.raises(SystemExit):
        parse_steps('9')


def test_defaults_match_the_spec():
    cfg = load_config()
    assert cfg['step4']['idle_timeout_s'] == 60 and cfg['step4']['active_timeout_s'] == 300
    assert cfg['step6']['n_packets'] == 64 and cfg['step6']['burst_gap_ms'] == 50
    assert cfg['step6']['context_window_s'] == 60 and cfg['step3']['dup_window_ms'] == 1
    with pytest.raises(ValueError):
        load_config(overrides=['step5.label_scope=ask_user'])


def test_cli_end_to_end_parallel_and_rerun(tmp_path):
    """Whole pipeline through the CLI with 2 worker processes, then a partial
    re-run in place and a derived run."""
    raw = tmp_path / 'raw'
    for i in range(6):
        syn.write(raw / 'srca' / f'web_{i}.pcap', syn.tls_flow(sport=40000 + i, t0=1000.0 + i))
    cfg = {'paths': {'raw': str(raw), 'out': str(tmp_path / 'out')}, 'run_id': 'cli', 'workers': 2,
           'sources': {'srca': {'root': 'srca', 'class_map': {'web': 'web_browsing'}}}}
    (tmp_path / 'cfg.yaml').write_text(yaml.safe_dump(cfg))
    # the default sources (vlc / cloud_gaming / fiveg) are absent under raw: they are skipped with a warning
    main(['run', '--config', str(tmp_path / 'cfg.yaml')])
    run_dir = tmp_path / 'out' / 'cli'
    for name in ('manifest.parquet', 'handshake_meta.parquet', 'flows.parquet', 'flow_labels.parquet',
                 'feature_schema.json', 'splits.json', 'dataset_stats.md', 'run_config.yaml', 'logs/run.log',
                 'reports/step3_cleaning.csv', 'reports/step4_flow_audit.csv',
                 'reports/step5_sni_dns_discovery.csv', 'pools/0/scalers.json'):
        assert (run_dir / name).is_file(), name
    assert len(FeatureStore(run_dir).index) == 6

    main(['run', '--run-dir', str(run_dir), '--steps', '6', '--set', 'step6.n_packets=8'])
    assert FeatureStore(run_dir).load()['X'].shape == (6, 8, 15)

    main(['run', '--derive-from', str(run_dir), '--run-id', 'child', '--steps', '6',
          '--set', 'step6.n_bursts=4', '--set', f'paths.out={tmp_path / "out"}'])
    child = RunContext.open(tmp_path / 'out' / 'child')
    assert child.parent is not None and FeatureStore(child).load()['B'].shape == (6, 4, 4)
    assert not (child.run_dir / 'packets').exists()


def test_v1_passthrough(capsys):
    with pytest.raises(SystemExit) as e:
        main(['run', '--pipeline', 'v1', '--help'])
    assert e.value.code == 0
    assert '--from-csvs' in capsys.readouterr().out          # v1's own argument parser answered


def test_augmentation_keeps_structure():
    from netjepa.data_v2.augment import degrade
    rng = np.random.RandomState(0)
    x = np.zeros((16, 15), np.float32)
    mask = np.zeros(16, bool)
    mask[:10] = True
    x[:10, 0] = np.linspace(0.1, 1.0, 10)
    x[1:10, 2] = np.log1p(10.0) / 10
    x[0, 3] = 1
    total_ms = 90.0
    for _ in range(50):
        xd, md = degrade(x, mask, rng, iat_scale_prob=0.0, drop_prob=1.0)
        n = int(md.sum())
        assert 8 <= n < 10 and xd[0, 3] == 1 and not xd[n:].any()
        assert np.expm1(xd[:n, 2] * 10).sum() <= total_ms * 1.001      # gaps are carried, never invented
    xd, md = degrade(x, mask, rng, iat_scale_prob=1.0, drop_prob=0.0)
    assert md.sum() == 10 and not np.allclose(xd[:, 2], x[:, 2]) and np.allclose(xd[:, 0], x[:, 0])
