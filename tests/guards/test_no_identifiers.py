"""GUARD (read-only): rule 1 — no identifiers, no retransmission / handshake timing, no P_valid
or time-since-capture-start among model inputs."""
import numpy as np
import pytest

from conftest import syn

FEATURES = ('X', 'X_mask', 'B', 'B_mask', 'H', 'S', 'P')


def _load(run):
    from netjepa_prep.v2.store import FeatureStore
    return FeatureStore(run.ctx).load()


def _capture(c, s, sport, dport, ttl, syn_ack_dt=0.01, ack_dt=0.01):
    t = syn.Tcp(c=c, s=s, sport=sport, dport=dport, ttl=ttl)
    t._emit(t.c, 'S', options=[('MSS', t.mss)])
    t._emit(t.s, 'SA', options=[('MSS', t.mss)], dt=syn_ack_dt)
    t._emit(t.c, 'A', dt=ack_dt)
    t.send('c', syn.tls_record(syn.client_hello('test.example'))).ack('s')
    t.send('s', b'\xaa' * 1000).send('s', b'\xbb' * 1000).ack('c')
    t.send('c', b'\xcc' * 200).ack('s')
    tls = t.fin().pkts
    udp = syn.udp_flow(c=c, s=s, sport=sport + 1, dport=dport, ttl=ttl, sizes=(300, 900, 40, 1200),
                       dirs=[1, -1, 1, -1], gaps=[0.01, 0.03, 0.2, 0.004])
    return tls + udp


def test_rewriting_ips_ports_ttl_and_names_leaves_features_identical(pipeline_factory):
    a = pipeline_factory()({'capture_one': (_capture('192.168.1.10', '93.184.216.34', 40000, 443, 64), 'srca')},
                           steps='1-6')
    b = pipeline_factory()({'renamed_file': (_capture('10.77.0.9', '8.8.4.4', 51234, 8443, 128), 'srcb')},
                           steps='1-6')
    da, db = _load(a), _load(b)
    assert len(da['flow_id']) == len(db['flow_id']) == 2
    for k in FEATURES:
        assert np.array_equal(da[k], db[k]), k


def test_handshake_timing_never_reaches_features(pipeline_factory):
    fast = pipeline_factory()({'cap': _capture('192.168.1.10', '93.184.216.34', 40000, 443, 64)}, steps='1-6')
    slow = pipeline_factory()({'cap': _capture('192.168.1.10', '93.184.216.34', 40000, 443, 64,
                                               syn_ack_dt=0.250, ack_dt=0.180)}, steps='1-6')
    df, ds = _load(fast), _load(slow)
    for k in FEATURES:
        assert np.array_equal(df[k], ds[k]), k


def test_schema_has_no_banned_inputs():
    from netjepa_prep.v2.config import load_config
    from netjepa_prep.v2.step6_features import feature_schema
    schema = feature_schema(load_config()['step6'])
    banned_inputs = {'is_retx', 'is_ooo', 'ttl', 'src_ip', 'dst_ip', 'client_ip', 'server_ip_value',
                     'sport', 'dport', 'sni', 'capture_id', 'source', 'payload'}
    for group in ('X', 'B', 'H', 'S', 'P'):
        for f in schema[group]:
            name = f['name'].lower()
            assert 'retx' not in name and 'ooo' not in name, f
            assert 'handshake' not in name and 'rtt' not in name, f
            assert 'p_valid' not in name and 'since_capture' not in name, f
            if group != 'P':
                assert not set(f['inputs']) & banned_inputs, f


def test_dataset_items_carry_no_capture_position(synthetic_run_dir):
    pytest.importorskip('torch')
    from netjepa.datasets.v2 import FlowDatasetV2
    for pool, augment in (('pretrain', True), ('finetune', False)):
        item = FlowDatasetV2(synthetic_run_dir, 0, pool, augment=augment)[0]
        assert 'P_valid' not in item
        assert not any(k.lower() in {'capture_id', 'source', 'capture_idx', 'source_idx'} for k in item)
