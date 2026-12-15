import json

import numpy as np
import pandas as pd

import make_synthetic_pcaps as syn
import pytest
from netjepa_prep.v2.step6_features import (FORBIDDEN_INPUTS, PACKET_INPUTS, feature_schema,
                                                      handshake_phase, host_context, timing_clock)
from netjepa_prep.v2.config import load_config
from netjepa_prep.v2.store import FeatureStore

L = np.log1p


def test_three_packet_flow_hand_computed(pipeline):
    r = pipeline({'three': syn.three_packet_flow()}, steps='1-6')
    d = FeatureStore(r.ctx).load()
    assert len(d['flow_id']) == 1
    X, m = d['X'][0], d['X_mask'][0]
    assert X.shape == (64, 13) and m.tolist() == [True] * 3 + [False] * 61
    udp_other = [0, 0, 1, 0, 0]
    # sizes are IP total length: UDP payload + 28 bytes of IPv4 + UDP header
    want = np.array([
        [128 / 1500, 1, 0.0, 1, 0, 0, 0, 0] + udp_other,
        [1488 / 1500, -1, L(5) / 10, 0, 0, 0, 0, 0] + udp_other,
        [28 / 1500, 1, L(20) / 10, 0, 0, 0, 0, 0] + udp_other,
    ])
    assert np.allclose(X[:3], want, atol=1e-4) and not X[3:].any()

    B, bm = d['B'][0], d['B_mask'][0]
    assert B.shape == (16, 4) and bm.tolist() == [True, True] + [False] * 14
    assert np.allclose(B[:2], [[L(128), L(1), 0, L(5)], [-L(1488), L(1), 0, 0]], atol=1e-3)

    H = d['H'][0]
    assert H.shape == (26,)
    up_size, up_iat, down_size, down_iat = H[:7], H[7:13], H[13:20], H[20:]
    assert up_size.tolist() == [0.5, 0, 0.5, 0, 0, 0, 0]           # 28 B header-only, 128 B
    assert up_iat.tolist() == [0, 0, 1, 0, 0, 0]                 # one 25 ms gap between the up packets
    assert down_size.tolist() == [0, 0, 0, 0, 0, 0, 1] and not down_iat.any()

    S = d['S'][0]
    want_s = [L(156), L(1488), L(2), L(1), 156 / 1644, L(25), L(3 / 0.025), 0, 0, 0, 0,
              L(25), 0, 0, 0, 78 / 1500, 50 / 1500, 1488 / 1500, 0]
    assert S.shape == (19,) and np.allclose(S, want_s, atol=1e-3)
    assert not d['P'][0].any() and 'P_valid' not in d


def test_window_stops_at_nth_sequence_packet(pipeline):
    pkts = syn.udp_flow(sizes=(100,) * 10 + (1400,) * 10, gaps=[0.01] * 20)
    r = pipeline({'w': pkts}, steps='1-6', overrides=['step6.n_packets=10'])
    d = FeatureStore(r.ctx).load()
    assert d['X'].shape[1] == 10 and d['X_mask'][0].all()
    assert np.isclose(d['S'][0][0], L(1280), atol=1e-4)           # only the first 10 packets counted (IP bytes)
    assert d['H'][0][:7].tolist() == [0, 0, 1, 0, 0, 0, 0]


def test_pure_acks_skipped_but_counted(pipeline):
    r = pipeline({'tls': syn.tls_flow()}, steps='1-6')
    d = FeatureStore(r.ctx).load()
    assert int(d['X_mask'][0].sum()) == 8                         # 14 packets - 6 pure ACKs
    assert np.isclose(d['S'][0][10], 6 / 14, atol=1e-4)           # pure_ack_share
    assert d['X'][0, 0, 4] == 1 and d['X'][0, 0, 8] == 1          # first packet: SYN, tcp_tls


def test_host_context_uses_only_the_past():
    def flows(starts):
        n = len(starts)
        return pd.DataFrame({'client_ip': ['c'] * n, 'start_ts': starts,
                             'server_ip': [f's{i}' for i in range(n)], 'server_port': [443] * n,
                             'client_port': list(range(5000, 5000 + n)), 'proto': [17, 6] * (n // 2) + [17] * (n % 2)})

    P = host_context(flows([0.0, 10.0, 20.0, 100.0]), 60.0)
    assert not P[0].any()                                         # nothing before the first flow
    assert np.allclose(P[1], [L(1), L(1), L(1), L(1 / 60), 1.0])
    assert np.allclose(P[2], [L(2), L(1), L(2), L(2 / 60), 0.5])
    assert not P[3].any()                                         # 40 s..100 s is empty
    # adding flows in the future must not change any earlier row
    P2 = host_context(flows([0.0, 10.0, 20.0, 100.0, 101.0, 102.0]), 60.0)
    assert np.array_equal(P, P2[:4])
    # a flow starting at the same instant is not "past"
    P3 = host_context(flows([0.0, 0.0]), 60.0)
    assert not P3.any()


def test_schema_never_reads_identifiers():
    cfg = load_config()['step6']
    schema = feature_schema(cfg)
    assert schema['shapes'] == {'X': [64, 13], 'B': [16, 4], 'H': [26], 'S': [19], 'P': [5]}
    assert schema['size_basis'] == 'ip_total_length'
    assert not set(PACKET_INPUTS) & (FORBIDDEN_INPUTS - {'flow_idx'})   # flow_idx only groups packets
    for group in 'XBHS':
        for f in schema[group]:
            assert not set(f['inputs']) & FORBIDDEN_INPUTS, f
    for f in schema['P']:                                         # identifiers only ever counted
        if set(f['inputs']) & FORBIDDEN_INPUTS:
            assert f['agg'] == 'distinct_count', f
    assert feature_schema(dict(cfg, skip_pure_ack=False))['shapes']['X'] == [64, 14]
    with pytest.raises(ValueError):
        feature_schema(dict(cfg, handshake_rtt=True))             # rule 1: handshake timing


def test_features_invariant_to_addresses_ports_ttl_and_names(pipeline):
    """Changing IPs, client ports, TTL, capture file name and source must not
    change a single feature value."""
    def capture(c, s, sport, ttl):
        return (syn.tls_flow(c=c, s=s, sport=sport, ttl=ttl)
                + syn.udp_flow(c=c, s=s, sport=sport + 1, dport=443, ttl=ttl, sizes=(300, 900, 40, 1200),
                               dirs=[1, -1, 1, -1], gaps=[0.01, 0.03, 0.2, 0.004]))

    a = pipeline({'one': (capture('192.168.1.10', '93.184.216.34', 40000, 64), 'srca')}, steps='1-6')
    b = pipeline({'other': (capture('10.77.0.9', '8.8.4.4', 51234, 128), 'srcb')}, steps='1-6',
                 overrides=['run_id=b'])
    da, db = FeatureStore(a.ctx).load(), FeatureStore(b.ctx).load()
    assert len(da['flow_id']) == 2
    for k in ('X', 'X_mask', 'B', 'B_mask', 'H', 'S', 'P'):
        assert np.array_equal(da[k], db[k]), k


def test_handshake_phase_and_clock():
    from netjepa_prep.v2.decode import TCP_ACK, TCP_SYN
    flags = np.array([TCP_SYN, TCP_SYN | TCP_ACK, TCP_ACK, TCP_ACK, TCP_ACK])
    payload = np.array([0, 0, 0, 300, 0])
    pure = np.array([False, False, True, False, True])
    hs = handshake_phase(flags, payload, pure, np.zeros(5, bool))
    assert hs.tolist() == [True, True, True, False, False]
    ts = np.array([0.0, 0.2, 0.25, 0.3, 0.4])
    assert timing_clock(ts, hs).tolist() == [0.3, 0.3, 0.3, 0.3, 0.4]
    quic = np.array([True, True, False, False])
    hq = handshake_phase(np.zeros(4, int), np.ones(4), np.zeros(4, bool), quic)
    assert hq.tolist() == [True, True, False, False]
    assert not handshake_phase(np.zeros(3, int), np.ones(3), np.zeros(3, bool), np.zeros(3, bool)).any()
