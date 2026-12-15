import numpy as np

import make_synthetic_pcaps as syn


def test_retransmission_and_out_of_order(pipeline):
    r = pipeline({'retx': syn.retx_ooo_flow()}, steps='1-3')
    pk = r.packets(r.cid('retx'), 'packets_clean')
    srv = pk[(pk['src_ip'] == syn.SERVER) & (pk['payload_len'] == 1000)].reset_index(drop=True)
    assert srv['is_ooo'].tolist() == [False, False, True, False]
    assert srv['is_retx'].tolist() == [False, False, False, True]
    assert not pk.loc[pk['src_ip'] == syn.CLIENT, ['is_retx', 'is_ooo']].any().any()


def test_pure_acks(pipeline):
    r = pipeline({'tls': syn.tls_flow()}, steps='1-3')
    pk = r.packets(r.cid('tls'), 'packets_clean')
    # handshake ACK, 3 data ACKs, 2 teardown ACKs; SYN / FIN packets are not pure ACKs
    assert int(pk['is_pure_ack'].sum()) == 6
    assert not pk.loc[(pk['tcp_flags'] & 0x03) > 0, 'is_pure_ack'].any()
    assert not pk[['is_retx', 'is_ooo', 'is_keepalive', 'is_offload_split']].any().any()


def test_offload_split(pipeline):
    r = pipeline({'offload': syn.offload_flow()}, steps='1-3')
    pk = r.packets(r.cid('offload'), 'packets_clean')
    parts = pk[pk['is_offload_split']]
    assert len(parts) == 14                                   # ceil(20000 / 1460)
    assert parts['payload_len'].tolist() == [1460] * 13 + [20000 - 13 * 1460]
    assert parts['ts'].nunique() == 1 and parts['sub_idx'].tolist() == list(range(14))
    assert (parts['seq'].diff().dropna() == 1460).all()
    assert pk['payload_len'].max() <= 1460
    assert int(parts['payload_len'].sum()) == 20000
    # PSH only on the last piece
    assert ((parts['tcp_flags'] & 0x08) > 0).tolist() == [False] * 13 + [True]


def test_offload_cap_mode(pipeline):
    r = pipeline({'offload': syn.offload_flow()}, steps='1-3', overrides=['step3.offload_mode=cap'])
    pk = r.packets(r.cid('offload'), 'packets_clean')
    assert int(pk['is_offload_split'].sum()) == 1 and pk['payload_len'].max() == 1460


def test_exact_duplicate_dropped_once(pipeline):
    r = pipeline({'dup': syn.duplicate_flow(), 'tls': syn.tls_flow()}, steps='1-3')
    dup, ref = r.packets(r.cid('dup'), 'packets_clean'), r.packets(r.cid('tls'), 'packets_clean')
    assert len(r.packets(r.cid('dup'), 'packets')) == len(ref) + 1
    assert len(dup) == len(ref)
    rep = r.ctx.report('step3_cleaning.csv').read_text()
    assert 'duplicates_dropped' in rep


def test_keepalive(pipeline):
    t = syn.Tcp().handshake().send('c', b'\x01' * 100).send('s', b'\x02' * 100)
    t._emit(syn.CLIENT, 'A', seq=t.seq[syn.CLIENT] - 1, dt=30.0)      # keepalive probe
    t.ack('s')
    r = pipeline({'ka': t.pkts}, steps='1-3')
    pk = r.packets(r.cid('ka'), 'packets_clean')
    assert pk['is_keepalive'].tolist() == [False] * 5 + [True, False]
    assert not pk.loc[pk['is_keepalive'], 'is_pure_ack'].any()


def _vpn_mode_flow():
    """PCAPdroid VPN-mode capture: raw IP, SYN announces MSS 9960, a 9960-byte super-segment."""
    t = syn.Tcp(wrap=lambda ip: ip, mss=9960).handshake()
    t.send('c', b'\x10' * 100).ack('s')
    t.send('s', b'\x20' * 9960)
    return t.ack('c').pkts


def test_vpn_mode_super_segments_are_resegmented_at_path_mss(pipeline):
    r = pipeline({'vpn': _vpn_mode_flow()}, steps='1-3')
    pk = r.packets(r.cid('vpn'), 'packets_clean')
    parts = pk[pk['is_offload_split']].sort_values('sub_idx')
    assert len(parts) == 7                                    # ceil(9960 / 1460)
    assert parts['payload_len'].tolist() == [1460] * 6 + [9960 - 6 * 1460]
    assert parts['ts'].nunique() == 1                         # pieces keep the original timestamp
    assert pk['payload_len'].max() <= 1460


def test_vpn_mode_cap_can_be_switched_off(pipeline):
    r = pipeline({'vpn': _vpn_mode_flow()}, steps='1-3',
                 overrides=['step3.max_mss_v4=null', 'step3.max_mss_v6=null'])
    pk = r.packets(r.cid('vpn'), 'packets_clean')
    assert not pk['is_offload_split'].any() and pk['payload_len'].max() == 9960


def test_timestamp_quantum_floors_every_packet(pipeline):
    pkts = syn.udp_flow(sizes=(100, 200, 300, 400), gaps=[0.0102, 0.0003, 0.0151, 0.0049])
    r = pipeline({'q': pkts}, steps='1-3', overrides=['step3.ts_quantum_s=0.01'])
    ts = r.packets(r.cid('q'), 'packets_clean')['ts'].to_numpy()
    k = ts / 0.01
    assert np.allclose(k, np.round(k)) and len(set(np.round(k))) == 3     # 2nd and 3rd share a tick


def test_timestamp_quantum_keeps_microsecond_pcaps_exact(pipeline, tmp_path):
    """A 1 us quantum must reproduce a us pcap's stored times exactly at any epoch offset
    (float error of epoch seconds must not move a packet to a neighbouring tick)."""
    from scapy.utils import RawPcapReader
    for t0, name in ((1700000000.123456, 'a'), (1700000000.553456, 'b'), (1600000123.999999, 'c')):
        pk = syn.udp_flow(sizes=(100, 200, 300, 400, 500), gaps=[0.000123, 0.0000004, 0.0102, 0.0003, 0.7], t0=t0)
        r = pipeline({name: pk}, steps='1-3', overrides=['step3.ts_quantum_s=1e-6'])
        ts = r.packets(r.cid(name), 'packets_clean')['ts'].to_numpy()
        stored = [m.sec * 10**6 + m.usec for _, m in RawPcapReader(str(tmp_path / 'raw' / 'srca' / f'{name}.pcap'))]
        assert np.array_equal(np.round(np.diff(ts) * 1e6), np.diff(stored))
