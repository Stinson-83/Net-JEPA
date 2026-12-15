import numpy as np
import pytest

import make_synthetic_pcaps as syn
from netjepa_prep.v2 import handshake as hs
from netjepa_prep.v2.pcapio import read_packets


def test_tls_packets_and_sni(pipeline):
    r = pipeline({'tls': syn.tls_flow()}, steps='1-2')
    pk = r.packets(r.cid('tls'), 'packets')
    assert len(pk) == 14
    assert set(pk['src_ip']) == {syn.CLIENT, syn.SERVER}
    ch = pk[pk['is_tls_ch']]
    assert len(ch) == 1 and ch['payload_len'].iloc[0] > 0
    assert pk['payload_len'].tolist().count(1000) == 2
    assert pk.loc[pk['tcp_flags'] == 0x02, 'mss_option'].iloc[0] == 1460
    assert pk['ts'].is_monotonic_increasing
    meta = r.read('handshake_meta.parquet')
    assert meta[['kind', 'name']].values.tolist() == [['tls_sni', 'test.example']]


def test_sni_across_two_segments(pipeline):
    r = pipeline({'split': syn.tls_flow_split_hello()}, steps='1-2')
    assert r.read('handshake_meta.parquet')['name'].tolist() == ['split.example']


def test_gtpu_decapsulation(pipeline):
    r = pipeline({'gtpu': syn.gtpu_flow(), 'gtpu_seq': syn.gtpu_flow(with_seq=True)}, steps='1-2')
    for name in ('gtpu', 'gtpu_seq'):
        pk = r.packets(r.cid(name), 'packets')
        assert set(pk['tunnel_type']) == {'gtpu'}
        assert set(pk['teid']) == {0x1234}
        assert set(pk['src_ip']) == {syn.CLIENT, syn.SERVER}          # inner addresses
        assert set(pk['proto']) == {6}
        assert {443} < set(pk['src_port']) | set(pk['dst_port'])


def test_vlan(pipeline):
    r = pipeline({'vlan': syn.vlan_flow()}, steps='1-2')
    pk = r.packets(r.cid('vlan'), 'packets')
    assert set(pk['vlan_id']) == {7} and set(pk['proto']) == {6} and len(pk) == 9


def test_raw_ip_linktype(pipeline):
    pkts = syn.udp_flow(eth=False)
    r = pipeline({'raw': pkts}, steps='1-2', linktypes={'raw': 101})
    pk = r.packets(r.cid('raw'), 'packets')
    assert pk['payload_len'].tolist() == [100, 200, 300] and set(pk['proto']) == {17}


def test_dns_answers(pipeline):
    r = pipeline({'dns': syn.dns_then_flow()}, steps='1-2')
    meta = r.read('handshake_meta.parquet')
    a = meta[meta['answer_ip'] != '']
    assert a[['kind', 'name', 'answer_ip', 'ttl']].values.tolist() == [['dns_answer', 'media.app.example', '203.0.113.9', 60]]
    assert 'edge.cdn.example' in meta['cname'].tolist()


def test_pcapng_reader(tmp_path):
    from scapy.all import wrpcapng
    pkts = syn.tls_flow()
    p = tmp_path / 'a.pcapng'
    wrpcapng(str(p), pkts)
    got = list(read_packets(p))
    assert len(got) == len(pkts)
    assert got[0][2] == 1
    assert [g[1] for g in got] == [bytes(x) for x in pkts]
    assert np.allclose([g[0] for g in got], [float(x.time) for x in pkts], atol=1e-5)


def test_quic_initial_keys_rfc9001():
    key, iv, hp = hs.quic_client_initial_keys(bytes.fromhex('8394c8f03e515708'), 1)
    assert key.hex() == '1f369613dd76d5467730efcbe3b1a22d'
    assert iv.hex() == 'fa044b2f42a3fd3b46fb255c'
    assert hp.hex() == '9f50449e04a0e810283a1e9933adedd2'


def test_quic_sni(pipeline):
    pytest.importorskip('cryptography')
    r = pipeline({'quic': syn.quic_flow()}, steps='1-2')
    meta = r.read('handshake_meta.parquet')
    assert meta[['kind', 'name']].values.tolist() == [['quic_sni', 'quic.example']]
    pk = r.packets(r.cid('quic'), 'packets')
    assert pk['is_quic_long'].tolist() == [True, True, False, False]


def test_quic_sni_across_two_initials():
    pytest.importorskip('cryptography')
    hello = syn.client_hello('two.example', pad=900)
    ex = hs.QuicSniExtractor()
    # second half first: CRYPTO frames may arrive out of order
    assert ex.feed('k', syn.quic_client_initial('', crypto=hello[500:], offset=500)) is None
    assert ex.feed('k', syn.quic_client_initial('', crypto=hello[:500], offset=0)) == 'two.example'


def test_tls_sni_with_duplicated_out_of_order_and_multi_record_hello():
    hello = syn.client_hello('multi.example', pad=2000)
    rec = syn.tls_record(hello[:700]) + syn.tls_record(hello[700:])        # 2 handshake records
    a, b, c = rec[:600], rec[600:1400], rec[1400:]
    ex = hs.TlsSniExtractor()
    seq = 1000
    assert ex.feed('k', seq, a, True) is None
    assert ex.feed('k', seq, a, True) is None                               # VLC duplicate
    assert ex.feed('k', seq + 1400, c, False) is None                       # out of order
    assert ex.feed('k', seq + 600, b, False) == 'multi.example'


def test_quic_duplicate_initials_do_not_use_up_the_packet_budget():
    pytest.importorskip('cryptography')
    hello = syn.client_hello('dup.example', pad=900)
    first = syn.quic_client_initial('', crypto=hello[:500], offset=0)
    ex = hs.QuicSniExtractor(max_packets=2)
    for _ in range(4):
        assert ex.feed('k', first) is None
    assert ex.feed('k', syn.quic_client_initial('', crypto=hello[500:], offset=500)) == 'dup.example'
