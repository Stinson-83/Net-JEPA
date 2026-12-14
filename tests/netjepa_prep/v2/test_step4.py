import make_synthetic_pcaps as syn


def flows_of(r, name):
    f = r.read('flows.parquet')
    return f[f['capture_id'] == r.cid(name)].reset_index(drop=True)


def test_tls_single_flow(pipeline):
    r = pipeline({'tls': syn.tls_flow()})
    f = flows_of(r, 'tls')
    assert len(f) == 1
    f = f.iloc[0]
    assert (f.direction_rule, f.end_reason, f.proto_class) == ('syn', 'fin', 'tcp_tls')
    assert (f.client_ip, f.server_ip, f.server_port) == (syn.CLIENT, syn.SERVER, 443)
    assert (f.pkts_up, f.pkts_down) == (7, 7)
    assert f.bytes_down == 2000 and f.n_data_pkts == 8          # 14 packets - 6 pure ACKs
    pk = r.packets(r.cid('tls'))
    assert (pk.loc[pk['src_ip'] == syn.CLIENT, 'dir'] == 1).all()
    assert (pk.loc[pk['src_ip'] == syn.SERVER, 'dir'] == -1).all()
    assert pk['pos_in_flow'].tolist() == list(range(14))


def test_quic_class(pipeline):
    r = pipeline({'quic': syn.quic_flow()})
    assert flows_of(r, 'quic')['proto_class'].tolist() == ['udp_quic']


def test_gtpu_inner_flow(pipeline):
    r = pipeline({'gtpu': syn.gtpu_flow()})
    f = flows_of(r, 'gtpu')
    assert len(f) == 1 and f.iloc[0].client_ip == syn.CLIENT and f.iloc[0].server_port == 443


def test_rst_then_port_reuse(pipeline):
    r = pipeline({'rst': syn.rst_reuse_flow()})
    f = flows_of(r, 'rst')
    assert len(f) == 2
    assert f['end_reason'].tolist() == ['rst', 'capture_end']
    assert f['direction_rule'].tolist() == ['syn', 'syn'] and not f['continuation'].any()


def test_idle_timeout_split(pipeline):
    r = pipeline({'idle': syn.idle_split_flow()})
    f = flows_of(r, 'idle')
    assert len(f) == 2 and f['end_reason'].tolist() == ['idle', 'capture_end']
    assert (f['pkts_up'] + f['pkts_down']).tolist() == [3, 3]
    one = pipeline({'idle2': syn.idle_split_flow(gap=90.0)}, overrides=['step4.idle_timeout_s=120', 'run_id=t2'])
    assert len(flows_of(one, 'idle2')) == 1


def test_private_ephemeral_uses_first_packet(pipeline):
    r = pipeline({'priv': syn.private_udp_flow()})
    f = flows_of(r, 'priv').iloc[0]
    assert f.direction_rule == 'first_pkt'
    assert (f.client_ip, f.client_port) == ('10.0.0.5', 50001)   # sender of the first packet


def test_port_rule_midstream(pipeline):
    r = pipeline({'mid': syn.midstream_port_flow()})
    f = flows_of(r, 'mid').iloc[0]
    assert f.direction_rule == 'port' and f.client_ip == syn.CLIENT and f.server_port == 443
    assert f.proto_class == 'udp_other'


def test_active_timeout_continuation(pipeline):
    r = pipeline({'long': syn.long_udp_flow()})
    f = flows_of(r, 'long')
    assert len(f) == 3
    assert f['end_reason'].tolist() == ['active', 'active', 'capture_end']
    assert f['continuation'].tolist() == [False, True, True]
    assert f['client_ip'].nunique() == 1 and (f['duration_s'] <= 300).all()


def test_flow_audit_written(pipeline):
    r = pipeline({'tls': syn.tls_flow(), 'priv': syn.private_udp_flow()})
    audit = r.ctx.report('step4_flow_audit.csv').read_text()
    assert 'direction_rule' in audit and 'first_pkt' in audit and 'end_reason' in audit


def test_identical_files_are_detected(pipeline):
    r = pipeline({'a': syn.tls_flow(), 'b': syn.tls_flow()}, steps='1')
    m = r.manifest
    assert (m['duplicate_of'] != '').sum() == 1 and m['sha256'].nunique() == 1
