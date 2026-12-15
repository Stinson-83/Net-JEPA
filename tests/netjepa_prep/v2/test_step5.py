import pandas as pd
import make_synthetic_pcaps as syn


def labels_of(r, name):
    lab = r.read('flow_labels.parquet').merge(r.read('flows.parquet'), on=['flow_id', 'capture_id'])
    return lab[lab['capture_id'] == r.cid(name)].reset_index(drop=True)


def test_sni_label(pipeline):
    r = pipeline({'tls': syn.tls_flow()}, steps='1-5')
    lab = labels_of(r, 'tls').iloc[0]
    assert (lab.label_group, lab.label, lab.label_source, lab.confidence) == ('app', 'web_browsing', 'sni', 'high')
    assert lab.matched_name == 'test.example'


def test_quic_sni_label_contradicting_the_capture_prior_is_uncertain(pipeline):
    r = pipeline({'quic': syn.quic_flow()}, steps='1-5')            # capture prior: web_browsing
    lab = labels_of(r, 'quic').iloc[0]
    assert (lab.label_group, lab.label_source, lab.confidence, lab.prior_mismatch) == ('uncertain', 'sni', 'low', True)


def test_prior_mismatch_keep_option(pipeline):
    r = pipeline({'quic2': syn.quic_flow()}, steps='1-5', overrides=['step5.prior_mismatch=keep'])
    lab = labels_of(r, 'quic2').iloc[0]
    assert (lab.label, lab.confidence, lab.prior_mismatch) == ('video_on_demand', 'low', True)


def test_dns_label_and_background_port(pipeline):
    r = pipeline({'dns': syn.dns_then_flow()}, steps='1-5', class_map={'': 'video_on_demand'})
    lab = labels_of(r, 'dns')
    dns = lab[lab['server_port'] == 53].iloc[0]
    assert (dns.label_group, dns.label, dns.label_source) == ('background', 'Background', 'port_rule')
    media = lab[lab['server_ip'] == '203.0.113.9'].iloc[0]
    assert (media.label_group, media.label, media.label_source, media.confidence) == \
        ('app', 'video_on_demand', 'dns', 'high')
    assert media.matched_name == 'media.app.example'


def test_dns_answer_is_not_used_for_earlier_flows(pipeline):
    pkts = syn.dns_then_flow()
    early = syn.udp_flow(s='203.0.113.9', sport=52000, dport=40000, t0=2900.0, sizes=(500,) * 4)
    r = pipeline({'dns': pkts + early}, steps='1-5', class_map={'': 'video_on_demand'},
                 overrides=['step5.dominance.enabled=false'])
    lab = labels_of(r, 'dns')
    assert lab.loc[lab['client_port'] == 52000, 'label_group'].tolist() == ['uncertain']
    assert lab.loc[lab['client_port'] == 51000, 'label_group'].tolist() == ['app']


def test_mdns_is_background(pipeline):
    r = pipeline({'mdns': syn.mdns_packets()}, steps='1-5')
    lab = labels_of(r, 'mdns')
    assert lab['label'].tolist() == ['Background'] and lab['label_source'].tolist() == ['port_rule']


def test_label_scope(pipeline):
    caps = {'helper': syn.tls_flow(sni='stats.test.example')}
    main_only = pipeline(caps, steps='1-5')
    assert labels_of(main_only, 'helper')['label'].tolist() == ['Background']
    app_all = pipeline(caps, steps='1-5', overrides=['step5.label_scope=app_all', 'run_id=all'])
    assert labels_of(app_all, 'helper')['label'].tolist() == ['web_browsing']


def test_background_domain(pipeline):
    r = pipeline({'tel': syn.tls_flow(sni='a.telemetry.example')}, steps='1-5')
    lab = labels_of(r, 'tel').iloc[0]
    assert (lab.label_group, lab.label_source) == ('background', 'sni')


def test_dominance_fallback_and_uncertain(pipeline):
    big = syn.udp_flow(sport=50010, dport=40010, sizes=(1200,) * 60, dirs=[-1, 1] * 30, gaps=[1.0] * 60)
    small = syn.udp_flow(sport=50011, dport=40011, sizes=(50,) * 4, t0=2010.0)
    r = pipeline({'dom': big + small}, steps='1-5', class_map={'': 'online_gaming'},
                 overrides=['step5.dominance.enabled=true'])
    lab = labels_of(r, 'dom').sort_values('client_port')
    assert lab['label_group'].tolist() == ['app', 'uncertain']
    assert lab.iloc[0][['label', 'label_source', 'confidence']].tolist() == ['online_gaming', 'dominance', 'low']


def test_empty_domains_and_reports(pipeline):
    r = pipeline({'tls': syn.tls_flow()}, steps='1-5', domains={},
                 overrides=['step5.dominance.enabled=false'])
    lab = labels_of(r, 'tls').iloc[0]
    assert lab.label_group == 'uncertain' and lab.matched_name == 'test.example'
    disc = r.ctx.report('step5_sni_dns_discovery.csv').read_text()
    assert 'test.example' in disc and 'web_browsing' in disc
    assert r.ctx.report('step5_audit_sample.csv').is_file()
    assert r.ctx.report('step5_label_report.csv').is_file()


def _unit_label(cap_extra=None, names=(), domains=None, tmp_path=None, extra_flows=None, meta_extra=()):
    """label_capture on hand-built flows: flow i goes to server 10.0.0.i, or to the IPs below."""
    import yaml
    from netjepa_prep.v2.config import load_config
    from netjepa_prep.v2.step5_label import DomainMatcher, label_capture
    ips = ['52.113.1.1', '128.116.5.9', '93.184.216.34', '93.184.216.35']
    flows = pd.DataFrame({'flow_id': [f'f{i}' for i in range(4)], 'client_ip': '192.168.1.10',
                          'client_port': [50000 + i for i in range(4)], 'server_ip': ips,
                          'server_port': 443, 'proto': 17, 'start_ts': [10.0, 11.0, 12.0, 13.0],
                          'end_ts': [20.0, 21.0, 22.0, 23.0], 'bytes_up': 100, 'bytes_down': 1000,
                          'flow_idx': range(4), 'parent_flow_idx': -1, 'direction_rule': 'port'})
    if extra_flows is not None:
        flows = pd.concat([flows, extra_flows], ignore_index=True)
    meta = pd.DataFrame([{'kind': 'quic_sni', 'ts': 12.0, 'src_ip': '192.168.1.10', 'src_port': 50002,
                          'dst_ip': ips[2], 'dst_port': 443, 'proto': 17, 'name': n, 'answer_ip': '', 'ttl': -1}
                         for n in names[:1]] +
                        [{'kind': 'dns_answer', 'ts': 5.0, 'src_ip': '8.8.8.8', 'src_port': 53,
                          'dst_ip': '192.168.1.10', 'dst_port': 5000, 'proto': 17, 'name': n,
                          'answer_ip': ips[3], 'ttl': 300} for n in names[1:2]] + list(meta_extra),
                        columns=['kind', 'ts', 'src_ip', 'src_port', 'dst_ip', 'dst_port', 'proto', 'name',
                                 'answer_ip', 'ttl'])
    (tmp_path / 'ranges.yaml').write_text(yaml.safe_dump(
        {'teams': {'nets': ['52.112.0.0/14']}, 'roblox': {'nets': ['128.116.0.0/17']}}))
    (tmp_path / 'domains.yaml').write_text(yaml.safe_dump(domains))
    cap = {'capture_id': 'c', 'capture_class': 'video_conferencing', 'mixed_apps': False, 'eval_tag': ''}
    cap.update(cap_extra or {})
    cfg = load_config()['step5']
    return label_capture(flows, meta, cap, cfg, DomainMatcher(tmp_path / 'domains.yaml'))


DOM_RANGES = {'address_ranges': 'ranges.yaml', 'uncertain': ['*.shared.example'],
              'classes': {'video_conferencing': {'main': ['call.example'], 'main_ranges': ['teams']},
                          'metaverse': {'main_ranges': ['roblox']},
                          'audio_streaming': {'main': ['*.music.example']}}}


def test_address_ranges_shared_names_and_mismatch(tmp_path):
    lab = _unit_label(names=('x.shared.example', 'a.music.example'), domains=DOM_RANGES, tmp_path=tmp_path)
    g = dict(zip(lab.flow_id, zip(lab.label_group, lab.label, lab.label_source)))
    assert g['f0'] == ('app', 'video_conferencing', 'ip_range')          # Teams media range, no name
    assert g['f1'][0] == 'uncertain' and lab.prior_mismatch.iloc[1]     # Roblox range in a Teams capture
    assert g['f2'] == ('uncertain', None, 'sni_shared')                 # shared name
    assert g['f3'][0] == 'uncertain' and lab.prior_mismatch.iloc[3]     # another app's name


def test_real_mixed_capture_uses_only_its_own_sni(tmp_path):
    lab = _unit_label({'mixed_apps': True, 'eval_tag': 'real_mixed'},
                      names=('call.example', 'a.music.example'), domains=DOM_RANGES, tmp_path=tmp_path)
    g = dict(zip(lab.flow_id, zip(lab.label_group, lab.label)))
    assert g['f2'] == ('app', 'video_conferencing')                     # its own SNI
    assert g['f3'] == ('app', 'audio_streaming')                        # its own DNS join (A6)
    assert g['f0'][0] == 'uncertain' and g['f1'][0] == 'uncertain'      # no address ranges


def _flow(fid, ip, start, proto=17, up=100, parent=-1, drule='port', port=50100):
    return pd.DataFrame([{'flow_id': fid, 'client_ip': '192.168.1.10', 'client_port': port, 'server_ip': ip,
                          'server_port': 443, 'proto': proto, 'start_ts': start, 'end_ts': start + 5,
                          'bytes_up': up, 'bytes_down': 0, 'flow_idx': int(fid[1:]), 'parent_flow_idx': parent,
                          'direction_rule': drule}])


def test_ranges_only_for_udp_flows_with_payload(tmp_path):
    extra = pd.concat([_flow('f10', '52.113.9.9', 30.0, proto=17, up=0, port=50110),
                       _flow('f11', '52.113.9.9', 31.0, proto=6, port=50111)])
    lab = _unit_label(domains=DOM_RANGES, tmp_path=tmp_path, extra_flows=extra).set_index('flow_id')
    assert lab.loc['f0', 'label_source'] == 'ip_range'
    assert lab.loc['f10', 'label_group'] == 'uncertain' and lab.loc['f11', 'label_group'] == 'uncertain'


def test_dns_join_needs_answer_before_flow_and_within_ttl(tmp_path):
    def ans(ip, ts, ttl):
        return {'kind': 'dns_answer', 'ts': ts, 'src_ip': '8.8.8.8', 'src_port': 53, 'dst_ip': '192.168.1.10',
                'dst_port': 5000, 'proto': 17, 'name': 'a.music.example', 'answer_ip': ip, 'ttl': ttl}
    extra = pd.concat([_flow('f20', '203.0.113.20', 100.0, port=50120),     # answer after the flow starts
                       _flow('f21', '203.0.113.21', 100.0, port=50121),     # TTL expired
                       _flow('f22', '203.0.113.22', 100.0, port=50122)])    # valid
    meta = [ans('203.0.113.20', 100.5, 300), ans('203.0.113.21', 10.0, 60), ans('203.0.113.22', 90.0, 60)]
    dom = dict(DOM_RANGES, classes=dict(DOM_RANGES['classes']))
    lab = _unit_label({'capture_class': 'audio_streaming'}, domains=dom, tmp_path=tmp_path,
                      extra_flows=extra, meta_extra=meta).set_index('flow_id')
    assert lab.loc['f20', 'label_group'] == 'uncertain' and lab.loc['f21', 'label_group'] == 'uncertain'
    assert (lab.loc['f22', 'label'], lab.loc['f22', 'label_source']) == ('audio_streaming', 'dns')


def test_later_pieces_of_a_connection_inherit_its_name(tmp_path):
    from netjepa_prep.v2.step5_label import inherit_same_connection
    fl = pd.concat([_flow('f0', '1.1.1.1', 0.0, proto=6, drule='syn'),
                    _flow('f1', '1.1.1.1', 300.0, proto=6, parent=0),            # active-timeout split
                    _flow('f2', '1.1.1.1', 700.0, proto=6),                      # idle split, no SYN
                    _flow('f3', '1.1.1.1', 900.0, proto=6, drule='syn'),         # new connection
                    _flow('f4', '2.2.2.2', 0.0, port=50200),
                    _flow('f5', '2.2.2.2', 200.0, port=50200)], ignore_index=True)   # UDP, same 5-tuple
    names, kinds = ['x.example', '', '', '', 'q.example', ''], ['sni', '', '', '', 'sni', '']
    inherit_same_connection(fl, names, kinds)
    assert names == ['x.example', 'x.example', 'x.example', '', 'q.example', 'q.example']
    assert kinds[1] == kinds[2] == 'sni_conn'
