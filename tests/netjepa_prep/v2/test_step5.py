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


def _unit_label(cap_extra=None, names=(), domains=None, tmp_path=None):
    """label_capture on hand-built flows: flow i goes to server 10.0.0.i, or to the IPs below."""
    import yaml
    from netjepa_prep.v2.config import load_config
    from netjepa_prep.v2.step5_label import DomainMatcher, label_capture
    ips = ['52.113.1.1', '128.116.5.9', '93.184.216.34', '93.184.216.35']
    flows = pd.DataFrame({'flow_id': [f'f{i}' for i in range(4)], 'client_ip': '192.168.1.10',
                          'client_port': [50000 + i for i in range(4)], 'server_ip': ips,
                          'server_port': 443, 'proto': 17, 'start_ts': [10.0, 11.0, 12.0, 13.0],
                          'end_ts': [20.0, 21.0, 22.0, 23.0], 'bytes_up': 100, 'bytes_down': 1000})
    meta = pd.DataFrame([{'kind': 'quic_sni', 'ts': 12.0, 'src_ip': '192.168.1.10', 'src_port': 50002,
                          'dst_ip': ips[2], 'dst_port': 443, 'proto': 17, 'name': n, 'answer_ip': '', 'ttl': -1}
                         for n in names[:1]] +
                        [{'kind': 'dns_answer', 'ts': 5.0, 'src_ip': '8.8.8.8', 'src_port': 53,
                          'dst_ip': '192.168.1.10', 'dst_port': 5000, 'proto': 17, 'name': n,
                          'answer_ip': ips[3], 'ttl': 300} for n in names[1:2]])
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
    assert g['f3'][0] == 'uncertain'                                    # DNS-only name: not used
    assert g['f0'][0] == 'uncertain' and g['f1'][0] == 'uncertain'      # no address ranges
