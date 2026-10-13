import make_synthetic_pcaps as syn


def labels_of(r, name):
    lab = r.read('flow_labels.parquet').merge(r.read('flows.parquet'), on=['flow_id', 'capture_id'])
    return lab[lab['capture_id'] == r.cid(name)].reset_index(drop=True)


def test_sni_label(pipeline):
    r = pipeline({'tls': syn.tls_flow()}, steps='1-5')
    lab = labels_of(r, 'tls').iloc[0]
    assert (lab.label_group, lab.label, lab.label_source, lab.confidence) == ('app', 'web_browsing', 'sni', 'high')
    assert lab.matched_name == 'test.example'


def test_quic_sni_label_contradicting_the_capture_prior_is_low_confidence(pipeline):
    r = pipeline({'quic': syn.quic_flow()}, steps='1-5')            # capture prior: web_browsing
    lab = labels_of(r, 'quic').iloc[0]
    assert (lab.label, lab.label_source, lab.confidence, lab.prior_mismatch) == ('video_on_demand', 'sni', 'low', True)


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
    r = pipeline({'dom': big + small}, steps='1-5', class_map={'': 'online_gaming'})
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
