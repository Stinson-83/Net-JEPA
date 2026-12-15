"""Step 5 — per-flow labels: app / background / uncertain.

First rule that fires wins:
  1. background by rule   infrastructure ports, broadcast/multicast/link-local, ICMP/IGMP
  2. SNI match            TLS / QUIC ClientHello server name vs domains.yaml
  3. DNS match            the flow's server address equals a DNS answer's address, the answer
                          precedes the flow and the flow starts within its TTL (also in real-mixed
                          captures, round 3)
     - later pieces of the same connection (active-timeout splits, or the same 5-tuple with no
       new handshake) take the connection's name (kind sni_conn / dns_conn)
     - a name on the ``uncertain`` list (shared by several apps) -> uncertain
     - a name of another app in a single-app capture (prior mismatch) -> uncertain
  4. ASN support          only adjusts confidence of a name match, never decides alone
  5. address range        unnamed (or unmatched) UDP flows with payload whose SERVER IP is in a
                          class's published range (``main_ranges`` / ``helper_ranges`` in
                          domains.yaml); not in real-mixed captures
  6. dominance fallback   single-app captures: the unnamed flows that carry most bytes. OFF by
                          default: it uses flow time spans relative to the rest of the host's traffic
  7. uncertain            everything else (self-supervised pretraining only)

SNI, DNS names, IPs, ports and ASNs are used here to create labels and are
never passed to Step 6.

domains.yaml is NOT invented by this code: run the discovery report first
(``cli discover``), review it, then fill the file."""
from __future__ import annotations

import bisect
import fnmatch
import ipaddress
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import RunContext
from .step1_inventory import usable_captures

BACKGROUND = 'Background'
LABEL_COLUMNS = ['flow_id', 'capture_id', 'label_group', 'label', 'label_source', 'confidence',
                 'matched_name', 'matched_pattern', 'name_kind', 'asn_org', 'prior_mismatch']


class DomainMatcher:
    """domains.yaml: ``classes: {<class>: {main: [...], helper: [...]}}`` and
    ``background: [...]``. Patterns are shell globs on the lower-cased name;
    ``*.example.com`` also matches ``example.com``. The longest pattern wins."""

    def __init__(self, path: str | Path | None):
        self.rules: list[tuple[str, str, str]] = []          # (pattern, label, role)
        self.nets: list[tuple] = []                          # (network, label, role, range key)
        doc = {}
        if path and Path(path).is_file():
            doc = yaml.safe_load(Path(path).read_text()) or {}
        ranges = {}
        if doc.get('address_ranges'):
            rp = Path(path).parent / doc['address_ranges']
            ranges = yaml.safe_load(rp.read_text()) or {}
        for cls, groups in (doc.get('classes') or {}).items():
            for role in ('main', 'helper'):
                for pat in (groups or {}).get(role) or []:
                    self.rules.append((str(pat).lower(), cls, role))
                for key in (groups or {}).get(f'{role}_ranges') or []:
                    for net in ranges[key]['nets']:
                        self.nets.append((ipaddress.ip_network(net), cls, role, key))
        for pat in doc.get('background') or []:
            self.rules.append((str(pat).lower(), BACKGROUND, 'background'))
        for pat in doc.get('uncertain') or []:
            self.rules.append((str(pat).lower(), None, 'uncertain'))
        self.rules.sort(key=lambda r: -len(r[0]))
        self._cache: dict[str, tuple | None] = {}
        self._ip_cache: dict[str, tuple | None] = {}

    def match_ip(self, ip: str) -> tuple | None:
        if ip not in self._ip_cache:
            hit = None
            try:
                addr = ipaddress.ip_address(ip)
                for net, label, role, key in self.nets:
                    if addr.version == net.version and addr in net:
                        hit = (key, label, role)
                        break
            except ValueError:
                pass
            self._ip_cache[ip] = hit
        return self._ip_cache[ip]

    def __len__(self) -> int:
        return len(self.rules) + len(self.nets)

    def match(self, name: str) -> tuple[str, str, str] | None:
        if name not in self._cache:
            hit = None
            for pat, label, role in self.rules:
                if fnmatch.fnmatchcase(name, pat) or (pat.startswith('*.') and name == pat[2:]):
                    hit = (pat, label, role)
                    break
            self._cache[name] = hit
        return self._cache[name]


def assign_names(flows: pd.DataFrame, meta: pd.DataFrame, cfg: dict) -> tuple[list, list]:
    """Server name per flow from SNI (preferred) or a preceding DNS answer."""
    n = len(flows)
    names, kinds = [''] * n, [''] * n
    slack = cfg['sni_join_slack_s']

    by_key: dict[tuple, list] = defaultdict(list)
    for i, r in enumerate(flows.itertuples(index=False)):
        a, b = (r.client_ip, int(r.client_port)), (r.server_ip, int(r.server_port))
        by_key[(min(a, b), max(a, b), int(r.proto))].append((r.start_ts, r.end_ts, i))

    sni = meta[meta['kind'].isin(['tls_sni', 'quic_sni'])].sort_values('ts')
    for r in sni.itertuples(index=False):
        a, b = (r.src_ip, int(r.src_port)), (r.dst_ip, int(r.dst_port))
        for start, end, i in by_key.get((min(a, b), max(a, b), int(r.proto)), ()):
            if start - slack <= r.ts <= end + slack and not names[i]:
                names[i], kinds[i] = r.name, 'sni'
                break

    dns = meta[(meta['kind'] == 'dns_answer') & (meta['answer_ip'] != '')].sort_values('ts')
    by_ip: dict[str, list] = defaultdict(list)
    cap = cfg['dns_ttl_cap_s']
    for r in dns.itertuples(index=False):
        ttl = cap if r.ttl < 0 else min(float(r.ttl), cap)
        by_ip[r.answer_ip].append((r.ts, r.ts + ttl, r.name, r.dst_ip))
    # DNS join (A1, round 3): the answer's address must equal the flow's server address, the
    # answer must come before the flow starts, and the flow must start within the answer's TTL
    # (capped at dns_ttl_cap_s). The most recent qualifying answer wins.
    same_client = cfg['dns_require_same_client']
    for i, r in enumerate(flows.itertuples(index=False)):
        if names[i] or r.server_ip not in by_ip:
            continue
        answers = by_ip[r.server_ip]
        j = bisect.bisect_right(answers, (r.start_ts, float('inf'), '', '')) - 1
        while j >= 0:
            ts, expiry, name, asked_by = answers[j]
            if ts <= r.start_ts <= expiry and (not same_client or asked_by == r.client_ip):
                names[i], kinds[i] = name, 'dns'
                break
            j -= 1
    if cfg.get('inherit_same_connection', True):
        inherit_same_connection(flows, names, kinds)
    return names, kinds


def inherit_same_connection(flows: pd.DataFrame, names: list, kinds: list) -> None:
    """A flow that is a later piece of the same transport connection takes that connection's
    name (kind '<kind>_conn'). Same connection means: Step 4 split it off an older flow at the
    active timeout (parent_flow_idx), or it has the same 5-tuple as an earlier flow and opens
    with no handshake of its own (TCP: no SYN; no name of its own). This is the connection's own
    handshake, not timing relative to other connections."""
    idx = {int(f): i for i, f in enumerate(flows['flow_idx'])}
    order = np.argsort(flows['start_ts'].to_numpy(), kind='stable')
    last_on_tuple: dict[tuple, int] = {}
    cols = flows[['client_ip', 'client_port', 'server_ip', 'server_port', 'proto', 'parent_flow_idx',
                  'direction_rule']].to_numpy()
    for i in order:
        cip, cport, sip, sport, proto, parent, drule = cols[i]
        key = (cip, int(cport), sip, int(sport), int(proto))
        if not names[i]:
            src = idx.get(int(parent), -1) if int(parent) >= 0 else -1
            if src < 0 and key in last_on_tuple and not (int(proto) == 6 and drule == 'syn'):
                src = last_on_tuple[key]
            if src >= 0 and names[src]:
                names[i], kinds[i] = names[src], kinds[src].replace('_conn', '') + '_conn'
        last_on_tuple[key] = i


class _Asn:
    def __init__(self, path: str | None, log):
        self.reader = None
        if path and Path(path).is_file():
            try:
                import maxminddb
                self.reader = maxminddb.open_database(path)
            except ImportError:
                log.warning('step5: asn_db given but `maxminddb` is not installed — ASN step skipped')
        self._cache: dict[str, str] = {}

    def org(self, ip: str) -> str:
        if self.reader is None:
            return ''
        if ip not in self._cache:
            try:
                rec = self.reader.get(ip) or {}
                self._cache[ip] = str(rec.get('autonomous_system_organization', ''))
            except ValueError:
                self._cache[ip] = ''
        return self._cache[ip]


def _dominance(flows: pd.DataFrame, free: np.ndarray, cfg: dict) -> np.ndarray:
    """Indices of unnamed, unlabelled flows that are the capture's dominant traffic:
    the smallest set of (client, server endpoint) groups that carries
    ``byte_share`` of ALL capture payload bytes, provided those flows together
    span ``duration_share`` of the capture."""
    if not free.any() or not len(flows):
        return np.zeros(0, np.int64)
    nbytes = (flows['bytes_up'] + flows['bytes_down']).to_numpy(np.float64)
    total = nbytes.sum()
    span = flows['end_ts'].max() - flows['start_ts'].min()
    if total <= 0 or span <= 0:
        return np.zeros(0, np.int64)
    f = flows[free].assign(_bytes=nbytes[free], _i=np.flatnonzero(free))
    groups = f.groupby(['client_ip', 'server_ip', 'server_port', 'proto'], sort=False)
    order = groups['_bytes'].sum().sort_values(ascending=False)
    acc, chosen = 0.0, []
    for gkey, b in order.items():
        chosen.append(gkey)
        acc += b
        if acc >= cfg['byte_share'] * total:
            break
    if acc < cfg['byte_share'] * total:
        return np.zeros(0, np.int64)
    sel = pd.concat([groups.get_group(g) for g in chosen])
    covered, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(zip(sel['start_ts'], sel['end_ts'])):
        if cur_e is None or s > cur_e:
            covered += (cur_e - cur_s) if cur_e is not None else 0.0
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    covered += (cur_e - cur_s) if cur_e is not None else 0.0
    if covered < cfg['duration_share'] * span:
        return np.zeros(0, np.int64)
    return sel['_i'].to_numpy(np.int64)


def label_capture(flows: pd.DataFrame, meta: pd.DataFrame, cap: dict, cfg: dict,
                  matcher: DomainMatcher, asn: _Asn | None = None) -> pd.DataFrame:
    n = len(flows)
    group = np.array(['uncertain'] * n, dtype=object)
    label = np.array([None] * n, dtype=object)
    source = np.array([''] * n, dtype=object)
    conf = np.array([''] * n, dtype=object)
    pattern = np.array([''] * n, dtype=object)
    asn_org = np.array([''] * n, dtype=object)
    mismatch = np.zeros(n, bool)
    cap_class = cap['capture_class']
    real_mixed = cap.get('eval_tag') == 'real_mixed'

    # 1. background by rule
    bg_ports = set(cfg['background_ports'])
    nets = [ipaddress.ip_network(x) for x in cfg['background_nets']]
    ip_bg: dict[str, bool] = {}

    def in_bg_net(ip: str) -> bool:
        if ip not in ip_bg:
            try:
                addr = ipaddress.ip_address(ip)
                ip_bg[ip] = any(addr.version == net.version and addr in net for net in nets)
            except ValueError:
                ip_bg[ip] = False
        return ip_bg[ip]

    rule_bg = (flows['server_port'].isin(bg_ports) | flows['client_port'].isin(bg_ports)
               | flows['proto'].isin(cfg['background_protocols'])
               | flows['server_ip'].map(in_bg_net) | flows['client_ip'].map(in_bg_net)).to_numpy()
    group[rule_bg], label[rule_bg], source[rule_bg], conf[rule_bg] = 'background', BACKGROUND, 'port_rule', 'high'

    # 2 + 3. name match
    names, kinds = assign_names(flows, meta, cfg)
    names_a, kinds_a = np.array(names, dtype=object), np.array(kinds, dtype=object)
    scope = cfg['label_scope']
    server_ips = flows['server_ip'].tolist()
    for i in range(n):
        if rule_bg[i] or not names[i]:
            continue
        hit = matcher.match(names[i])
        if hit is None:
            continue
        pat, cls, role = hit
        pattern[i], source[i], conf[i] = pat, kinds[i], 'high'
        if role == 'uncertain':                          # a name several apps share
            source[i], conf[i] = f'{kinds[i]}_shared', 'low'
            continue
        if cls == BACKGROUND or (role == 'helper' and scope == 'main_only'):
            group[i], label[i] = 'background', BACKGROUND
            continue
        if cap_class not in ('unknown', cls) and not cap['mixed_apps']:
            mismatch[i], conf[i] = True, 'low'           # another app's name in a single-app capture
            if cfg.get('prior_mismatch', 'uncertain') == 'uncertain':
                continue                                 # stays uncertain: excluded from fine-tuning
        group[i], label[i] = 'app', cls
        # 4. ASN: confirm or weaken, never decide
        if asn is not None and asn.reader is not None:
            org = asn.org(server_ips[i])
            asn_org[i] = org
            expected = cfg['asn_confirm'].get(cls) or []
            if expected and not any(e.lower() in org.lower() for e in expected):
                conf[i] = 'low'

    # 5. published address ranges (server IP), for flows no name rule decided
    if matcher.nets and not real_mixed:
        # A3 (round 3): UDP flows that carry payload only (the ranges are from Dec 2026)
        udp_data = ((flows['proto'] == 17) & ((flows['bytes_up'] + flows['bytes_down']) > 0)).to_numpy()
        for i in np.flatnonzero((group == 'uncertain') & ~rule_bg & (pattern == '') & udp_data):
            hit = matcher.match_ip(server_ips[i])
            if hit is None:
                continue
            key, cls, role = hit
            pattern[i], source[i], conf[i] = f'range:{key}', 'ip_range', 'medium'
            if role == 'helper' and scope == 'main_only':
                group[i], label[i] = 'background', BACKGROUND
                continue
            if cap_class not in ('unknown', cls) and not cap['mixed_apps']:
                mismatch[i], conf[i] = True, 'low'
                if cfg.get('prior_mismatch', 'uncertain') == 'uncertain':
                    continue
            group[i], label[i] = 'app', cls

    # 6. dominance fallback (off by default)
    dom = cfg['dominance']
    if dom['enabled'] and not cap['mixed_apps'] and cap_class != 'unknown':
        free = (group == 'uncertain') & (names_a == '')
        idx = _dominance(flows, free, dom)
        group[idx], label[idx], source[idx], conf[idx] = 'app', cap_class, 'dominance', 'low'

    return pd.DataFrame({
        'flow_id': flows['flow_id'].to_numpy(), 'capture_id': cap['capture_id'],
        'label_group': group, 'label': label, 'label_source': source, 'confidence': conf,
        'matched_name': names_a, 'matched_pattern': pattern, 'name_kind': kinds_a,
        'asn_org': asn_org, 'prior_mismatch': mismatch,
    })[LABEL_COLUMNS]


def _discovery(labels: pd.DataFrame, flows: pd.DataFrame, caps: pd.DataFrame, top_n: int) -> pd.DataFrame:
    df = labels.merge(flows[['flow_id', 'bytes_up', 'bytes_down']], on='flow_id') \
               .merge(caps[['capture_id', 'capture_class', 'source']], on='capture_id')
    df = df[df['matched_name'] != '']
    df['bytes'] = df['bytes_up'] + df['bytes_down']
    agg = df.groupby(['capture_class', 'matched_name']).agg(
        n_flows=('flow_id', 'size'), bytes=('bytes', 'sum'), n_captures=('capture_id', 'nunique'),
        kinds=('name_kind', lambda s: ','.join(sorted(set(s)))),
        sources=('source', lambda s: ','.join(sorted(set(s)))),
        current_pattern=('matched_pattern', 'first'), current_label=('label', 'first')).reset_index()
    out = []
    for cls, g in agg.groupby('capture_class'):
        g = g.assign(rank_flows=g['n_flows'].rank(ascending=False, method='first').astype(int),
                     rank_bytes=g['bytes'].rank(ascending=False, method='first').astype(int))
        out.append(g[(g['rank_flows'] <= top_n) | (g['rank_bytes'] <= top_n)].sort_values('rank_bytes'))
    return pd.concat(out, ignore_index=True) if out else agg


def run(ctx: RunContext) -> pd.DataFrame:
    cfg, log = ctx.cfg['step5'], ctx.log
    caps = usable_captures(ctx)
    matcher = DomainMatcher(cfg['domains'])
    if not len(matcher):
        log.warning('step5: %s has no patterns — only rule-based background and the dominance '
                    'fallback can label flows. Review reports/step5_sni_dns_discovery.csv, fill '
                    'domains.yaml, then re-run step 5.', cfg['domains'])
    asn = _Asn(cfg.get('asn_db'), log)

    parts, flow_parts = [], []
    for cap in caps.to_dict('records'):
        cid = cap['capture_id']
        flows = pd.read_parquet(ctx.resolve('flows', f'{cid}.parquet'))
        meta = pd.read_parquet(ctx.resolve('handshake_meta', f'{cid}.parquet'))
        parts.append(label_capture(flows, meta, cap, cfg, matcher, asn))
        flow_parts.append(flows)
    labels = pd.concat(parts, ignore_index=True)
    flows = pd.concat(flow_parts, ignore_index=True)
    labels.to_parquet(ctx.path('flow_labels.parquet'), index=False)

    _discovery(labels, flows, caps, cfg['discovery_top_n']).to_csv(
        ctx.report('step5_sni_dns_discovery.csv'), index=False)

    # before/after table: capture-level label -> per-flow outcome
    m = labels.merge(caps[['capture_id', 'capture_class', 'source']], on='capture_id')
    m['outcome'] = np.where(m['label_group'] == 'app', 'app_' + m['confidence'], m['label_group'])
    table = m.pivot_table(index='capture_class', columns='outcome', values='flow_id',
                          aggfunc='count', fill_value=0)
    table.insert(0, 'capture_labelled_flows', table.sum(axis=1))
    table.to_csv(ctx.report('step5_label_report.csv'))
    m.groupby(['capture_class', 'label_group', 'label_source']).size().rename('n_flows') \
        .reset_index().to_csv(ctx.report('step5_label_sources.csv'), index=False)

    # audit sample for hand-checking in Wireshark
    full = labels.merge(flows[['flow_id', 'client_ip', 'client_port', 'server_ip', 'server_port',
                               'proto', 'start_ts', 'end_ts', 'pkts_up', 'pkts_down']], on='flow_id') \
                 .merge(caps[['capture_id', 'path']], on='capture_id')
    labelled = full[full['label_group'] != 'uncertain']
    rng = np.random.RandomState(ctx.cfg['seed'])
    sample = pd.concat([g.iloc[rng.permutation(len(g))[:cfg['audit_per_class']]]
                        for _, g in labelled.groupby('label')]) if len(labelled) else labelled
    sample = sample.assign(audit_correct='')
    sample.to_csv(ctx.report('step5_audit_sample.csv'), index=False)

    log.info('step5: %d flows -> %s', len(labels), json.dumps(labels['label_group'].value_counts().to_dict()))
    return labels


def audit_score(ctx: RunContext, csv_path: str) -> pd.DataFrame:
    """Score a hand-checked audit sample: fill ``audit_correct`` with 1/0 (or
    y/n) in the CSV written by Step 5, then run ``cli audit-score``."""
    df = pd.read_csv(csv_path)
    v = df['audit_correct'].astype(str).str.strip().str.lower()
    df = df[v.isin(['1', '0', 'y', 'n', 'yes', 'no', 'true', 'false'])]
    df['ok'] = v.loc[df.index].isin(['1', 'y', 'yes', 'true'])
    out = df.groupby('label')['ok'].agg(n_checked='size', accuracy='mean').reset_index()
    overall = pd.DataFrame([{'label': 'ALL', 'n_checked': len(df), 'accuracy': df['ok'].mean()}])
    out = pd.concat([out, overall], ignore_index=True)
    out.to_csv(ctx.report('step5_audit_score.csv'), index=False)
    return out
