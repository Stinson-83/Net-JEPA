"""Step 4 — bidirectional flow construction.

A flow is all packets sharing a canonical (endpoint, endpoint, protocol) key
between a start and an end event. End events, first one wins:

  idle         no packet for step4.idle_timeout_s
  active       flow older than step4.active_timeout_s; the rest continues as a
               new flow with continuation=True (same client side)
  rst / fin    TCP RST, or FIN from both sides. Trailing packets within
               step4.fin_grace_s still belong to the flow (so teardown ACKs do
               not become artifact flows — cf. Engelen et al. 2021); a new SYN
               ends the grace period immediately
  syn_reuse    a new SYN (different ISN) on a key whose flow never closed
  capture_end  capture stopped while the flow was live

Client side (``direction_rule``): ``syn`` > ``port`` > ``first_pkt``.
Later IP fragments (no ports) are left out of flows (flow_idx = -1).

Output: packets_flow/<capture_id>.parquet (adds flow_idx, dir, pos_in_flow),
flows/<capture_id>.parquet, merged flows.parquet, reports/step4_flow_audit.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RunContext, run_per_capture
from .decode import TCP_ACK, TCP_FIN, TCP_RST, TCP_SYN
from .step1_inventory import usable_captures
from .step3_clean import endpoint_codes

PROTO_CLASSES = ['tcp_tls', 'udp_quic', 'udp_other', 'tcp_other', 'other']
FLOW_COLUMNS = [
    'flow_id', 'flow_idx', 'capture_id', 'source', 'client_ip', 'client_port', 'server_ip',
    'server_port', 'proto', 'proto_class', 'start_ts', 'end_ts', 'duration_s', 'pkts_up',
    'pkts_down', 'bytes_up', 'bytes_down', 'n_data_pkts', 'direction_rule', 'end_reason',
    'continuation', 'parent_flow_idx',
]

# flow-state slots
_FID, _START, _LAST, _CLOSE, _CREASON, _FIN, _SYNSEQ = range(7)


def build_flows(df: pd.DataFrame, cfg: dict, capture_id: str, source: str
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``df``: Step 3 packets of one capture, sorted by ts."""
    n = len(df)
    t_idle, t_active, grace = cfg['idle_timeout_s'], cfg['active_timeout_s'], cfg['fin_grace_s']
    src_a, dst_a = endpoint_codes(df)
    proto_a = df['proto'].to_numpy()
    flags_a = np.where(proto_a == 6, df['tcp_flags'].to_numpy(np.int64), 0)
    plen_a = df['payload_len'].to_numpy(np.int64)
    sport_a, dport_a = df['src_port'].to_numpy(), df['dst_port'].to_numpy()
    skip_a = (df['is_fragment'].to_numpy() & (sport_a == 0) & (dport_a == 0)
              & np.isin(proto_a, (6, 17)))

    src, dst, proto, flags = src_a.tolist(), dst_a.tolist(), proto_a.tolist(), flags_a.tolist()
    ts, seq, skip = df['ts'].tolist(), df['seq'].tolist(), skip_a.tolist()

    fl = np.full(n, -1, np.int64)
    open_flows: dict[tuple, list] = {}
    f_start: list[float] = []
    f_end: list[float] = []
    f_reason: list[str] = []
    f_parent: list[int] = []
    f_first: list[int] = []
    f_key: list[tuple] = []
    f_syn_src: list[int] = []

    for i in range(n):
        if skip[i]:
            continue
        a, b, p, t, fg = src[i], dst[i], proto[i], ts[i], flags[i]
        key = (a, b, p) if a < b else (b, a, p)
        pure_syn = (fg & (TCP_SYN | TCP_ACK)) == TCP_SYN
        f = open_flows.get(key)
        parent = -1
        if f is not None:
            reason = None
            if f[_CLOSE] is not None:
                if pure_syn or t - f[_CLOSE] > grace:
                    reason = f[_CREASON]
            elif t - f[_LAST] > t_idle:
                reason = 'idle'
            elif pure_syn and f[_SYNSEQ] != seq[i]:
                reason = 'syn_reuse'
            elif t - f[_START] >= t_active:
                reason = 'active'
                parent = f[_FID]
            if reason is not None:
                f_end[f[_FID]] = f[_LAST]
                f_reason[f[_FID]] = reason
                f = None
        if f is None:
            fid = len(f_start)
            f = open_flows[key] = [fid, t, t, None, None, 0, seq[i] if pure_syn else None]
            f_start.append(t)
            f_end.append(t)
            f_reason.append('')
            f_parent.append(parent)
            f_first.append(i)
            f_key.append(key)
            f_syn_src.append(-1)
        fid = f[_FID]
        fl[i] = fid
        f[_LAST] = t
        if pure_syn and f_syn_src[fid] < 0:
            f_syn_src[fid] = a
        if fg & TCP_RST:
            if f[_CLOSE] is None:
                f[_CLOSE], f[_CREASON] = t, 'rst'
        elif fg & TCP_FIN:
            f[_FIN] |= 1 if a < b else 2
            if f[_FIN] == 3 and f[_CLOSE] is None:
                f[_CLOSE], f[_CREASON] = t, 'fin'

    cap_end = ts[-1] if n else 0.0
    for f in open_flows.values():
        fid = f[_FID]
        f_end[fid] = f[_LAST]
        if f[_CLOSE] is not None:
            f_reason[fid] = f[_CREASON]
        else:
            f_reason[fid] = 'idle' if cap_end - f[_LAST] > t_idle else 'capture_end'

    nf = len(f_start)
    # ── client side ───────────────────────────────────────────────────────
    known = set(cfg['server_ports'])
    ranges = [tuple(r) for r in cfg['server_port_ranges']]

    def is_server_port(port: int) -> bool:
        return port in known or any(lo <= port <= hi for lo, hi in ranges)

    client = np.zeros(nf, np.int64)
    rule = [''] * nf
    for fid in range(nf):
        lo, hi, p = f_key[fid]
        if f_syn_src[fid] >= 0:
            client[fid], rule[fid] = f_syn_src[fid], 'syn'
        elif f_parent[fid] >= 0:
            client[fid], rule[fid] = client[f_parent[fid]], rule[f_parent[fid]]
        else:
            lo_srv, hi_srv = is_server_port(lo % 65536), is_server_port(hi % 65536)
            if p in (6, 17) and lo_srv != hi_srv:
                client[fid], rule[fid] = (hi if lo_srv else lo), 'port'
            else:
                client[fid], rule[fid] = src[f_first[fid]], 'first_pkt'

    valid = fl >= 0
    direction = np.zeros(n, np.int8)
    direction[valid] = np.where(src_a[valid] == client[fl[valid]], 1, -1)
    up, down = valid & (direction == 1), valid & (direction == -1)

    def count(mask, weights=None):
        w = None if weights is None else weights[mask].astype(np.float64)
        return np.bincount(fl[mask], weights=w, minlength=nf).astype(np.int64)

    seq_eligible = valid & ~df['is_pure_ack'].to_numpy() & ~df['is_keepalive'].to_numpy()

    # ── endpoints and protocol class ──────────────────────────────────────
    first = np.asarray(f_first, np.int64)
    first_is_client = src_a[first] == client if nf else np.zeros(0, bool)
    sip, dip = df['src_ip'].to_numpy(), df['dst_ip'].to_numpy()
    client_ip = np.where(first_is_client, sip[first], dip[first])
    server_ip = np.where(first_is_client, dip[first], sip[first])
    client_port = np.where(first_is_client, sport_a[first], dport_a[first])
    server_port = np.where(first_is_client, dport_a[first], sport_a[first])
    f_proto = proto_a[first]

    has_ch = count(valid & df['is_tls_ch'].to_numpy()) > 0
    quic = np.zeros(nf, bool)
    cand = np.flatnonzero(up & (plen_a > 0))
    if len(cand):
        fids, pos = np.unique(fl[cand], return_index=True)
        quic[fids] = df['is_quic_long'].to_numpy()[cand[pos]]
    pclass = []
    for fid in range(nf):
        if f_proto[fid] == 6:
            pclass.append('tcp_tls' if has_ch[fid] or server_port[fid] == 443 else 'tcp_other')
        elif f_proto[fid] == 17:
            par = f_parent[fid]
            pclass.append('udp_quic' if quic[fid] or (par >= 0 and pclass[par] == 'udp_quic') else 'udp_other')
        else:
            pclass.append('other')

    start, end = np.asarray(f_start), np.asarray(f_end)
    flows = pd.DataFrame({
        'flow_id': [f'{capture_id}_{i:07d}' for i in range(nf)],
        'flow_idx': np.arange(nf), 'capture_id': capture_id, 'source': source,
        'client_ip': client_ip, 'client_port': client_port, 'server_ip': server_ip,
        'server_port': server_port, 'proto': f_proto, 'proto_class': pclass,
        'start_ts': start, 'end_ts': end, 'duration_s': end - start,
        'pkts_up': count(up), 'pkts_down': count(down),
        'bytes_up': count(up, plen_a), 'bytes_down': count(down, plen_a),
        'n_data_pkts': count(seq_eligible), 'direction_rule': rule, 'end_reason': f_reason,
        'continuation': np.asarray(f_parent, np.int64) >= 0 if nf else np.zeros(0, bool),
        'parent_flow_idx': np.asarray(f_parent, np.int64),
    })[FLOW_COLUMNS]

    out = df.copy()
    out['flow_idx'] = fl
    out['dir'] = direction
    out['pos_in_flow'] = out.groupby('flow_idx').cumcount().astype(np.int32)
    return out, flows


def _flows_one(ctx: RunContext, row: dict) -> dict:
    cid = row['capture_id']
    df = pd.read_parquet(ctx.resolve('packets_clean', f'{cid}.parquet'))
    pk, flows = build_flows(df, ctx.cfg['step4'], cid, row['source'])
    pk.to_parquet(ctx.path('packets_flow', f'{cid}.parquet'), index=False, compression='zstd')
    flows.to_parquet(ctx.path('flows', f'{cid}.parquet'), index=False)
    return {'capture_id': cid, 'n_flows': len(flows), 'n_unassigned_packets': int((pk['flow_idx'] < 0).sum())}


def load_flows(ctx: RunContext, capture_ids=None) -> pd.DataFrame:
    if capture_ids is None:
        return pd.read_parquet(ctx.resolve('flows.parquet'))
    return pd.concat([pd.read_parquet(ctx.resolve('flows', f'{c}.parquet')) for c in capture_ids],
                     ignore_index=True)


def run(ctx: RunContext) -> pd.DataFrame:
    caps = usable_captures(ctx)
    res = pd.DataFrame(run_per_capture(_flows_one, ctx, caps.to_dict('records')))
    flows = load_flows(ctx, caps['capture_id'])
    flows.to_parquet(ctx.path('flows.parquet'), index=False)

    f = flows.merge(caps[['capture_id', 'capture_class']], on='capture_id')
    parts = []
    for col in ('direction_rule', 'end_reason', 'proto_class'):
        for by in ('source', 'capture_class'):
            g = f.groupby([by, col]).size().rename('n_flows').reset_index()
            g['share'] = g['n_flows'] / g.groupby(by)['n_flows'].transform('sum')
            g.insert(0, 'attribute', col)
            g.insert(1, 'group_by', by)
            parts.append(g.rename(columns={by: 'group', col: 'value'}))
    pd.concat(parts, ignore_index=True).to_csv(ctx.report('step4_flow_audit.csv'), index=False)
    ctx.log.info('step4: %d flows from %d captures (%d packets left unassigned)',
                 len(flows), len(caps), int(res['n_unassigned_packets'].sum()))
    return flows
