"""Step 6 — decision-time feature extraction.

Definitions
-----------
sequence packet   a packet eligible for the packet sequence: every packet that
                  is not a pure ACK and not a keepalive (step6.skip_pure_ack).
observation window  all packets of the flow up to and including its N-th
                  sequence packet (N = step6.n_packets), or the whole flow if it
                  has fewer. ``t_obs`` is the timestamp of the window's last
                  packet. NOTHING after t_obs is used for X, B, H or S.
host context P    computed from flows of the same capture that the flow's
                  client opened in [start_ts - W, start_ts): strictly the past.

Each flow yields  X [N, 13|14] + X_mask,  B [K, 4] + B_mask,  H [2*(size bins +
IAT bins)],  S [19],  P [5]. All values are stored after their fixed transforms
(below) and BEFORE standardisation, which Step 7 fits on the finetune pool only.
``feature_schema`` lists every feature with its formula.

size              every packet size is the IP total length (``ip_len``: IP header +
                  L4 header + payload). Link-layer headers and Ethernet minimum-
                  frame padding never reach a feature (step6.size_basis).
handshake phase   TCP: SYN / SYN-ACK packets and the pure ACKs before the first
                  payload packet; QUIC: the long-header packets at the head of the
                  flow. These packets keep their size and direction, but all their
                  timestamps are collapsed onto the first packet after the
                  handshake, so no gap, duration or rate depends on handshake timing.

Never features (CLAUDE.md rule 1): IP addresses, ports, SNI, DNS names, ASN,
TTL, capture_id, source, flow_id, retransmission / reordering flags,
handshake timing, time since capture start (no P_valid)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import RunContext, run_per_capture
from .decode import TCP_FIN, TCP_PSH, TCP_RST, TCP_SYN
from .step1_inventory import usable_captures
from .step4_flows import PROTO_CLASSES

# Columns of the packet / flow tables that must never be read as feature values.
FORBIDDEN_INPUTS = {'src_ip', 'dst_ip', 'client_ip', 'server_ip', 'src_port', 'dst_port',
                    'client_port', 'server_port', 'ttl', 'ip_id', 'teid', 'vlan_id', 'capture_id',
                    'source', 'flow_id', 'flow_idx', 'matched_name', 'asn_org', 'seq', 'ack',
                    'tcp_ts_val', 'tcp_ts_ecr', 'pkt_hash', 'pkt_idx', 'is_retx', 'is_ooo'}
# Packet columns Step 6 is allowed to load.
PACKET_INPUTS = ['flow_idx', 'pos_in_flow', 'ts', 'dir', 'ip_len', 'payload_len', 'tcp_flags', 'proto',
                 'is_pure_ack', 'is_keepalive', 'is_quic_long']
SIZE_BASIS = 'ip_total_length'


def _f(group, name, unit, formula, inputs, agg='value'):
    return {'group': group, 'name': name, 'unit': unit, 'formula': formula,
            'inputs': inputs, 'agg': agg, 'source_step': 6}


def feature_schema(cfg: dict) -> dict:
    """Name, index, unit, formula and source columns of every feature."""
    sn = cfg['size_norm']
    x = [
        _f('X', 'size', 'fraction', f'min(ip_len, {sn}) / {sn}', ['ip_len']),
        _f('X', 'dir', 'sign', '+1 client->server, -1 server->client', ['dir']),
        _f('X', 'iat', 'log-ms', 'log1p(ms since previous sequence packet) / 10; 0 inside the handshake phase', ['ts']),
        _f('X', 'first', 'bool', '1 for the first sequence packet (iat = 0)', ['pos_in_flow']),
        _f('X', 'syn', 'bool', 'TCP SYN flag', ['tcp_flags']),
        _f('X', 'fin', 'bool', 'TCP FIN flag', ['tcp_flags']),
        _f('X', 'rst', 'bool', 'TCP RST flag', ['tcp_flags']),
        _f('X', 'psh', 'bool', 'TCP PSH flag', ['tcp_flags']),
    ] + [_f('X', f'proto_{c}', 'bool', f'flow proto_class == {c}', ['proto_class']) for c in PROTO_CLASSES]
    if not cfg['skip_pure_ack']:
        x.append(_f('X', 'is_pure_ack', 'bool', 'Step 3 pure-ACK flag', ['is_pure_ack']))
    b = [
        _f('B', 'signed_log_bytes', 'log-bytes', 'dir * log1p(IP bytes of the burst\'s data packets)', ['dir', 'ip_len', 'payload_len'], 'sum'),
        _f('B', 'log_packets', 'log-count', 'log1p(packets in burst)', ['dir'], 'count'),
        _f('B', 'log_duration_ms', 'log-ms', 'log1p(last - first packet of burst, ms)', ['ts']),
        _f('B', 'log_gap_next_ms', 'log-ms',
           'log1p(start of next burst - end of this burst, ms); 0 for the last burst in the window', ['ts']),
    ]
    sb, ib = cfg['size_bins'], cfg['iat_bins_ms']
    h = []
    for d in ('up', 'down'):
        for i in range(len(sb) - 1):
            h.append(_f('H', f'size_{d}_{sb[i]}_{sb[i + 1] - 1}', 'fraction',
                        f'share of {d} sequence packets with {sb[i]} <= ip_len < {sb[i + 1]}'
                        + (' (or larger)' if i == len(sb) - 2 else ''), ['ip_len', 'dir'], 'histogram'))
        for i in range(len(ib)):
            hi = f'< {ib[i + 1]}' if i + 1 < len(ib) else 'and above'
            h.append(_f('H', f'iat_{d}_{ib[i]}ms', 'fraction',
                        f'share of {d} same-direction gaps >= {ib[i]} ms {hi}', ['ts', 'dir'], 'histogram'))
    s = [
        _f('S', 'log_bytes_up', 'log-bytes', 'log1p(sum ip_len, dir=+1)', ['ip_len', 'dir'], 'sum'),
        _f('S', 'log_bytes_down', 'log-bytes', 'log1p(sum ip_len, dir=-1)', ['ip_len', 'dir'], 'sum'),
        _f('S', 'log_pkts_up', 'log-count', 'log1p(window packets, dir=+1)', ['dir'], 'count'),
        _f('S', 'log_pkts_down', 'log-count', 'log1p(window packets, dir=-1)', ['dir'], 'count'),
        _f('S', 'up_byte_ratio', 'fraction', 'bytes_up / (bytes_up + bytes_down); 0.5 if both are 0', ['ip_len', 'dir'], 'ratio'),
        _f('S', 'log_duration_ms', 'log-ms', 'log1p(t_obs - end of the handshake phase, ms)', ['ts']),
        _f('S', 'log_pkts_per_s', 'log-rate', 'log1p(window packets / max(duration, 1 ms))', ['ts'], 'rate'),
        _f('S', 'syn_count', 'count', 'window packets with SYN', ['tcp_flags'], 'count'),
        _f('S', 'fin_count', 'count', 'window packets with FIN', ['tcp_flags'], 'count'),
        _f('S', 'rst_count', 'count', 'window packets with RST', ['tcp_flags'], 'count'),
        _f('S', 'pure_ack_share', 'fraction', 'pure ACKs / window packets', ['is_pure_ack'], 'ratio'),
    ]
    for d in ('up', 'down'):
        s += [_f('S', f'log_iat_mean_{d}', 'log-ms', f'log1p(mean gap between consecutive {d} sequence packets, ms)', ['ts', 'dir'], 'mean'),
              _f('S', f'log_iat_std_{d}', 'log-ms', 'log1p(std of those gaps, ms)', ['ts', 'dir'], 'std')]
    for d in ('up', 'down'):
        s += [_f('S', f'size_mean_{d}', 'fraction', f'mean ip_len of {d} sequence packets / {sn}', ['ip_len', 'dir'], 'mean'),
              _f('S', f'size_std_{d}', 'fraction', f'std ip_len of {d} sequence packets / {sn}', ['ip_len', 'dir'], 'std')]
    if cfg.get('handshake_rtt'):
        raise ValueError('step6.handshake_rtt is a rule-1 violation (handshake timing) and was removed')
    w = cfg['context_window_s']
    p = [
        _f('P', 'log_n_dst_ips', 'log-count', f'log1p(distinct server IPs of flows the client opened in the past {w}s)', ['server_ip'], 'distinct_count'),
        _f('P', 'log_n_dst_ports', 'log-count', 'log1p(distinct server ports, same window)', ['server_port'], 'distinct_count'),
        _f('P', 'log_n_src_ports', 'log-count', 'log1p(distinct client ports, same window)', ['client_port'], 'distinct_count'),
        _f('P', 'log_new_flows_per_s', 'log-rate', f'log1p(flows opened in the window / {w})', ['start_ts'], 'rate'),
        _f('P', 'udp_share', 'fraction', 'share of those flows that are UDP; 0 if none', ['proto'], 'ratio'),
    ]
    out = {}
    for name, feats in (('X', x), ('B', b), ('H', h), ('S', s), ('P', p)):
        for i, f in enumerate(feats):
            f['index'] = i
        out[name] = feats
    out['size_basis'] = SIZE_BASIS
    out['shapes'] = {'X': [cfg['n_packets'], len(x)], 'B': [cfg['n_bursts'], len(b)],
                     'H': [len(h)], 'S': [len(s)], 'P': [len(p)]}
    return out


def _stats_ms(ts: np.ndarray) -> tuple[float, float]:
    if len(ts) < 2:
        return 0.0, 0.0
    gaps = np.diff(ts) * 1000.0
    return float(np.log1p(gaps.mean())), float(np.log1p(gaps.std()))


def _hist(values: np.ndarray, edges: np.ndarray, open_right: bool) -> np.ndarray:
    nb = len(edges) if open_right else len(edges) - 1
    if not len(values):
        return np.zeros(nb, np.float32)
    idx = np.clip(np.searchsorted(edges, values, side='right') - 1, 0, nb - 1)
    return (np.bincount(idx, minlength=nb) / len(values)).astype(np.float32)


def handshake_phase(flags, payload, pure_ack, quic_long) -> np.ndarray:
    """Packets of the flow head that belong to the TCP / QUIC handshake."""
    n = len(flags)
    hs = np.zeros(n, bool)
    syn = (flags & TCP_SYN) > 0
    first_data = np.flatnonzero(payload > 0)
    end = first_data[0] if len(first_data) else n
    if syn[:end].any():
        hs[:end] = syn[:end] | pure_ack[:end]
    elif quic_long[:1].any():
        not_long = np.flatnonzero(~quic_long)
        hs[:not_long[0] if len(not_long) else n] = True
    return hs


def timing_clock(ts, hs) -> np.ndarray:
    """Timestamps with the handshake phase collapsed onto the first packet after it."""
    if not hs.any():
        return ts
    rest = np.flatnonzero(~hs)
    t0 = ts[rest[0]] if len(rest) else ts[0]
    return np.where(hs, t0, ts)


def flow_features(ts, direction, plen, flags, pure_ack, keepalive, quic_long,
                  proto_class: str, cfg: dict, payload=None) -> dict | None:
    """Features of one flow from its packets in flow order. ``plen`` is the IP
    total length of each packet; ``payload`` (L4 payload bytes) is only used to
    find data packets and the end of the TCP handshake. ``None`` if the flow has
    no sequence packet."""
    if payload is None:
        payload = plen
    n_pk, k_b, sn = cfg['n_packets'], cfg['n_bursts'], cfg['size_norm']
    # flow-relative time on a 1 us grid (the finest resolution every source has, and coarser
    # than the ~0.24 us float64 precision of epoch timestamps): a gap depends only on its two
    # packets, never on float rounding of the absolute time
    ts = np.round((np.asarray(ts, np.float64) - ts[0]) * 1e6) / 1e6
    ts = timing_clock(ts, handshake_phase(flags, payload, pure_ack, quic_long))
    skip = cfg['skip_pure_ack']
    eligible = ~(pure_ack | keepalive) if skip else ~keepalive
    seq_idx = np.flatnonzero(eligible)[:n_pk]
    if not len(seq_idx):
        return None
    full = len(seq_idx) == n_pk
    w_end = seq_idx[-1] + 1 if full else len(ts)          # window = packets [0, w_end)
    L = len(seq_idx)

    # ── X ──
    st, sd, sp, sf = ts[seq_idx], direction[seq_idx], plen[seq_idx], flags[seq_idx]
    spay = payload[seq_idx]
    gap_ms = np.concatenate([[0.0], np.diff(st) * 1000.0])
    n_x = 8 + len(PROTO_CLASSES) + (0 if skip else 1)
    X = np.zeros((n_pk, n_x), np.float32)
    X[:L, 0] = np.minimum(sp, sn) / sn
    X[:L, 1] = sd
    X[:L, 2] = np.log1p(np.maximum(gap_ms, 0.0)) / 10.0
    X[0, 3] = 1.0
    X[:L, 4] = (sf & TCP_SYN) > 0
    X[:L, 5] = (sf & TCP_FIN) > 0
    X[:L, 6] = (sf & TCP_RST) > 0
    X[:L, 7] = (sf & TCP_PSH) > 0
    X[:L, 8 + PROTO_CLASSES.index(proto_class)] = 1.0
    if not skip:
        X[:L, n_x - 1] = pure_ack[seq_idx]
    X_mask = np.zeros(n_pk, bool)
    X_mask[:L] = True

    # ── B: bursts of same-direction data packets with gap < theta ──
    B = np.zeros((k_b, 4), np.float32)
    B_mask = np.zeros(k_b, bool)
    data = spay > 0
    if data.any():
        bt, bd, bp = st[data], sd[data], sp[data]
        new = np.ones(len(bt), bool)
        new[1:] = (bd[1:] != bd[:-1]) | (np.diff(bt) * 1000.0 >= cfg['burst_gap_ms'])
        starts = np.flatnonzero(new)
        ends = np.append(starts[1:], len(bt)) - 1
        nb = min(len(starts), k_b)
        for j in range(nb):
            a, e = starts[j], ends[j]
            gap_next = (bt[starts[j + 1]] - bt[e]) * 1000.0 if j + 1 < len(starts) else 0.0
            B[j] = (bd[a] * np.log1p(bp[a:e + 1].sum()), np.log1p(e - a + 1),
                    np.log1p((bt[e] - bt[a]) * 1000.0), np.log1p(max(gap_next, 0.0)))
        B_mask[:nb] = True

    # ── H ──
    size_edges = np.asarray(cfg['size_bins'], np.float64)
    iat_edges = np.asarray(cfg['iat_bins_ms'], np.float64)
    H = []
    for d in (1, -1):
        m = sd == d
        H.append(_hist(sp[m], size_edges, open_right=False))
        H.append(_hist(np.diff(st[m]) * 1000.0, iat_edges, open_right=True))
    H = np.concatenate(H)

    # ── S: all packets of the window ──
    wt, wd, wp, wf = ts[:w_end], direction[:w_end], plen[:w_end], flags[:w_end]
    up, down = wd == 1, wd == -1
    b_up, b_down = float(wp[up].sum()), float(wp[down].sum())
    dur_ms = (wt[-1] - wt[0]) * 1000.0
    S = [np.log1p(b_up), np.log1p(b_down), np.log1p(up.sum()), np.log1p(down.sum()),
         b_up / (b_up + b_down) if b_up + b_down > 0 else 0.5,
         np.log1p(dur_ms), np.log1p(w_end / max(dur_ms / 1000.0, 1e-3)),
         float(((wf & TCP_SYN) > 0).sum()), float(((wf & TCP_FIN) > 0).sum()),
         float(((wf & TCP_RST) > 0).sum()),
         float(pure_ack[:w_end].mean())]
    for d in (1, -1):
        S.extend(_stats_ms(st[sd == d]))
    for d in (1, -1):
        v = sp[sd == d]
        S.extend((float(v.mean()) / sn, float(v.std()) / sn) if len(v) else (0.0, 0.0))
    return {'X': X, 'X_mask': X_mask, 'B': B, 'B_mask': B_mask, 'H': H.astype(np.float32),
            'S': np.asarray(S, np.float32), 'n_seq': L, 't_obs': float(wt[-1])}


def host_context(flows: pd.DataFrame, window_s: float) -> np.ndarray:
    """Past-only host context P for every flow of ONE capture. Uses only flows
    the same client opened strictly before the flow. Nothing encodes the time
    since capture start (no validity flag: rule 1)."""
    n = len(flows)
    P = np.zeros((n, 5), np.float32)
    if not n:
        return P
    start = flows['start_ts'].to_numpy()
    sip, sport = flows['server_ip'].to_numpy(), flows['server_port'].to_numpy()
    cport, proto = flows['client_port'].to_numpy(), flows['proto'].to_numpy()
    for _client, idx in flows.groupby('client_ip', sort=False).indices.items():
        idx = idx[np.argsort(start[idx], kind='stable')]
        st = start[idx]
        lo = np.searchsorted(st, st - window_s, side='left')
        hi = np.searchsorted(st, st, side='left')            # strictly earlier starts only
        for j, i in enumerate(idx):
            past = idx[lo[j]:hi[j]]
            if not len(past):
                continue
            P[i] = (np.log1p(len(set(sip[past]))), np.log1p(len(set(sport[past]))),
                    np.log1p(len(set(cport[past]))), np.log1p(len(past) / window_s),
                    float((proto[past] == 17).mean()))
    return P


def extract_capture(pk: pd.DataFrame, flows: pd.DataFrame, cfg: dict) -> dict:
    """Features of every flow of one capture (flows without a sequence packet
    are dropped). Returns arrays aligned on ``flow_id``."""
    pk = pk[pk['flow_idx'] >= 0].sort_values(['flow_idx', 'pos_in_flow'], kind='stable')
    fidx = pk['flow_idx'].to_numpy()
    ts, direction = pk['ts'].to_numpy(), pk['dir'].to_numpy(np.int64)
    plen, flags = pk['ip_len'].to_numpy(np.float64), pk['tcp_flags'].to_numpy(np.int64)
    payload = pk['payload_len'].to_numpy(np.float64)
    flags = np.where(pk['proto'].to_numpy() == 6, flags, 0)
    pure_ack, keep = pk['is_pure_ack'].to_numpy(), pk['is_keepalive'].to_numpy()
    quic = pk['is_quic_long'].to_numpy()
    uniq, first = np.unique(fidx, return_index=True)
    bounds = np.append(first, len(fidx))

    P_all = host_context(flows, cfg['context_window_s'])
    pclass = flows['proto_class'].to_numpy()
    row_of = {int(f): i for i, f in enumerate(flows['flow_idx'].to_numpy())}

    keys = ('X', 'X_mask', 'B', 'B_mask', 'H', 'S')
    acc = {k: [] for k in keys}
    rows, n_seq = [], []
    for j, f in enumerate(uniq):
        a, b = bounds[j], bounds[j + 1]
        r = row_of[int(f)]
        ft = flow_features(ts[a:b], direction[a:b], plen[a:b], flags[a:b], pure_ack[a:b], keep[a:b],
                           quic[a:b], pclass[r], cfg, payload=payload[a:b])
        if ft is None:
            continue
        for k in keys:
            acc[k].append(ft[k])
        rows.append(r)
        n_seq.append(ft['n_seq'])
    rows = np.asarray(rows, np.int64)
    sch = feature_schema(cfg)['shapes']
    empty = {'X': np.zeros((0, *sch['X']), np.float32), 'X_mask': np.zeros((0, sch['X'][0]), bool),
             'B': np.zeros((0, *sch['B']), np.float32), 'B_mask': np.zeros((0, sch['B'][0]), bool),
             'H': np.zeros((0, *sch['H']), np.float32), 'S': np.zeros((0, *sch['S']), np.float32)}
    out = {k: np.stack(acc[k]) if len(rows) else empty[k] for k in keys}
    out['P'] = P_all[rows]
    out['flow_id'] = flows['flow_id'].to_numpy()[rows].astype(str)
    out['n_seq'] = np.asarray(n_seq, np.int32)
    return out


def _features_one(ctx: RunContext, row: dict) -> list[dict]:
    cid, cfg = row['capture_id'], ctx.cfg['step6']
    pk = pd.read_parquet(ctx.resolve('packets_flow', f'{cid}.parquet'), columns=PACKET_INPUTS)
    flows = pd.read_parquet(ctx.resolve('flows', f'{cid}.parquet'))
    feats = extract_capture(pk, flows, cfg)
    n, size = len(feats['flow_id']), cfg['shard_flows']
    index = []
    for k, a in enumerate(range(0, max(n, 1), size)):
        if n == 0:
            break
        shard = f'{cid}_{k:03d}.npz'
        sl = slice(a, a + size)
        np.savez_compressed(ctx.path('features', shard), **{key: v[sl] for key, v in feats.items()})
        for j, fid in enumerate(feats['flow_id'][sl]):
            index.append({'flow_id': fid, 'capture_id': cid, 'source': row['source'],
                          'shard': shard, 'row': j, 'n_seq': int(feats['n_seq'][a + j])})
    return index


def run(ctx: RunContext) -> pd.DataFrame:
    caps = usable_captures(ctx)
    schema = feature_schema(ctx.cfg['step6'])
    ctx.path('feature_schema.json').write_text(json.dumps(schema, indent=2))
    parts = run_per_capture(_features_one, ctx, caps.to_dict('records'))
    index = pd.DataFrame([r for p in parts for r in p],
                         columns=['flow_id', 'capture_id', 'source', 'shard', 'row', 'n_seq'])
    index.to_parquet(ctx.path('features', 'index.parquet'), index=False)
    ctx.log.info('step6: features for %d flows (%s)', len(index), json.dumps(schema['shapes']))
    return index
