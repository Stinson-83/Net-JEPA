"""Step 3 — packet cleaning and flagging.

Only exact duplicates are deleted. Everything else is flagged so Step 6 can
decide what enters the model:

  is_pure_ack       TCP, no payload, ACK set, no SYN/FIN/RST
  is_retx           TCP segment whose byte range was already fully seen in that direction
  is_ooo            TCP segment starting below the highest byte seen but carrying new bytes
  is_keepalive      0-1 byte segment at (next expected byte - 1)
  is_offload_split  virtual packet produced by splitting a TSO/GRO super-packet

Output: packets_clean/<capture_id>.parquet (sorted by ts) + reports/step3_cleaning.csv
(with per-source means in reports/step3_cleaning_by_source.csv)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RunContext, run_per_capture
from .decode import TCP_ACK, TCP_FIN, TCP_PSH, TCP_RST, TCP_SYN
from .step1_inventory import usable_captures

_M32 = 1 << 32
_HALF = 1 << 31
FLAG_COLUMNS = ['is_pure_ack', 'is_retx', 'is_ooo', 'is_offload_split', 'is_keepalive']


def endpoint_codes(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Integer code per (ip, port) endpoint, for source and destination."""
    n = len(df)
    ip_codes, _ = pd.factorize(pd.concat([df['src_ip'], df['dst_ip']], ignore_index=True))
    src = ip_codes[:n].astype(np.int64) * 65536 + df['src_port'].to_numpy(np.int64)
    dst = ip_codes[n:].astype(np.int64) * 65536 + df['dst_port'].to_numpy(np.int64)
    return src, dst


def _add_interval(iv: list, s: int, e: int) -> None:
    """Insert [s, e) into a sorted list of disjoint intervals, merging overlaps."""
    if iv and iv[-1][0] <= s <= iv[-1][1]:               # common case: extends the tail
        if e > iv[-1][1]:
            iv[-1][1] = e
        return
    out, placed = [], False
    for a, b in iv:
        if b < s:
            out.append([a, b])
        elif e < a:
            if not placed:
                out.append([s, e])
                placed = True
            out.append([a, b])
        else:
            s, e = min(s, a), max(e, b)
    if not placed:
        out.append([s, e])
    if len(out) > 32:                                    # bound the state: forget the oldest hole
        out[1][0] = out[0][0]
        out.pop(0)
    iv[:] = out


def _covered(iv: list, s: int, e: int) -> bool:
    return any(a <= s and e <= b for a, b in iv)


def tcp_analysis(src, dst, flags, seq, plen, ipv, mss_opt, ts_val, cfg) -> tuple:
    """One pass over the TCP packets of a capture (time order). Returns
    (is_retx, is_ooo, is_keepalive, effective_mss) arrays."""
    n = len(src)
    retx = np.zeros(n, bool)
    ooo = np.zeros(n, bool)
    keep = np.zeros(n, bool)
    mss = np.zeros(n, np.int64)
    states: dict[tuple, list] = {}       # (src, dst) -> [isn, ref_raw, max_end, intervals]
    conn_mss: dict[tuple, int] = {}      # canonical pair -> smallest MSS announced in a SYN
    overhead = cfg['tcp_timestamp_overhead']
    d4, d6 = cfg['default_mss_v4'], cfg['default_mss_v6']
    c4, c6 = cfg.get('max_mss_v4'), cfg.get('max_mss_v6')
    # plain Python ints: much faster than numpy scalars in a per-packet loop
    src, dst, flags, seq, plen = (np.asarray(x).tolist() for x in (src, dst, flags, seq, plen))
    ipv, mss_opt, ts_val = (np.asarray(x).tolist() for x in (ipv, mss_opt, ts_val))

    for i in range(n):
        a, b, f, sq, pl = src[i], dst[i], flags[i], seq[i], plen[i]
        k = (a, b)
        ck = k if a < b else (b, a)
        syn = bool(f & TCP_SYN)
        st = states.get(k)
        if syn and not f & TCP_ACK and (st is None or st[0] != sq):
            states.pop((b, a), None)                     # new connection on this 4-tuple
            st = states[k] = [sq, sq, None, []]
            conn_mss.pop(ck, None)
        elif st is None:
            st = states[k] = [None, sq, None, []]
        if syn and mss_opt[i] > 0:
            conn_mss[ck] = min(conn_mss.get(ck, 1 << 30), int(mss_opt[i]))
        m = conn_mss.get(ck) or (d4 if ipv[i] == 4 else d6)
        cap = c4 if ipv[i] == 4 else c6
        if cap:                                          # path MSS: a VPN-mode tunnel (PCAPdroid
            m = min(m, cap)                              # MSS 9960) never sets the on-wire size
        mss[i] = m - overhead if ts_val[i] >= 0 and not syn else m

        seg = pl + (1 if syn else 0) + (1 if f & TCP_FIN else 0)
        if st[2] is None:                                # first segment of this direction
            st[1], st[2] = sq, seg
            if seg:
                st[3] = [[0, seg]]
            continue
        s = st[2] + ((sq - st[1] - st[2] + _HALF) % _M32) - _HALF   # unwrap around the newest byte
        if pl <= 1 and not f & (TCP_SYN | TCP_FIN | TCP_RST) and s == st[2] - 1:
            keep[i] = True
            continue
        if seg == 0:
            continue
        e = s + seg
        if e <= st[2]:
            if _covered(st[3], s, e):
                retx[i] = True
            else:
                ooo[i] = True
                _add_interval(st[3], s, e)
        else:
            if s < st[2]:
                ooo[i] = True
            _add_interval(st[3], s, e)
            st[2] = e
    return retx, ooo, keep, mss


def clean_packets(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Clean one capture's packets. ``df`` is the Step 2 table (any order)."""
    n_in = len(df)
    ts = df['ts'].to_numpy()
    n_ts_disorder = int((ts[1:] < np.maximum.accumulate(ts)[:-1]).sum()) if n_in > 1 else 0
    df = df.sort_values('ts', kind='stable').reset_index(drop=True)

    # 1. exact duplicates (mirrored capture): same headers and bytes within the window
    key_cols = ['src_ip', 'dst_ip', 'src_port', 'dst_port', 'proto', 'seq', 'ack',
                'payload_len', 'ip_id', 'pkt_hash']
    kh = pd.util.hash_pandas_object(df[key_cols], index=False).to_numpy()
    ts = df['ts'].to_numpy()
    order = np.lexsort((ts, kh))
    dup = np.zeros(n_in, bool)
    if n_in > 1:
        same = kh[order][1:] == kh[order][:-1]
        close = (ts[order][1:] - ts[order][:-1]) <= cfg['dup_window_ms'] / 1000.0
        dup[order[1:]] = same & close
    df = df[~dup].reset_index(drop=True)

    # 1b. common timestamp resolution: floor every timestamp to step3.ts_quantum_s (all sources),
    # so no source keeps a finer clock (or batching pattern) than the coarsest one
    q = cfg.get('ts_quantum_s')
    q = float(q) if q not in (None, '', 'null', 0) else None      # '1e-6' from a CLI override is a str in YAML
    if q and len(df):
        # Epoch float64 values carry up to ~0.12 us of rounding error, so a plain floor at 1 us
        # would put identical-in-the-pcap times on different ticks depending on their absolute
        # value. A quarter-tick tolerance recovers timestamps already on the grid exactly (us
        # pcaps); finer clocks (ns pcaps) map onto the same whole-second-aligned grid.
        ts = df['ts'].to_numpy(np.float64)
        origin = np.floor(ts.min())
        df['ts'] = origin + np.floor((ts - origin) / q + 0.25) * q
    n = len(df)

    proto = df['proto'].to_numpy()
    flags = df['tcp_flags'].to_numpy(np.int64)
    plen = df['payload_len'].to_numpy(np.int64)
    is_tcp = proto == 6

    # 2. pure ACKs
    pure_ack = is_tcp & (plen == 0) & ((flags & TCP_ACK) != 0) & ((flags & (TCP_SYN | TCP_FIN | TCP_RST)) == 0)

    # 3 + 5. retransmissions, out-of-order, keepalives (TCP only, time order)
    retx = np.zeros(n, bool)
    ooo = np.zeros(n, bool)
    keep = np.zeros(n, bool)
    mss = np.zeros(n, np.int64)
    ti = np.flatnonzero(is_tcp)
    if len(ti):
        src, dst = endpoint_codes(df)
        r, o, k, m = tcp_analysis(src[ti], dst[ti], flags[ti], df['seq'].to_numpy(np.int64)[ti], plen[ti],
                                  df['ip_version'].to_numpy()[ti], df['mss_option'].to_numpy()[ti],
                                  df['tcp_ts_val'].to_numpy()[ti], cfg)
        retx[ti], ooo[ti], keep[ti], mss[ti] = r, o, k, m
    pure_ack &= ~keep

    df['is_pure_ack'], df['is_retx'], df['is_ooo'], df['is_keepalive'] = pure_ack, retx, ooo, keep
    df['is_offload_split'] = False
    df['sub_idx'] = np.int32(0)

    # 4. segmentation offload
    big = is_tcp & (mss > 0) & (plen > mss)
    n_offload = int(big.sum())
    mode = cfg['offload_mode']
    if n_offload and mode == 'cap':
        ip_len = df['ip_len'].to_numpy()
        df['ip_len'] = np.where(big, ip_len - (plen - mss), ip_len).astype(ip_len.dtype)
        df['payload_len'] = np.where(big, mss, plen).astype(df['payload_len'].dtype)
        df['is_offload_split'] = big
    elif n_offload and mode == 'split':
        reps = np.where(big, -(-plen // np.maximum(mss, 1)), 1)
        idx = np.repeat(np.arange(n), reps)
        sub = np.arange(len(idx)) - np.repeat(np.cumsum(reps) - reps, reps)
        last = sub == reps[idx] - 1
        was_big = big[idx]
        piece = np.where(last, plen[idx] - sub * mss[idx], mss[idx])
        out = df.iloc[idx].reset_index(drop=True)
        f = out['tcp_flags'].to_numpy(np.int64)
        f = np.where(was_big & ~last, f & ~(TCP_FIN | TCP_PSH), f)
        f = np.where(was_big & (sub > 0), f & ~TCP_SYN, f)
        out['tcp_flags'] = f.astype(df['tcp_flags'].dtype)
        ip_len = out['ip_len'].to_numpy()
        out['ip_len'] = np.where(was_big, ip_len - plen[idx] + piece, ip_len).astype(ip_len.dtype)
        out['seq'] = np.where(was_big, (out['seq'].to_numpy(np.int64) + sub * mss[idx]) % _M32,
                              out['seq'].to_numpy(np.int64))
        out['payload_len'] = np.where(was_big, piece, plen[idx]).astype(df['payload_len'].dtype)
        out['is_offload_split'] = was_big
        out['sub_idx'] = sub.astype(np.int32)
        df = out

    m = len(df)
    report = {
        'n_packets_in': n_in, 'n_packets_out': m, 'duplicates_dropped': int(dup.sum()),
        'pct_pure_ack': 100.0 * float(pure_ack.sum()) / max(n, 1),
        'pct_retx': 100.0 * float(retx.sum()) / max(n, 1),
        'pct_ooo': 100.0 * float(ooo.sum()) / max(n, 1),
        'pct_keepalive': 100.0 * float(keep.sum()) / max(n, 1),
        'pct_offload_split': 100.0 * n_offload / max(n, 1),
        'n_ts_disorder': n_ts_disorder,
    }
    return df, report


def _clean_one(ctx: RunContext, row: dict) -> dict:
    cid = row['capture_id']
    df = pd.read_parquet(ctx.resolve('packets', f'{cid}.parquet'))
    out, rep = clean_packets(df, ctx.cfg['step3'])
    out.to_parquet(ctx.path('packets_clean', f'{cid}.parquet'), index=False, compression='zstd')
    return {'capture_id': cid, 'source': row['source'], 'capture_class': row['capture_class'], **rep}


def run(ctx: RunContext) -> pd.DataFrame:
    caps = usable_captures(ctx)
    rep = pd.DataFrame(run_per_capture(_clean_one, ctx, caps.to_dict('records')))
    rep.to_csv(ctx.report('step3_cleaning.csv'), index=False)
    pct = [c for c in rep.columns if c.startswith('pct_')]
    by_source = rep.groupby('source')[pct + ['duplicates_dropped', 'n_ts_disorder']].mean().round(4)
    by_source.to_csv(ctx.report('step3_cleaning_by_source.csv'))
    ctx.log.info('step3: %d captures cleaned; mean rates by source:\n%s', len(rep), by_source.to_string())
    return rep
