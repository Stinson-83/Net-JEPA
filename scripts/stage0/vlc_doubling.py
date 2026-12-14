"""Stage 0b: VLC packet doubling.

1. Raw pcapng: byte-identical repeated frames and the delay between copies (per file).
2. v1 derived sequences (main:data/traffic_csvs) vs v2 Step 3 output for the same captures:
   share of flows with any zero gap, and of flows with a "doubled" pair (same size, same
   direction, zero gap).
3. The validation's rule "any zero gap -> VLC" (5G vs VLC), re-measured with VLC flows from
   the v2 run (exact duplicates removed in Step 3), first 64 packets as in v1, with and without
   pure ACKs (v2 Step 6 skips them).

Usage: PYTHONPATH=src:scripts/stage0:docs/h2_validation/scripts .venv/bin/python scripts/stage0/vlc_doubling.py RUN_DIR
"""
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

import v1_seq


def frames(path):
    data = Path(path).read_bytes(); off = 0; le = '<'; res = 1e-6
    while off + 12 <= len(data):
        bt, bl = struct.unpack(le + 'II', data[off:off + 8])
        if bt == 0x0A0D0D0A:
            le = '<' if data[off + 8:off + 12] == b'\x4d\x3c\x2b\x1a' else '>'
            bt, bl = struct.unpack(le + 'II', data[off:off + 8])
        body = data[off + 8:off + bl - 4]
        if bt == 1:
            o = 8
            while o + 4 <= len(body):
                c, ln = struct.unpack(le + 'HH', body[o:o + 4])
                if c == 0: break
                if c == 9: v = body[o + 4]; res = 10 ** -v if v < 128 else 2 ** -(v & 127)
                o += 4 + ((ln + 3) // 4) * 4
        elif bt == 6:
            _, th, tl, cap, _ = struct.unpack(le + 'IIIII', body[:20])
            yield ((th << 32) | tl) * res, res, body[20:20 + cap]
        off += bl


def raw_repeats(path):
    seen, n, rep, fast, res = {}, 0, 0, 0, None
    tied = 0; prev_t = None
    for t, res, p in frames(path):
        n += 1
        if p in seen:
            rep += 1; fast += (t - seen[p]) <= 1e-3
        else:
            tied += prev_t is not None and t == prev_t
            prev_t = t
        seen[p] = t
        if len(seen) > 200000: seen.clear()
    return dict(frames=n, repeats=rep, repeat_share=round(rep / n, 3), repeats_within_1ms=fast,
                ts_resolution=res, distinct_frames_sharing_previous_ts=round(tied / max(n - rep, 1), 3))


def seq_stats(sizes, iats, dirs):
    z = any(x == 0 for x in iats[1:])
    dbl = any(iats[i] == 0 and sizes[i] == sizes[i - 1] and dirs[i] == dirs[i - 1] for i in range(1, len(sizes)))
    return z, dbl


def v2_flows(run, cid, n=64, pure_ack=True):
    pk = pd.read_parquet(run / 'packets_flow' / f'{cid}.parquet')
    pk = pk[pk.flow_idx >= 0]
    if not pure_ack:
        pk = pk[~pk.is_pure_ack]
    out = []
    for _, f in pk.sort_values(['flow_idx', 'ts']).groupby('flow_idx'):
        f = f.head(n)
        if len(f) < 2: continue
        out.append((f.ip_len.tolist(), np.diff(f.ts.values, prepend=f.ts.values[0]).tolist(), f.dir.tolist()))
    return out


if __name__ == '__main__':
    run = Path(sys.argv[1])
    man = pd.read_parquet(run / 'manifest.parquet')
    v1 = v1_seq.load()
    v1['stem'] = v1.source_file.str.extract(r'([^/]+)\.csv$')[0]
    rows, flows = [], []
    for cid, path in man[['capture_id', 'path']].values:
        stem = Path(path).stem
        r = dict(capture=stem, **raw_repeats(path))
        a = v1[(v1.source == 'VLC') & (v1.stem == stem)]
        s1 = [seq_stats(*x) for x in zip(a.packet_sizes, a.iats, a.directions)]
        s2 = [seq_stats(*x) for x in v2_flows(run, cid)]
        s3 = [seq_stats(*x) for x in v2_flows(run, cid, pure_ack=False)]
        r.update(v1_flows=len(s1), v1_anyzero=round(np.mean([z for z, _ in s1]), 3) if s1 else None,
                 v1_doubled=round(np.mean([d for _, d in s1]), 3) if s1 else None,
                 v2_flows=len(s2), v2_anyzero=round(np.mean([z for z, _ in s2]), 3),
                 v2_doubled=round(np.mean([d for _, d in s2]), 3),
                 v2_noack_anyzero=round(np.mean([z for z, _ in s3]), 3) if s3 else None)
        rows.append(r)
        flows += [('VLC', z) for z, _ in s2]
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(t.to_string(index=False))
    g5 = v1[v1.source == '5G']
    z5 = [seq_stats(*x)[0] for x in zip(g5.packet_sizes, g5.iats, g5.directions)]
    zv1 = [seq_stats(*x)[0] for x in zip(*[v1[v1.source == 'VLC'][c] for c in ('packet_sizes', 'iats', 'directions')])]
    for name, zv in (('v1 VLC (as in validation)', zv1), ('v2 VLC, exact duplicates removed', [z for _, z in flows])):
        y = ['VLC'] * len(zv) + ['5G'] * len(z5)
        p = ['VLC' if z else '5G' for z in list(zv) + z5]
        print(f"rule 'any zero gap -> VLC', {name}: VLC flows with a zero gap {np.mean(zv):.3f}, "
              f"5G flows {np.mean(z5):.3f}, balanced accuracy {balanced_accuracy_score(y, p):.3f} "
              f"(VLC n={len(zv)}, 5G n={len(z5)})")
