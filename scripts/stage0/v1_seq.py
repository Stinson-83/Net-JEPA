"""Stage 0 helpers on the v1 derived sequences (main:data/traffic_csvs, copied to data/raw/v1_traffic_csvs).

The 5G raw pcaps are login-gated (IEEE DataPort), so the Stage 0a fix is applied to the derived
per-flow sequences with the same rule as Step 3 (`step3.max_mss_v4`): any packet whose L3 length
exceeds the 1500-byte path MTU is a super-segment and is cut into MSS-sized pieces that keep the
original timestamp (pieces after the first get IAT 0).

Size semantics in v1 (measured, see docs/stage0/0a_fidelity.md):
  5G  : L3 length (raw-IP link type; min 40, mode 1500, super-segments up to 10000)
  VLC : Ethernet frame length (min 60 = padded frame, max 1506 = 1492 PPPoE MTU + 14)
  CG  : Ethernet frame length (min 54, super-segments up to 10022)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'docs' / 'h2_validation' / 'scripts'))
import load as _load  # noqa: E402

_load.D = str(ROOT / 'data' / 'raw' / 'v1_traffic_csvs')
L2 = {'5G': 0, 'VLC': 14, 'CG': 14}          # link-layer bytes included in the v1 size
MTU, HDR, MSS = 1500, 40, 1460               # IPv4 + TCP without options


def load():
    return _load.load()


def resegment(sizes, iats, dirs, l2, max_len):
    s_out, t_out, d_out = [], [], []
    for s, t, d in zip(sizes, iats, dirs):
        l3 = s - l2
        if l3 > MTU:
            payload = l3 - HDR
            n = -(-payload // MSS)
            for k in range(n):
                piece = MSS if k < n - 1 else payload - (n - 1) * MSS
                s_out.append(piece + HDR + l2); t_out.append(t if k == 0 else 0.0); d_out.append(d)
        else:
            s_out.append(s); t_out.append(t); d_out.append(d)
    return s_out[:max_len], t_out[:max_len], d_out[:max_len]


def apply_resegment(df):
    df = df.copy()
    max_len = int(df.n_pkts.max())
    out = [resegment(s, t, d, L2[src], max_len)
           for s, t, d, src in zip(df.packet_sizes, df.iats, df.directions, df.source)]
    df['packet_sizes'] = [o[0] for o in out]
    df['iats'] = [o[1] for o in out]
    df['directions'] = [o[2] for o in out]
    df['n_pkts'] = df.packet_sizes.map(len)
    return df


def strip_l2(df):
    """Exploratory: report every size at L3 (drop the 14-byte Ethernet header of VLC / CG)."""
    df = df.copy()
    df['packet_sizes'] = [[x - L2[src] for x in s] for s, src in zip(df.packet_sizes, df.source)]
    return df


def drop_small(df, l3_max=60):
    """Exploratory, approximate v2 Step 6 (`skip_pure_ack`): sizes at L3 and packets with L3 <= 60 B
    dropped (header-only frames, including Ethernet-padded ones); the dropped packet's gap is
    added to the next kept packet. Flows left with no packet are removed."""
    df = df.copy()
    rows = []
    for s, t, d, src in zip(df.packet_sizes, df.iats, df.directions, df.source):
        so, to, do, acc = [], [], [], 0.0
        for x, g, dd in zip(s, t, d):
            acc += g
            if x - L2[src] > l3_max:
                so.append(x - L2[src]); to.append(acc); do.append(dd); acc = 0.0
        rows.append((so, to, do))
    df['packet_sizes'], df['iats'], df['directions'] = zip(*rows)
    df = df[df.packet_sizes.map(len) > 0].reset_index(drop=True)
    df['n_pkts'] = df.packet_sizes.map(len)
    return df
