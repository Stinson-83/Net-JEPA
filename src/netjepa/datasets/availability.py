"""Feature availability (Stage 4, Purdue). The Purdue VCA dataset has no TCP flags and no payload,
so some v2 features are not available there. When a run involves Purdue, every model and both
sources use the SAME reduced feature set: unavailable fields are masked to zero (not filled with
fabricated values), and fields that need payload to tell apart are merged.

mode 'no_flags_payload':
  X col 4-7  syn, fin, rst, psh                    -> 0   (no TCP flags)
  X col 8+11 proto_tcp_tls + proto_tcp_other       -> col 8 = TCP (TLS needs payload); col 11 = 0
  X col 9+10 proto_udp_quic + proto_udp_other      -> col 9 = UDP (QUIC needs payload); col 10 = 0
  S col 7-10 syn_count, fin_count, rst_count, pure_ack_share -> 0
Applied to raw features, before standardisation; the same affine scaler is then applied to every
source, so masked columns are constant and carry no information.
"""
from __future__ import annotations

import numpy as np

MODES = ('none', 'no_flags_payload')


def apply(data: dict, mode: str | None) -> dict:
    if mode in (None, 'none'):
        return data
    if mode != 'no_flags_payload':
        raise ValueError(f'unknown availability mode {mode!r}')
    out = dict(data)
    x = np.array(data['X'], np.float32, copy=True)
    x[..., 4:8] = 0
    x[..., 8] = x[..., 8] + x[..., 11]
    x[..., 9] = x[..., 9] + x[..., 10]
    x[..., 10:12] = 0
    out['X'] = x
    s = np.array(data['S'], np.float32, copy=True)
    s[..., 7:11] = 0
    out['S'] = s
    return out
