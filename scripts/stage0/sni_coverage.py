"""Stage 0 A5: SNI coverage of port-443 flows, and why unnamed ones are unnamed.

Per app (VLC run), over TCP/443 and UDP/443 flows: share of flows and bytes with an SNI, and for
the rest whether the handshake is in the capture at all:
  TCP: the flow's first packet is a SYN from the client;
  UDP: the flow's first client packet is a QUIC long-header packet.
Flows whose handshake is visible but give no SNI are parser misses; the others started before the
capture (or are continuations) and cannot be named from their own handshake.
Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/sni_coverage.py RUN_DIR [BEFORE_RUN_DIR]
With BEFORE_RUN_DIR, also prints a before -> after summary (same flows table, older parser).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

def coverage(run: Path) -> pd.DataFrame:
    """Port-443 TCP/UDP flows of one run with hs_visible, sni, bytes, app, proto_s, cls."""
    fl = pd.read_parquet(run / 'flows.parquet')
    lab = pd.read_parquet(run / 'flow_labels.parquet')[['flow_id', 'name_kind', 'matched_name']]
    man = pd.read_parquet(run / 'manifest.parquet')[['capture_id', 'path']]
    man['app'] = man.path.map(lambda p: Path(p).stem.split('_')[0])
    rows = []
    for cid in fl.capture_id.unique():
        p = pd.read_parquet(run / 'packets_flow' / f'{cid}.parquet',
                            columns=['flow_idx', 'pos_in_flow', 'dir', 'tcp_flags', 'is_quic_long', 'proto'])
        p = p[p.flow_idx >= 0]
        first = p.sort_values(['flow_idx', 'pos_in_flow']).groupby('flow_idx').first()
        firstup = p[p.dir == 1].sort_values(['flow_idx', 'pos_in_flow']).groupby('flow_idx').first()
        flags = first.tcp_flags.to_numpy(np.int64)
        tcp = first.proto.to_numpy() == 6
        syn_only = ((flags & 0x02) > 0) & ((flags & 0x10) == 0)
        quic = firstup.is_quic_long.reindex(first.index).astype('boolean').fillna(False).to_numpy(bool)
        hs = np.where(tcp, syn_only, (first.proto.to_numpy() == 17) & quic).astype(bool)
        rows.append(pd.DataFrame({'capture_id': cid, 'flow_idx': first.index, 'hs_visible': hs}))
    hs = pd.concat(rows)
    d = fl.merge(hs, on=['capture_id', 'flow_idx'], how='left').merge(lab, on='flow_id').merge(man, on='capture_id')
    d = d[(d.server_port == 443) & d.proto.isin([6, 17])]
    d['bytes'] = d.bytes_up + d.bytes_down
    d['sni'] = d.name_kind.eq('sni')
    vis = d.hs_visible.astype('boolean').fillna(False).to_numpy(bool)
    d['cls'] = np.select([d.sni.to_numpy(bool), vis], ['sni', 'handshake_seen_no_sni'], 'no_handshake_in_capture')
    d['proto_s'] = d.proto.map({6: 'tcp', 17: 'udp'})
    return d


def totals(d: pd.DataFrame) -> pd.DataFrame:
    tot = d.groupby('proto_s').agg(flows=('flow_id', 'size'), sni_flows=('sni', 'sum'))
    tot['sni_flow_share'] = (tot.sni_flows / tot.flows).round(3)
    tot['sni_byte_share'] = (d[d.sni].groupby('proto_s').bytes.sum() / d.groupby('proto_s').bytes.sum()).round(3)
    vis = d[d.cls != 'no_handshake_in_capture']
    tot['visible_handshakes'] = vis.groupby('proto_s').size()
    tot['sni_share_of_visible_handshakes'] = (vis.groupby('proto_s').sni.mean()).round(4)
    return tot


if __name__ == '__main__':
    run = Path(sys.argv[1])
    d = coverage(run)
    pd.set_option('display.width', 220)
    f = d.pivot_table(index=['app', 'proto_s'], columns='cls', values='flow_id', aggfunc='count', fill_value=0)
    b = d.pivot_table(index=['app', 'proto_s'], columns='cls', values='bytes', aggfunc='sum', fill_value=0)
    print('port-443 FLOWS by SNI outcome'); print(f.to_string())
    print('\nport-443 BYTE share by SNI outcome'); print(b.div(b.sum(axis=1), axis=0).round(3).to_string())
    tot = totals(d)
    print('\nTOTAL'); print(tot.to_string())
    miss = d[d.cls == 'handshake_seen_no_sni'].sort_values('bytes', ascending=False)
    miss[['capture_id', 'flow_idx', 'app', 'proto_s', 'client_ip', 'client_port', 'server_ip', 'start_ts', 'bytes']].head(40) \
        .to_csv(run / 'reports' / 'sni_misses.csv', index=False)
    print(f'\n{len(miss)} handshake-visible flows without SNI; top by bytes in reports/sni_misses.csv')
    if len(sys.argv) > 2:
        b = coverage(Path(sys.argv[2]))
        tb = totals(b)
        print(f'\nBEFORE -> AFTER (before = {Path(sys.argv[2]).name}, after = {run.name})')
        cols = ['flows', 'sni_flows', 'sni_flow_share', 'sni_byte_share', 'visible_handshakes',
                'sni_share_of_visible_handshakes']
        both = pd.concat({'before': tb[cols], 'after': tot[cols]}, axis=1).swaplevel(axis=1)[cols]
        print(both.to_string())
        per = pd.DataFrame({'before': b.groupby('app').sni.sum(), 'after': d.groupby('app').sni.sum()})
        per['gain'] = per.after - per.before
        print('\nSNI-named port-443 flows per app'); print(per.to_string())
