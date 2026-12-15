"""Stage 0 A5: SNI coverage of port-443 flows, and why unnamed ones are unnamed.

Per app (VLC run), over TCP/443 and UDP/443 flows: share of flows and bytes with an SNI, and for
the rest whether the handshake is in the capture at all:
  TCP: the flow's first packet is a SYN from the client;
  UDP: the flow's first client packet is a QUIC long-header packet.
Flows whose handshake is visible but give no SNI are parser misses; the others started before the
capture (or are continuations) and cannot be named from their own handshake.
Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/sni_coverage.py RUN_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == '__main__':
    run = Path(sys.argv[1])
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
        hs = pd.Series(False, index=first.index)
        tcp = first.proto == 6
        hs[tcp] = (((first.tcp_flags[tcp] & 0x02) > 0) & ((first.tcp_flags[tcp] & 0x10) == 0)).astype(bool)
        udp = first.index[first.proto == 17]
        hs[udp] = firstup.is_quic_long.reindex(udp).fillna(False).astype(bool).values
        rows.append(pd.DataFrame({'capture_id': cid, 'flow_idx': hs.index, 'hs_visible': hs.values}))
    hs = pd.concat(rows)
    d = fl.merge(hs, on=['capture_id', 'flow_idx'], how='left').merge(lab, on='flow_id').merge(man, on='capture_id')
    d = d[(d.server_port == 443) & d.proto.isin([6, 17])]
    d['bytes'] = d.bytes_up + d.bytes_down
    d['sni'] = d.name_kind.eq('sni')
    d['cls'] = np.select([d.sni, d.hs_visible.fillna(False)], ['sni', 'handshake_seen_no_sni'], 'no_handshake_in_capture')
    d['proto_s'] = d.proto.map({6: 'tcp', 17: 'udp'})
    pd.set_option('display.width', 220)
    f = d.pivot_table(index=['app', 'proto_s'], columns='cls', values='flow_id', aggfunc='count', fill_value=0)
    b = d.pivot_table(index=['app', 'proto_s'], columns='cls', values='bytes', aggfunc='sum', fill_value=0)
    print('port-443 FLOWS by SNI outcome'); print(f.to_string())
    print('\nport-443 BYTE share by SNI outcome'); print(b.div(b.sum(axis=1), axis=0).round(3).to_string())
    tot = d.groupby('proto_s').agg(flows=('flow_id', 'size'), sni_flows=('sni', 'sum'))
    tot['sni_flow_share'] = (tot.sni_flows / tot.flows).round(3)
    tot['sni_byte_share'] = (d[d.sni].groupby('proto_s').bytes.sum() / d.groupby('proto_s').bytes.sum()).round(3)
    vis = d[d.cls != 'no_handshake_in_capture']
    tot['sni_share_of_visible_handshakes'] = (vis.groupby('proto_s').sni.mean()).round(3)
    print('\nTOTAL'); print(tot.to_string())
    miss = d[d.cls == 'handshake_seen_no_sni'].sort_values('bytes', ascending=False)
    miss[['capture_id', 'flow_idx', 'app', 'proto_s', 'client_ip', 'client_port', 'server_ip', 'start_ts', 'bytes']].head(40) \
        .to_csv(run / 'reports' / 'sni_misses.csv', index=False)
    print(f'\n{len(miss)} handshake-visible flows without SNI; top by bytes in reports/sni_misses.csv')
