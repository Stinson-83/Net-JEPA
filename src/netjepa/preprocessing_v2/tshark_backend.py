"""Optional Step 2 backend that uses tshark for dissection.

Produces the same packets / handshake_meta schema as the built-in extractor.
NOT exercised by the unit tests (tshark was not available where this was
written) — validate it with ``cli crosscheck`` before relying on it.

Differences from the built-in extractor:
  * IP fragments are reassembled by tshark;
  * ``pkt_hash`` is -1 (duplicate detection then uses the header fields only)."""
from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import RunContext

FIELDS = [
    'frame.time_epoch', 'ip.src', 'ip.dst', 'ipv6.src', 'ipv6.dst', 'ip.proto', 'ipv6.nxt',
    'ip.len', 'ipv6.plen', 'ip.id', 'ip.ttl', 'ipv6.hlim', 'ip.flags.mf', 'ip.frag_offset',
    'tcp.srcport', 'tcp.dstport', 'udp.srcport', 'udp.dstport', 'tcp.len', 'tcp.hdr_len',
    'udp.length', 'tcp.flags', 'tcp.seq_raw', 'tcp.ack_raw', 'tcp.window_size_value',
    'tcp.options.mss_val', 'tcp.options.timestamp.tsval', 'tcp.options.timestamp.tsecr',
    'gtp.teid', 'vxlan.vni', 'gre.proto', 'vlan.id', 'tls.handshake.type', 'quic.header_form',
]


def _cmd(path: str, fields: list[str], occurrence: str, extra: list[str]) -> list[str]:
    cmd = ['tshark', '-r', path, '-n', '-T', 'fields', '-E', 'separator=/t',
           '-E', f'occurrence={occurrence}', '-E', 'aggregator=,'] + extra
    for f in fields:
        cmd += ['-e', f]
    return cmd


def _num(s: pd.Series, default=0) -> pd.Series:
    return pd.to_numeric(s, errors='coerce').fillna(default)


def _convert(chunk: pd.DataFrame, capture_id: str, source: str, start_idx: int) -> pd.DataFrame:
    c = chunk
    v6 = c['ip.src'].isna() & c['ipv6.src'].notna()
    is_tcp, is_udp = c['tcp.srcport'].notna(), c['udp.srcport'].notna()
    proto = _num(c['ip.proto'].where(~v6, c['ipv6.nxt']))
    proto = proto.where(~is_tcp, 6).where(~is_udp | is_tcp, 17)
    ip_len = _num(c['ip.len']).where(~v6, _num(c['ipv6.plen']) + 40)
    l4_hdr = _num(c['tcp.hdr_len']).where(is_tcp, 0).where(~is_udp | is_tcp, 8)
    payload = _num(c['tcp.len']).where(is_tcp, (_num(c['udp.length']) - 8).clip(lower=0))
    payload = payload.where(is_tcp | is_udp, (ip_len - np.where(v6, 40, 20)).clip(lower=0))
    flags = c['tcp.flags'].fillna('0x0').map(lambda x: int(str(x), 16) & 0xFF)
    tunnel = np.where(c['gtp.teid'].notna(), 'gtpu',
                      np.where(c['vxlan.vni'].notna(), 'vxlan', np.where(c['gre.proto'].notna(), 'gre', '')))
    teid = c['gtp.teid'].map(lambda x: int(str(x), 16) if isinstance(x, str) and x.startswith('0x')
                             else (int(x) if pd.notna(x) else -1))
    out = pd.DataFrame({
        'capture_id': capture_id, 'source': source,
        'pkt_idx': np.arange(start_idx, start_idx + len(c)),
        'ts': c['frame.time_epoch'].astype('float64'),
        'src_ip': c['ip.src'].where(~v6, c['ipv6.src']).astype(str),
        'dst_ip': c['ip.dst'].where(~v6, c['ipv6.dst']).astype(str),
        'src_port': _num(c['tcp.srcport'].where(is_tcp, c['udp.srcport'])),
        'dst_port': _num(c['tcp.dstport'].where(is_tcp, c['udp.dstport'])),
        'proto': proto, 'ip_version': np.where(v6, 6, 4), 'ip_len': ip_len,
        'l4_header_len': l4_hdr, 'payload_len': payload, 'tcp_flags': flags,
        'seq': _num(c['tcp.seq_raw']), 'ack': _num(c['tcp.ack_raw']),
        'window': _num(c['tcp.window_size_value']),
        'tcp_ts_val': _num(c['tcp.options.timestamp.tsval'], -1),
        'tcp_ts_ecr': _num(c['tcp.options.timestamp.tsecr'], -1),
        'mss_option': _num(c['tcp.options.mss_val']),
        'ttl': _num(c['ip.ttl'].where(~v6, c['ipv6.hlim'])),
        'ip_id': c['ip.id'].map(lambda x: int(str(x), 16) if isinstance(x, str) else (int(x) if pd.notna(x) else 0)),
        'tunnel_type': tunnel, 'teid': teid, 'vlan_id': _num(c['vlan.id'], -1),
        'is_fragment': (_num(c['ip.flags.mf']) > 0) | (_num(c['ip.frag_offset']) > 0),
        'is_tls_ch': c['tls.handshake.type'].astype(str).str.split(',').map(lambda v: '1' in v),
        'is_quic_long': _num(c['quic.header_form']) == 1,
        'pkt_hash': -1,
    })
    return out[out['src_ip'] != 'nan']


def parse_capture_tshark(ctx: RunContext, row: dict) -> dict:
    from .step2_parse import META_COLUMNS, PACKET_SCHEMA
    cfg = ctx.cfg['step2']
    cid, source, path = row['capture_id'], row['source'], row['path']
    occ = 'l' if cfg['occurrence_last'] else 'f'
    proc = subprocess.Popen(_cmd(path, FIELDS, occ, ['-o', 'tcp.desegment_tcp_streams:FALSE']),
                            stdout=subprocess.PIPE, text=True)
    n = 0
    stats = {'tunnel': 0, 'v6': 0, 'other': 0, 'frag': 0}
    with pq.ParquetWriter(ctx.path('packets', f'{cid}.parquet'), PACKET_SCHEMA, compression='zstd') as w:
        for chunk in pd.read_csv(proc.stdout, sep='\t', names=FIELDS, dtype=str,
                                 chunksize=cfg['chunk_rows'], quoting=3):
            df = _convert(chunk, cid, source, n)
            n += len(chunk)
            stats['tunnel'] += int((df['tunnel_type'] != '').sum())
            stats['v6'] += int((df['ip_version'] == 6).sum())
            stats['other'] += int((~df['proto'].isin([6, 17])).sum())
            stats['frag'] += int(df['is_fragment'].sum())
            w.write_table(pa.Table.from_pandas(df, schema=PACKET_SCHEMA, preserve_index=False))
    if proc.wait() != 0:
        raise RuntimeError(f'tshark failed on {path}')

    five = ['frame.time_epoch', 'ip.src', 'ipv6.src', 'ip.dst', 'ipv6.dst',
            'tcp.srcport', 'udp.srcport', 'tcp.dstport', 'udp.dstport']
    meta = []

    def rows(display_filter: str, extra_fields: list[str], occurrence: str) -> pd.DataFrame:
        out = subprocess.run(_cmd(path, five + extra_fields, occurrence, ['-Y', display_filter]),
                             capture_output=True, text=True, check=True).stdout
        recs = [ln.split('\t') for ln in out.splitlines() if ln]
        return pd.DataFrame(recs, columns=five + extra_fields).replace('', np.nan)

    def base(r) -> dict:
        tcp = pd.notna(r['tcp.srcport'])
        return {'capture_id': cid, 'ts': float(r['frame.time_epoch']),
                'src_ip': r['ip.src'] if pd.notna(r['ip.src']) else r['ipv6.src'],
                'dst_ip': r['ip.dst'] if pd.notna(r['ip.dst']) else r['ipv6.dst'],
                'src_port': int(r['tcp.srcport'] if tcp else r['udp.srcport']),
                'dst_port': int(r['tcp.dstport'] if tcp else r['udp.dstport']),
                'proto': 6 if tcp else 17}

    sni_field = 'tls.handshake.extensions_server_name'
    for _, r in rows('tls.handshake.type == 1', [sni_field], occ).iterrows():
        if pd.notna(r[sni_field]):
            b = base(r)
            meta.append({**b, 'kind': 'tls_sni' if b['proto'] == 6 else 'quic_sni',
                         'name': str(r[sni_field]).lower(), 'answer_ip': '', 'cname': '', 'ttl': -1})
    dns_fields = ['dns.qry.name', 'dns.a', 'dns.aaaa', 'dns.cname', 'dns.resp.ttl']
    for _, r in rows('dns.flags.response == 1 && !mdns', dns_fields, 'a').iterrows():
        if pd.isna(r['dns.qry.name']):
            continue
        b = base(r)
        qname = str(r['dns.qry.name']).split(',')[0].lower()
        ttls = [int(t) for t in str(r['dns.resp.ttl']).split(',') if t.isdigit()] or [-1]
        ips = [x for f in ('dns.a', 'dns.aaaa') if pd.notna(r[f]) for x in str(r[f]).split(',')]
        for ip in ips:
            meta.append({**b, 'kind': 'dns_answer', 'name': qname, 'answer_ip': ip, 'cname': '',
                         'ttl': min(ttls)})
        if pd.notna(r['dns.cname']):
            for cn in str(r['dns.cname']).split(','):
                meta.append({**b, 'kind': 'dns_answer', 'name': qname, 'answer_ip': '',
                             'cname': cn.lower(), 'ttl': min(ttls)})
    mdf = pd.DataFrame(meta, columns=META_COLUMNS)
    mdf.to_parquet(ctx.path('handshake_meta', f'{cid}.parquet'), index=False)
    return {'capture_id': cid, 'source': source, 'n_frames': n, 'n_packets': n,
            'pct_tunnelled': 100.0 * stats['tunnel'] / max(n, 1), 'pct_ipv6': 100.0 * stats['v6'] / max(n, 1),
            'pct_non_tcp_udp': 100.0 * stats['other'] / max(n, 1), 'n_fragments': stats['frag'],
            'n_sni': int((mdf['kind'] != 'dns_answer').sum()),
            'n_dns_answers': int((mdf['kind'] == 'dns_answer').sum()), 'decode_drops': {}}
