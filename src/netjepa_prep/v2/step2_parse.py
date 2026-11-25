"""Step 2 — packet parsing, tunnel decapsulation, handshake metadata.

Per capture:
  packets/<capture_id>.parquet          one row per (inner) IP packet, capture order
  handshake_meta/<capture_id>.parquet   SNI / DNS events (labelling only)
and a merged handshake_meta.parquet plus reports/step2_parse.csv.

Size definition used everywhere downstream: ``payload_len`` = transport payload
bytes (TCP: IP length - IP header - TCP header; UDP: UDP length - 8)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import RunContext, run_per_capture
from .decode import PACKET_COLUMNS, Decoder
from .handshake import QuicSniExtractor, TlsSniExtractor, parse_dns_response
from .pcapio import read_packets
from .step1_inventory import usable_captures

PACKET_SCHEMA = pa.schema([
    ('capture_id', pa.string()), ('source', pa.string()), ('pkt_idx', pa.int64()),
    ('ts', pa.float64()), ('src_ip', pa.string()), ('dst_ip', pa.string()),
    ('src_port', pa.int32()), ('dst_port', pa.int32()), ('proto', pa.int16()),
    ('ip_version', pa.int8()), ('ip_len', pa.int32()), ('l4_header_len', pa.int16()),
    ('payload_len', pa.int32()), ('tcp_flags', pa.int16()), ('seq', pa.int64()),
    ('ack', pa.int64()), ('window', pa.int32()), ('tcp_ts_val', pa.int64()),
    ('tcp_ts_ecr', pa.int64()), ('mss_option', pa.int32()), ('ttl', pa.int16()),
    ('ip_id', pa.int32()), ('tunnel_type', pa.string()), ('teid', pa.int64()),
    ('vlan_id', pa.int32()), ('is_fragment', pa.bool_()), ('is_tls_ch', pa.bool_()),
    ('is_quic_long', pa.bool_()), ('pkt_hash', pa.int64()),
])
META_COLUMNS = ['capture_id', 'ts', 'src_ip', 'src_port', 'dst_ip', 'dst_port', 'proto',
                'kind', 'name', 'answer_ip', 'cname', 'ttl']


def _flush(writer: pq.ParquetWriter, cols: dict, capture_id: str, source: str, start_idx: int) -> None:
    n = len(cols['ts'])
    if not n:
        return
    data = {'capture_id': [capture_id] * n, 'source': [source] * n,
            'pkt_idx': list(range(start_idx, start_idx + n))}
    data.update(cols)
    writer.write_table(pa.Table.from_pydict(data, schema=PACKET_SCHEMA))
    for v in cols.values():
        v.clear()


def parse_capture_python(ctx: RunContext, row: dict) -> dict:
    cfg = ctx.cfg['step2']
    cid, source = row['capture_id'], row['source']
    dec = Decoder(cfg['decap'], cfg['gtpu_port'], cfg['vxlan_port'])
    tls = TlsSniExtractor(cfg['sni_max_bytes'])
    quic = QuicSniExtractor() if cfg['quic_sni'] else None
    meta: list[dict] = []
    cols = {c: [] for c in PACKET_COLUMNS}
    names = PACKET_COLUMNS
    out = ctx.path('packets', f'{cid}.parquet')
    n = n_frames = n_tunnel = n_v6 = n_other = n_frag = 0

    def event(r, kind, name, answer_ip='', cname='', ttl=-1):
        meta.append({'capture_id': cid, 'ts': r[0], 'src_ip': r[1], 'src_port': r[3],
                     'dst_ip': r[2], 'dst_port': r[4], 'proto': r[5], 'kind': kind,
                     'name': name, 'answer_ip': answer_ip, 'cname': cname, 'ttl': ttl})

    with pq.ParquetWriter(out, PACKET_SCHEMA, compression='zstd') as writer:
        for ts, buf, linktype, _orig in read_packets(row['path']):
            n_frames += 1
            res = dec.decode(ts, buf, linktype)
            if res is None:
                continue
            r, payload = res
            for name, v in zip(names, r):
                cols[name].append(v)
            n += 1
            proto = r[5]
            n_tunnel += bool(r[19])
            n_v6 += r[6] == 6
            n_other += proto not in (6, 17)
            n_frag += r[22]
            if payload:
                if proto == 6:
                    key = (r[1], r[3], r[2], r[4])
                    sni = tls.feed(key, r[11], payload, r[23])
                    if sni:
                        event(r, 'tls_sni', sni)
                    elif r[3] == 53 and len(payload) > 2:
                        for a in parse_dns_response(payload[2:]):
                            event(r, 'dns_answer', **a)
                elif proto == 17:
                    if r[3] == 53:
                        for a in parse_dns_response(payload):
                            event(r, 'dns_answer', **a)
                    elif quic is not None and r[24]:
                        sni = quic.feed((r[1], r[3], r[2], r[4]), payload)
                        if sni:
                            event(r, 'quic_sni', sni)
            if len(cols['ts']) >= cfg['chunk_rows']:
                _flush(writer, cols, cid, source, n - len(cols['ts']))
        _flush(writer, cols, cid, source, n - len(cols['ts']))

    mdf = pd.DataFrame(meta, columns=META_COLUMNS)
    mdf.to_parquet(ctx.path('handshake_meta', f'{cid}.parquet'), index=False)
    rep = {'capture_id': cid, 'source': source, 'n_frames': n_frames, 'n_packets': n,
           'pct_tunnelled': 100.0 * n_tunnel / max(n, 1), 'pct_ipv6': 100.0 * n_v6 / max(n, 1),
           'pct_non_tcp_udp': 100.0 * n_other / max(n, 1), 'n_fragments': int(n_frag),
           'n_sni': int((mdf['kind'] != 'dns_answer').sum()),
           'n_dns_answers': int((mdf['kind'] == 'dns_answer').sum()),
           'decode_drops': dict(dec.stats)}
    return rep


def _parse_one(ctx: RunContext, row: dict) -> dict:
    if ctx.cfg['step2']['extractor'] == 'tshark':
        from .tshark_backend import parse_capture_tshark
        return parse_capture_tshark(ctx, row)
    return parse_capture_python(ctx, row)


def run(ctx: RunContext) -> pd.DataFrame:
    caps = usable_captures(ctx)
    if ctx.cfg['step2']['extractor'] == 'python' and ctx.cfg['step2']['quic_sni']:
        import importlib.util
        if importlib.util.find_spec('cryptography') is None:
            ctx.log.warning('step2: `cryptography` not installed — QUIC SNI will not be extracted')
    reports = run_per_capture(_parse_one, ctx, caps.to_dict('records'))
    rep = pd.DataFrame(reports)
    rep['decode_drops'] = rep['decode_drops'].astype(str)
    rep.to_csv(ctx.report('step2_parse.csv'), index=False)

    metas = [pd.read_parquet(ctx.path('handshake_meta', f'{c}.parquet')) for c in caps['capture_id']]
    merged = pd.concat(metas, ignore_index=True) if metas else pd.DataFrame(columns=META_COLUMNS)
    merged.to_parquet(ctx.path('handshake_meta.parquet'), index=False)
    ctx.log.info('step2: %d captures, %d packets, %d SNI events, %d DNS answers',
                 len(rep), int(rep['n_packets'].sum()), int(rep['n_sni'].sum()),
                 int(rep['n_dns_answers'].sum()))
    return rep


def packet_path(ctx: RunContext, stage: str, capture_id: str) -> Path:
    return ctx.resolve(stage, f'{capture_id}.parquet')
