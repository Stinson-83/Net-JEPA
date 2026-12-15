"""Stage 2 item 5: convert the Purdue VCA dataset (PAM 2026, packet CSVs) to pcaps for the v2 pipeline.

Source: https://www.cs.purdue.edu/homes/fahmy/datasets/VCAPurdue/pam2026.zip (public).
Layout: pam2026/<VCA>/<scenario>/<experiment>/{outbound,inbound}_traffic_buffer_{in,out}.csv.
A network emulator's buffer sits between the client and the Internet, so the CLIENT-SIDE view is
  outbound_traffic_buffer_in.csv   (packets the client sends, before the buffer)
  inbound_traffic_buffer_out.csv   (packets the client receives, after the buffer)
which is what is converted (the VLC captures are client-side too). Experiments without
inbound_traffic_buffer_out.csv are skipped and counted.

Each CSV row: time, src, dst, src_port, dst_port, protocol, size (Ethernet frame bytes), RTP fields.
Written per packet (classic pcap, LINKTYPE_RAW = 101, microsecond timestamps):
  IPv4 header, total length = size - 14 (Ethernet header), IP id incrementing per direction;
  UDP header (length = IP length - 20) or TCP header (20 bytes, ACK only: the CSV has no TCP flags,
  so SYN / FIN / RST / PSH are never set; sequence numbers advance by the payload length) or an
  8-byte ICMP header. Only headers are stored (caplen = headers, orig_len = IP length): payload
  bytes are not in the dataset and the v2 features never read them.
Addresses are the dataset's anonymised ones (rule 1: features never see them; Step 5 may use them).

Usage: .venv/bin/python -I scripts/stage2/purdue_to_pcap.py ZIP OUT_DIR [--limit N]
Writes OUT_DIR/<VCA>/<scenario>/<experiment>.pcap and OUT_DIR/conversion_report.json.
"""
from __future__ import annotations

import io
import ipaddress
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

UP, DOWN = 'outbound_traffic_buffer_in.csv', 'inbound_traffic_buffer_out.csv'


def _ip4(a: str) -> bytes:
    return ipaddress.IPv4Address(a).packed


def _csum(h: bytes) -> int:
    s = sum(struct.unpack('!10H', h))
    s = (s >> 16) + (s & 0xFFFF)
    s += s >> 16
    return ~s & 0xFFFF


def write_pcap(df: pd.DataFrame, out: Path) -> dict:
    df = df.sort_values('time', kind='stable')
    buf = io.BytesIO()
    buf.write(struct.pack('<IHHiIII', 0xA1B2C3D4, 2, 4, 0, 0, 65535, 101))
    ipid, seq = {}, {}
    n_small = 0
    for t, s, d, sp, dp, pr, size in zip(df.time.to_numpy(), df.src.to_numpy(), df.dst.to_numpy(),
                                         df.src_port.to_numpy(), df.dst_port.to_numpy(),
                                         df.protocol.to_numpy(), df['size'].to_numpy()):
        l4 = {6: 20, 17: 8, 1: 8}.get(int(pr), 0)
        iplen = int(size) - 14
        if iplen < 20 + l4:
            iplen, n_small = 20 + l4, n_small + 1
        key = (s, d)
        ipid[key] = (ipid.get(key, 0) + 1) & 0xFFFF
        hdr = struct.pack('!BBHHHBBH4s4s', 0x45, 0, iplen, ipid[key], 0x4000, 64, int(pr), 0, _ip4(s), _ip4(d))
        hdr = hdr[:10] + struct.pack('!H', _csum(hdr)) + hdr[12:]
        if pr == 17:
            l4h = struct.pack('!HHHH', int(sp), int(dp), iplen - 20, 0)
        elif pr == 6:
            fk = (s, int(sp), d, int(dp))
            sq = seq.get(fk, 1)
            seq[fk] = (sq + iplen - 40) & 0xFFFFFFFF
            l4h = struct.pack('!HHIIBBHHH', int(sp), int(dp), sq, 0, 0x50, 0x10, 65535, 0, 0)
        elif pr == 1:
            l4h = struct.pack('!BBHI', 8, 0, 0, 0)
        else:
            l4h = b''
        pkt = hdr + l4h
        sec = int(t)
        usec = int(round((t - sec) * 1e6))
        if usec >= 1_000_000:
            sec, usec = sec + 1, usec - 1_000_000
        buf.write(struct.pack('<IIII', sec, usec, len(pkt), iplen))
        buf.write(pkt)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buf.getvalue())
    return {'packets': int(len(df)), 'padded_small': n_small}


def main(zpath: str, out_dir: str, limit: int | None = None) -> None:
    out_dir = Path(out_dir)
    z = zipfile.ZipFile(zpath)
    names = set(z.namelist())
    exps = sorted({n.rsplit('/', 1)[0] for n in names if n.endswith('/' + UP)})
    rep = {'experiments': len(exps), 'converted': 0, 'skipped_no_inbound_out': [], 'packets': 0,
           'padded_small': 0, 'max_size': 0, 'share_size_gt_1514': 0.0, 'per_vca': {}}
    n_gt = 0
    for i, e in enumerate(exps[:limit] if limit else exps):
        parts = e.split('/')                       # pam2026 / VCA / scenario / experiment
        if e + '/' + DOWN not in names:
            rep['skipped_no_inbound_out'].append(e)
            continue
        up = pd.read_csv(z.open(e + '/' + UP))
        dn = pd.read_csv(z.open(e + '/' + DOWN))
        df = pd.concat([up, dn], ignore_index=True)
        r = write_pcap(df, out_dir / parts[1] / parts[2] / f'{parts[3]}.pcap')
        rep['converted'] += 1
        rep['packets'] += r['packets']
        rep['padded_small'] += r['padded_small']
        rep['max_size'] = max(rep['max_size'], int(df['size'].max()))
        n_gt += int((df['size'] > 1514).sum())
        v = rep['per_vca'].setdefault(parts[1], {})
        v[parts[2]] = v.get(parts[2], 0) + 1
        if i % 200 == 0:
            print(f'{i}/{len(exps)} {e}', flush=True)
    rep['share_size_gt_1514'] = n_gt / max(rep['packets'], 1)
    if 'pam2026/ip_company_map.csv' in names:
        (out_dir / 'ip_company_map.csv').write_bytes(z.read('pam2026/ip_company_map.csv'))
    rep['n_skipped'] = len(rep['skipped_no_inbound_out'])
    (out_dir / 'conversion_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'skipped_no_inbound_out'}, indent=1))


if __name__ == '__main__':
    lim = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
    main(sys.argv[1], sys.argv[2], lim)
