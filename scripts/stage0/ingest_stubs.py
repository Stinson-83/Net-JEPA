"""Stage 0g: one ingest stub per candidate source. Each reads ONE sample file and reports
link type / record format, max packet size vs a 1500-byte MTU, a handshake-RTT distribution
(or the closest observable proxy) and whether host context can be reconstructed.

Usage: PYTHONPATH=src .venv/bin/python -I scripts/stage0/ingest_stubs.py
Samples live in data/raw/new_sources/<source>/ (git-ignored). Sources without a sample report
why (see ACCESS); nothing account-gated is downloaded.
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NEW = ROOT / 'data' / 'raw' / 'new_sources'

ACCESS = {
    'loria_cloud_gaming_vr': 'public page (cloud-gaming-traces.lhs.loria.fr), pcaps in tar.gz (browsing 21 MB ... '
                             'cloud_gaming 35 GB); BLOCKED here: the site TLS certificate has expired (curl exit 60), '
                             'not bypassed',
    'purdue_vca_pam2026': 'public zip (2.6 GB) at cs.purdue.edu/homes/fahmy/datasets/VCAPurdue; one experiment '
                          'read by HTTP range requests (scripts/stage0/remote_zip.py)',
    'polito_rtc': 'trace zip behind a Google Form (forms.gle link on smartdata.polito.it) -> NEEDS REGISTRATION',
    'utmobilenet21': 'tcbench cannot auto-download; the original archive is a manual download from the authors '
                     '(link not confirmed) -> NOT FETCHED, needs a manual download',
    'mirage_2019_22': 'download instructions sent by e-mail after a request form (traffic.comics.unina.it) -> '
                      'NEEDS REGISTRATION',
    'cesnet_quic22': 'public Zenodo 7409924 (CC BY 4.0, one 21 GB zip); first 8 MB of one day read by range request',
    'itc_net_mingledapp': 'public Mendeley (CC BY 4.0; Iraq part 46 RAR files, 6.4 GB) but file downloads return a '
                          'Cloudflare bot challenge to scripted clients; also needs a RAR extractor (none installed) '
                          '-> manual browser download needed',
}


def _q(x):
    x = np.asarray(x, float)
    return {'n': int(len(x)), 'p10': round(float(np.percentile(x, 10)), 2), 'p50': round(float(np.median(x)), 2),
            'p90': round(float(np.percentile(x, 90)), 2)} if len(x) else {'n': 0}


def purdue(path):
    """Packet CSV per direction: time, src, dst, ports, protocol, size (frame bytes), RTP fields."""
    ins = pd.read_csv(path)
    out = pd.read_csv(str(path).replace('inbound_traffic_buffer_in', 'outbound_traffic_buffer_in'))
    df = pd.concat([ins, out]).sort_values('time')
    client = out.src.mode().iloc[0]
    df['key'] = [tuple(sorted([(a, b), (c, d)])) + (p,) for a, b, c, d, p in
                 zip(df.src, df.src_port, df.dst, df.dst_port, df.protocol)]
    gaps = []
    for _, f in df[df.protocol == 6].groupby('key'):
        up = f[f.src == client].time; dn = f[f.src != client].time
        if len(up) and len(dn) and dn.min() > up.min():
            gaps.append((dn.min() - up.min()) * 1e3)
    flows = df.groupby('key').time.agg(['min', 'max'])
    starts = np.sort(flows['min'].values)
    conc = [int(((starts < s) & (starts >= s - 60)).sum()) for s in starts]
    return {
        'format': 'packet CSV per direction (no link type recorded; sizes are Ethernet frame lengths: min '
                  f'{int(df["size"].min())})',
        'max_size': int(df['size'].max()), 'share_gt_1514': round(float((df['size'] > 1514).mean()), 4),
        'tcp_flags_available': False,
        'handshake_rtt_ms_proxy (first client pkt -> first server pkt, TCP flows)': _q(gaps),
        'clients': int(df.src.isin([client]).any()), 'client': 'single lab client', 'flows': int(len(flows)),
        'prior_flows_in_60s_per_flow': _q(conc),
        'host_context': 'yes for the single lab client, but one VCA (+ injected background) per capture: '
                        'context is trivially that app; IPs anonymised',
        'protocols': df.protocol.value_counts().to_dict(), 'rtp_fields': True,
    }


def cesnet(path):
    import zlib
    raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(Path(path).read_bytes())   # truncated gzip
    raw = raw[:raw.rfind(b'\n')]                       # the sample is a truncated head of one day
    df = pd.read_csv(io.BytesIO(raw))
    ppi = df.PPI.map(json.loads)
    sizes = np.concatenate([np.array(p[2]) for p in ppi])
    first_rtt = [p[0][1] for p in ppi if len(p[0]) > 1 and p[1][0] == 1 and p[1][1] == -1]
    by_src = df.groupby('SRC_IP').size()
    return {
        'format': 'flow CSV (one QUIC flow per row; PPI = first 30 packets: [IAT ms, dir, size]); no pcap',
        'rows_in_sample': int(len(df)), 'max_ppi_size': int(sizes.max()),
        'share_gt_1500': round(float((sizes > 1500).mean()), 4),
        'handshake_rtt_ms_proxy (PPI IAT of 1st server packet after 1st client packet)': _q(first_rtt),
        'distinct_src_ip': int(by_src.size), 'flows_per_src_ip': _q(by_src.values),
        'host_context': 'partial: SRC_IP is present, so flows can be grouped per client, but only QUIC flows on '
                        'a backbone link are recorded (no TCP/UDP neighbours) -> context is incomplete; '
                        'pretraining / drift only, as planned',
        'labels': f"APP ({df.APP.nunique()} in sample), CATEGORY; derived from SNI",
    }


SAMPLES = {
    'purdue_vca_pam2026': (purdue, NEW / 'purdue' / 'zoom_5_64_60_5M_1_inbound_traffic_buffer_in.csv'),
    'cesnet_quic22': (cesnet, NEW / 'cesnet_quic22' / 'flows-20221119.head.csv.gz'),
}

if __name__ == '__main__':
    for name, access in ACCESS.items():
        print(f'== {name}\n   access: {access}')
        if name in SAMPLES and SAMPLES[name][1].exists():
            fn, p = SAMPLES[name]
            print(f'   sample: {p.relative_to(ROOT)}')
            for k, v in fn(p).items():
                print(f'   {k}: {v}')
        else:
            print('   sample: none')
