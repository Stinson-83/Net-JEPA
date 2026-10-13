"""Cross-checks against external tools (not part of the pipeline itself).

  * tshark   — packet count, per-packet payload sizes, and the retransmission /
               out-of-order counts of tcp.analysis vs Step 3's flags
  * NFStream — number of bidirectional flows with matching timeouts

Both are optional; a missing tool is reported and skipped. Differences are
expected to be small, not zero (e.g. tshark reassembles IP fragments, NFStream
has no FIN/RST termination)."""
from __future__ import annotations

import json
import shutil
import subprocess

import pandas as pd

from .config import RunContext


def crosscheck(ctx: RunContext, capture_id: str) -> dict:
    row = pd.read_parquet(ctx.resolve('manifest.parquet')).set_index('capture_id').loc[capture_id]
    out: dict = {'capture_id': capture_id}
    pk = pd.read_parquet(ctx.resolve('packets', f'{capture_id}.parquet'))
    out['v2'] = {'n_packets': int(len(pk)), 'payload_bytes': int(pk['payload_len'].sum())}
    clean_path = ctx.resolve('packets_clean', f'{capture_id}.parquet')
    if clean_path.is_file():
        cl = pd.read_parquet(clean_path, columns=['is_retx', 'is_ooo', 'sub_idx'])
        cl = cl[cl['sub_idx'] == 0]
        out['v2'].update(n_retx=int(cl['is_retx'].sum()), n_ooo=int(cl['is_ooo'].sum()))
    flows_path = ctx.resolve('flows', f'{capture_id}.parquet')
    if flows_path.is_file():
        out['v2']['n_flows'] = int(len(pd.read_parquet(flows_path)))

    if shutil.which('tshark'):
        def count(display_filter: str) -> int:
            res = subprocess.run(['tshark', '-r', row['path'], '-n', '-Y', display_filter, '-T', 'fields',
                                  '-e', 'frame.number'], capture_output=True, text=True, check=True)
            return len(res.stdout.split())
        sizes = subprocess.run(['tshark', '-r', row['path'], '-n', '-o', 'tcp.desegment_tcp_streams:FALSE',
                                '-Y', 'tcp || udp', '-T', 'fields', '-E', 'occurrence=l',
                                '-e', 'tcp.len', '-e', 'udp.length'], capture_output=True, text=True, check=True)
        total = 0
        for line in sizes.stdout.splitlines():
            tcp_len, _, udp_len = line.partition('\t')
            total += int(tcp_len) if tcp_len else max(int(udp_len or 8) - 8, 0)
        out['tshark'] = {'n_packets': count('ip || ipv6'), 'payload_bytes': total,
                         'n_retx': count('tcp.analysis.retransmission || tcp.analysis.fast_retransmission'),
                         'n_ooo': count('tcp.analysis.out_of_order')}
    else:
        out['tshark'] = 'not installed'

    try:
        from nfstream import NFStreamer
        s4 = ctx.cfg['step4']
        n = sum(1 for _ in NFStreamer(source=row['path'], idle_timeout=int(s4['idle_timeout_s']),
                                      active_timeout=int(s4['active_timeout_s'])))
        out['nfstream'] = {'n_flows': n}
    except ImportError:
        out['nfstream'] = 'not installed'

    ctx.report(f'crosscheck_{capture_id}.json').write_text(json.dumps(out, indent=2))
    ctx.log.info('crosscheck %s:\n%s', capture_id, json.dumps(out, indent=2))
    return out
