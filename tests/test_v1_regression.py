"""v1 must keep producing byte-identical tensors.

A fixed Wireshark-style packet CSV (the 5G dataset's export format) is pushed
through v1's own code path — parse_csv -> extract_flows -> extract_rtt ->
per-capture host stats -> compute_packet_sequence / compute_flow_context — and
the resulting tensors are hashed. The hash was recorded before preprocessing v2
was added (tests/golden/v1_sample.sha256); any change to v1 behaviour breaks it.

Regenerate ONLY for an intentional v1 change:
    python tests/test_v1_regression.py --update
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
GOLDEN = Path(__file__).resolve().parent / 'golden' / 'v1_sample.sha256'

CLIENT = '10.215.173.1'


def sample_csv(path: Path) -> Path:
    """Deterministic capture: 3 TCP/TLS flows, 2 UDP flows, an idle-timeout
    split, and Info strings in the forms v1's parser handles."""
    rng = np.random.RandomState(7)
    rows, t, no = [], 0.0, 0

    def add(src, dst, proto, length, info, dt):
        nonlocal t, no
        t += dt
        no += 1
        rows.append(f'"{no}","{t:.6f}","{src}","{dst}","{proto}","{length}","{info}"')

    for k, server in enumerate(['45.57.41.1', '23.246.46.167', '146.75.50.133']):
        sp = 33420 + k
        add(CLIENT, server, 'TCP', 60, f'{sp}  >  443 [SYN] Seq=0 Win=65535 Len=0 MSS=1460', 0.5)
        add(server, CLIENT, 'TCP', 48, f'443  >  {sp} [SYN, ACK] Seq=0 Ack=1 Win=1024 Len=0 MSS=1460', 0.03 + 0.01 * k)
        add(CLIENT, server, 'TCP', 40, f'{sp}  >  443 [ACK] Seq=1 Ack=1 Win=88064 Len=0', 0.001)
        for j in range(20 + 30 * k):
            up = rng.rand() < 0.3
            length = int(rng.randint(40, 1500))
            src, dst = (CLIENT, server) if up else (server, CLIENT)
            ports = f'{sp}  >  443' if up else f'443  >  {sp}'
            add(src, dst, 'TCP', length, f'{ports} [PSH, ACK] Seq={j} Ack=1 Win=1024 Len={length - 40}',
                float(rng.exponential(0.02)))
        add(CLIENT, server, 'TCP', 40, f'{sp}  >  443 [FIN, ACK] Seq=9 Ack=9 Win=1024 Len=0', 0.01)
    for k in range(2):
        server, sp = '144.195.34.97', 47018 + k
        for j in range(15):
            if k == 1 and j == 8:
                t += 45.0                                # > 30 s idle: v1 splits the flow here
            up = j % 3 == 0
            src, dst = (CLIENT, server) if up else (server, CLIENT)
            ports = f'{sp}  >  8801' if up else f'8801  >  {sp}'
            length = int(rng.randint(100, 1300))
            add(src, dst, 'UDP', length, f'{ports} Len={length - 28}', float(rng.exponential(0.015)))
    path.write_text('"No.","Time","Source","Destination","Protocol","Length","Info"\n' + '\n'.join(rows) + '\n')
    return path


def v1_digest(csv_path: Path) -> tuple[str, int]:
    from netjepa.data.features import compute_flow_context, compute_packet_sequence, compute_src_host_stats
    from netjepa.data.flow_builder import extract_flows
    from netjepa.data.parser import parse_csv
    from netjepa.data.rtt import extract_rtt

    flows, _ = extract_flows(parse_csv(csv_path, 'Netflix', 'video_on_demand'), 'Netflix',
                             'video_on_demand', 'sample.csv')
    for fl in flows:
        fl['rtt'], fl['rtt_valid'] = extract_rtt(fl['packets'], fl['client_ip'])
    stats = compute_src_host_stats(flows)
    h = hashlib.sha256()
    for fl in flows:
        seq, mask = compute_packet_sequence(fl['packets'], fl['client_ip'], fl['rtt'], fl['rtt_valid'])
        ctx = compute_flow_context(fl['packets'], fl['client_ip'], fl['rtt'], fl['rtt_valid'], stats)
        assert seq.shape == (64, 9) and mask.shape == (64,) and ctx.shape == (15,)
        for arr in (seq, mask, ctx):
            h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest(), len(flows)


def test_v1_output_unchanged(tmp_path):
    digest, n_flows = v1_digest(sample_csv(tmp_path / 'sample.csv'))
    want_digest, want_flows = GOLDEN.read_text().split()
    assert n_flows == int(want_flows)
    assert digest == want_digest, 'v1 preprocessing output changed'


def test_v2_did_not_touch_v1_sources():
    """v1 modules must not import anything from the v2 packages."""
    for rel in ('netjepa/data', 'netjepa/model', 'netjepa/training', 'netjepa/loss'):
        for f in (ROOT / 'src' / rel).glob('*.py'):
            text = f.read_text()
            assert 'preprocessing_v2' not in text and 'data_v2' not in text, f


if __name__ == '__main__':
    import tempfile
    d, n = v1_digest(sample_csv(Path(tempfile.mkdtemp()) / 'sample.csv'))
    if '--update' in sys.argv:
        GOLDEN.write_text(f'{d} {n}\n')
    print(d, n)
