"""Shared fixtures for the guard tests (READ-ONLY, see README.md)."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests' / 'netjepa_prep' / 'v2'))

import make_synthetic_pcaps as syn  # noqa: E402
import v2_harness  # noqa: E402


def guard_capture(i: int, cls: str) -> list:
    """One synthetic single-app capture: a TLS app flow, a DNS lookup and a UDP flow."""
    sni = 'test.example' if cls == 'web' else 'media.app.example'
    t = syn.Tcp(sport=40000 + i, t0=1000.0 + i).handshake()
    t.send('c', syn.tls_record(syn.client_hello(sni))).ack('s')
    base = 250 if cls == 'web' else 1100
    for k in range(6 + i % 5):
        t.send('s', bytes([k]) * (base + 5 * i + 10 * k)).send('c', b'\x09' * (60 + i))
    app = t.fin().pkts
    dns = syn.udp_flow(s='8.8.8.8', sport=5000 + i, dport=53, t0=999.0 + i, sizes=(40, 90), dirs=[1, -1])
    other = syn.udp_flow(sport=52000 + i, dport=40000, t0=1001.0 + i, sizes=(200,) * (10 + i % 3), dirs=None)
    return app + dns + other


@pytest.fixture
def pipeline_factory(tmp_path_factory):
    """pipeline_factory() -> a fresh v2_harness pipeline in its own directory."""
    return lambda: v2_harness.make_pipeline(tmp_path_factory.mktemp('guard'))


@pytest.fixture(scope='module')
def synthetic_run_dir(tmp_path_factory):
    """A Steps 1-7 run on 24 synthetic captures of two classes and two sources."""
    caps = {}
    for i in range(24):
        cls = 'web' if i % 2 == 0 else 'vod'
        caps[f'{cls}_{i:02d}'] = (guard_capture(i, cls), 'srca' if i % 4 < 2 else 'srcb')
    run = v2_harness.make_pipeline(tmp_path_factory.mktemp('guardrun'))(
        caps, steps='1-7', class_map={'web': 'web_browsing', 'vod': 'video_on_demand'},
        overrides=['step5.dominance.enabled=false', 'step7.pretrain_min_pkts=2'])
    return run.ctx.run_dir
