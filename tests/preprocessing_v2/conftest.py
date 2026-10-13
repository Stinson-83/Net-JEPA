"""Shared fixtures: build synthetic captures and run pipeline steps on them."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from netjepa.preprocessing_v2.cli import parse_steps, run_steps  # noqa: E402
from netjepa.preprocessing_v2.config import RunContext, load_config  # noqa: E402

import make_synthetic_pcaps as syn  # noqa: E402

DOMAINS = {
    'classes': {
        'web_browsing': {'main': ['test.example', 'split.example'], 'helper': ['stats.test.example']},
        'video_on_demand': {'main': ['*.app.example', 'quic.example']},
    },
    'background': ['*.telemetry.example'],
}


class Run:
    def __init__(self, ctx: RunContext):
        self.ctx = ctx

    def packets(self, cid: str, stage: str = 'packets_flow') -> pd.DataFrame:
        return pd.read_parquet(self.ctx.resolve(stage, f'{cid}.parquet'))

    def read(self, *parts: str) -> pd.DataFrame:
        return pd.read_parquet(self.ctx.resolve(*parts))

    @property
    def manifest(self) -> pd.DataFrame:
        return self.read('manifest.parquet')

    def cid(self, name: str) -> str:
        m = self.manifest
        return m.loc[m['path'].map(lambda p: Path(p).stem) == name, 'capture_id'].iloc[0]


def make_pipeline(tmp_path):
    """run(captures, steps, overrides, class_map) -> Run.
    ``captures``: {file_stem: packets} or {file_stem: (packets, source)}."""
    def run(captures: dict, steps: str = '1-4', overrides=(), class_map=None, domains=DOMAINS,
            linktypes=None) -> Run:
        raw = tmp_path / 'raw'
        sources: dict = {}
        for name, val in captures.items():
            pkts, source = val if isinstance(val, tuple) else (val, 'srca')
            syn.write(raw / source / f'{name}.pcap', pkts, (linktypes or {}).get(name))
            sources.setdefault(source, {'root': source, 'class_map': class_map or {'': 'web_browsing'},
                                        'mixed_apps': False})
        dom = tmp_path / 'domains.yaml'
        dom.write_text(yaml.safe_dump(domains))
        user = {'paths': {'raw': str(raw), 'out': str(tmp_path / 'out')}, 'workers': 1,
                'run_id': 'test', 'step5': {'domains': str(dom)}}
        cfg_file = tmp_path / 'cfg.yaml'
        cfg_file.write_text(yaml.safe_dump(user))
        cfg = load_config(cfg_file, list(overrides))
        cfg['sources'] = sources                      # replace, not merge, the default sources
        ctx = RunContext.create(cfg)
        run_steps(ctx, parse_steps(steps))
        return Run(ctx)
    return run


@pytest.fixture
def pipeline(tmp_path):
    return make_pipeline(tmp_path)
