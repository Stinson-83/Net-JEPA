"""Stage 5 (exploratory): derived runs with binary labels, video_conferencing vs other.

  VLC    s5_vlc_vcbin     (parent s2_vlc_e7bafeb6): VC app flows -> 'video_conferencing';
                          video_on_demand / web_browsing app flows -> 'other'; audio_streaming /
                          metaverse app flows -> uncertain (left out).
  Purdue s5_purdue_vcbin  (parent purdue4_s4): every VCA app flow -> 'video_conferencing'; the Step 5
                          'Background' (non-VCA) flows of TCPBackground / UDPBackground captures ->
                          'other' (app group, confidence high, label_source 'scenario_background');
                          other background flows unchanged (not in the pools).
Each run: derived with Step 7 only, its flow_labels.parquet rewritten, Step 7 re-run with the
parent's config (frozen folds unchanged). Features, flows and folds are the parent's.

Usage: PYTHONPATH=src .venv/bin/python scripts/stage5/make_vcbin_runs.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path('data/processed_v2')
PY = sys.executable


def cli(*args):
    subprocess.run([PY, '-m', 'netjepa_prep.v2.cli', 'run', *args], check=True,
                   env={'PYTHONPATH': 'src', 'PATH': '/usr/bin:/bin'})


def scenario(man: pd.DataFrame) -> pd.Series:
    return man.set_index('capture_id').path.map(lambda p: Path(p).parts[4] if len(Path(p).parts) > 5 else '')


def relabel_vlc(fl: pd.DataFrame, parent: Path) -> pd.DataFrame:
    app = fl.label_group == 'app'
    vc, oth = app & (fl.label == 'video_conferencing'), app & fl.label.isin(['video_on_demand', 'web_browsing'])
    fl.loc[oth, 'label'] = 'other'
    drop = app & ~vc & ~oth
    fl.loc[drop, ['label_group', 'label']] = ['uncertain', None]
    return fl


def relabel_purdue(fl: pd.DataFrame, parent: Path) -> pd.DataFrame:
    scen = fl.capture_id.map(scenario(pd.read_parquet(parent / 'manifest.parquet')))
    app = fl.label_group == 'app'
    fl.loc[app, 'label'] = 'video_conferencing'
    neg = (fl.label_group == 'background') & scen.isin(['TCPBackground', 'UDPBackground'])
    fl.loc[neg, ['label_group', 'label', 'confidence', 'label_source']] = ['app', 'other', 'high', 'scenario_background']
    return fl


def main() -> None:
    for name, parent, fn in (('s5_vlc_vcbin', ROOT / 's2_vlc_e7bafeb6', relabel_vlc),
                             ('s5_purdue_vcbin', ROOT / 'purdue4_s4', relabel_purdue)):
        run = ROOT / name
        if not run.exists():
            cli('--derive-from', str(parent.resolve()), '--steps', '7-7', '--run-id', name)
        fl = fn(pd.read_parquet(parent / 'flow_labels.parquet'), parent)
        fl.to_parquet(run / 'flow_labels.parquet', index=False)
        cli('--run-dir', str(run), '--steps', '7-7')
        t = pd.read_parquet(run / 'pools' / '0' / 'index.parquet')
        t = t[t.label_group == 'app']
        print(name, t.groupby(['split', 'label']).size().unstack(fill_value=0).to_string(), sep='\n')


if __name__ == '__main__':
    main()
