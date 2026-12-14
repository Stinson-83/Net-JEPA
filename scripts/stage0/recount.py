"""Stage 0c: capture inventory, one row per capture, written to data/folds/captures.csv.

Sources:
  VLC  - the full Zenodo record 15121418 (58 files; file list with md5 in data/folds/vlc_record_files.json)
  5G   - the captures present in the v1 derived CSVs (main:data/traffic_csvs); raw pcaps are
         login-gated (IEEE DataPort) and absent here
  CG   - the Xbox cloud-gaming captures present in the v1 derived CSVs

Group rule (CLAUDE.md rule 2): capture, except web (group = site) and games (group = game title).

Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/recount.py
"""
import json
import re
from pathlib import Path

import pandas as pd

import v1_seq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data' / 'folds'
VLC_CLASS = {'netflix': 'video_on_demand', 'prime': 'video_on_demand', 'youtube': 'video_on_demand',
             'teams': 'video_conferencing', 'roblox': 'metaverse', 'spotify': 'audio_streaming',
             'web': 'web_browsing'}
GAME_APPS_5G = {'Battleground', 'Teamfight_Tactics'}       # one game title per app


def vlc_rows(record):
    rows = []
    for f in record:
        stem = f.rsplit('.', 1)[0]
        app, os_, dur, tail = stem.split('_')
        rows.append(dict(capture_key=f'vlc:{stem}', source='VLC', app=app, traffic_class=VLC_CLASS[app],
                         device_os=os_, group=f'vlc:web:{tail}' if app == 'web' else f'vlc:{stem}'))
    return rows


def v1_rows(df):
    rows = []
    for sf, d in df.groupby('source_file'):
        stem = re.sub(r'\.csv$', '', sf.rsplit('/', 1)[-1])
        src, app, cls = d.source.iloc[0], d.app.iloc[0], d.traffic_type.iloc[0]
        if src == 'VLC':
            continue
        if src == 'CG':
            game = stem.split('_')[1]
            rows.append(dict(capture_key=f'cg:{stem}', source='CG', app='Xbox_Cloud', traffic_class=cls,
                             device_os='xbox', group=f'cg:game:{game}'))
        else:
            rows.append(dict(capture_key=f'5g:{stem}', source='5G', app=app, traffic_class=cls,
                             device_os='android', group=f'5g:game:{app}' if app in GAME_APPS_5G else f'5g:{stem}'))
    return rows


if __name__ == '__main__':
    record = sorted(json.loads((OUT / 'vlc_record_files.json').read_text()))
    df = v1_seq.load()
    caps = pd.DataFrame(vlc_rows(record) + v1_rows(df)).sort_values('capture_key')
    v1_flows = df.assign(k=lambda x: x.source.str.lower() + ':' +
                         x.source_file.str.extract(r'([^/]+)\.csv$')[0]).groupby('k').size()
    caps['v1_flows'] = caps.capture_key.map(v1_flows).fillna(0).astype(int)
    caps.to_csv(OUT / 'captures.csv', index=False)
    t = caps.groupby(['traffic_class', 'source', 'app']).agg(
        captures=('capture_key', 'size'), groups=('group', 'nunique'),
        in_v1=('v1_flows', lambda s: int((s > 0).sum()))).reset_index()
    print(t.to_string(index=False))
    print('\ntotal captures', len(caps), dict(caps.source.value_counts()), '| groups', caps.group.nunique())
