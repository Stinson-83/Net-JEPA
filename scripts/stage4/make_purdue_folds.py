"""Purdue 4-app folds (exploratory; never the frozen VLC folds): capture-grouped 3-fold
StratifiedGroupKFold (shuffle, seed 0), strata app x scenario, groups = capture; validation = first
split of StratifiedGroupKFold(4, seed 1 + fold) on each training side (the frozen-fold recipe).
Written once to data/processed_v2/purdue_folds/folds.json (+ .sha256).

Usage: PYTHONPATH=src .venv/bin/python scripts/stage4/make_purdue_folds.py PURDUE_RUN
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from netjepa_prep.v2.folds import save_folds
from netjepa_prep.v2.step7_assemble import capture_key

APP = {'CiscoWebex': 'webex', 'GoogleMeet': 'meet', 'MicrosoftTeams': 'teams', 'Zoom': 'zoom'}

if __name__ == '__main__':
    m = pd.read_parquet(Path(sys.argv[1]) / 'manifest.parquet')
    m = m[m.pcap_available].copy()
    m['capture_key'] = capture_key(m)
    m['app'] = m.path.map(lambda p: APP[Path(p).parts[3]])
    m['scenario'] = m.path.map(lambda p: Path(p).parts[4])
    c = m.sort_values('capture_key').reset_index(drop=True)
    keys, strat, groups = c.capture_key.to_numpy(), (c.app + '|' + c.scenario).to_numpy(), c.capture_key.to_numpy()
    folds = []
    for k, (tr, te) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(keys, strat, groups)):
        a, v = next(StratifiedGroupKFold(4, shuffle=True, random_state=1 + k).split(keys[tr], strat[tr], groups[tr]))
        folds.append({'train': sorted(keys[tr][a].tolist()), 'val': sorted(keys[tr][v].tolist()),
                      'test': sorted(keys[te].tolist())})
    f = {'version': 1, 'excluded': [], 'excluded_rule': '', 'seed': 0, 'seed_rule': 'fixed 0 (exploratory)',
         'method': 'StratifiedGroupKFold(3, shuffle, seed 0) on strata app|scenario, groups = capture; '
                   'val = first split of StratifiedGroupKFold(4, seed 1+fold) on the training side',
         'captures': sorted(keys.tolist()), 'groups': dict(zip(keys, groups)),
         'meta': {r.capture_key: {'source': r.source, 'app': r.app, 'traffic_class': 'video_conferencing',
                                  'scenario': r.scenario} for r in c.itertuples()},
         'folds': folds}
    print('sha256', save_folds(f, Path('data/processed_v2/purdue_folds/folds.json')))
    for k, fo in enumerate(folds):
        print(k, {p: len(v) for p, v in fo.items()})
