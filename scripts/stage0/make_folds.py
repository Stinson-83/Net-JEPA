"""Stage 0e: generate and freeze the 3-fold capture split (rule 2) and the leave-one-group-out
(LOGO) table for small app units (fewer groups than folds).

Writes, once (refuses to overwrite): data/folds/folds.json + .sha256, data/folds/logo_small_units.json + .sha256
Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/make_folds.py
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from netjepa_prep.v2.folds import DEFAULT_FOLDS, N_FOLDS, load_folds, make_folds, save_folds

SEED = 0
OUT = DEFAULT_FOLDS.parent

if __name__ == '__main__':
    caps = pd.read_csv(OUT / 'captures.csv')
    digest = save_folds(make_folds(caps, seed=SEED))
    F = load_folds()
    print('folds.json sha256', digest)
    caps['unit'] = caps.source + '|' + caps.app
    rows = []
    for k, f in enumerate(F['folds']):
        for part in ('train', 'val', 'test'):
            sub = caps[caps.capture_key.isin(f[part])]
            rows.append(dict(fold=k, part=part, captures=len(sub), groups=sub.group.nunique(),
                             units=sub.unit.nunique(), **sub.source.value_counts().to_dict()))
    print(pd.DataFrame(rows).fillna(0).to_string(index=False))
    test_fold = {c: k for k, f in enumerate(F['folds']) for c in f['test']}
    caps['test_fold'] = caps.capture_key.map(test_fold)
    missing = caps.groupby('unit').test_fold.nunique()
    print('\nunits absent from the test side of at least one fold:', missing[missing < N_FOLDS].to_dict())
    small = caps.groupby('unit').group.nunique()
    small = sorted(small[small < N_FOLDS].index)
    logo = {'seed': SEED, 'rule': f'app units (source|app) with fewer than {N_FOLDS} groups; each group is '
                                  'held out once, training on every capture outside that group', 'units': {}}
    for u in small:
        d = caps[caps.unit == u]
        logo['units'][u] = [{'test_group': g, 'test': sorted(dd.capture_key)} for g, dd in d.groupby('group')]
    p = OUT / 'logo_small_units.json'
    if p.exists():
        raise FileExistsError(p)
    p.write_text(json.dumps(logo, indent=1, sort_keys=True) + '\n')
    (OUT / 'logo_small_units.json.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest() + '  logo_small_units.json\n')
    print('\nLOGO small units:', {u: len(v) for u, v in logo['units'].items()})
