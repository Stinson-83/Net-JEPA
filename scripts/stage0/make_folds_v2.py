"""Stage 0b round 2: refreeze the folds ONCE (authorised by the reviewer), version 2.

Rules (pre-declared before generation):
- app units (source|app) with fewer than 3 groups leave the 3-fold split; they go only to the
  leave-one-group-out table (logo_small_units.json) and are excluded from primary macro-F1;
- every remaining unit keeps >= 1 group on the training side (train, not val) of every fold;
- seed: the first seed 0, 1, 2, ... (max 200) whose split meets the constraint. Nothing about
  model accuracy is used.
The v1 files move to data/folds/superseded/v1/ (with their hashes); v2 is written to
data/folds/folds.json + .sha256 and data/folds/logo_small_units.json + .sha256.

Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/make_folds_v2.py
"""
import hashlib
import json
import shutil

import pandas as pd

from netjepa_prep.v2.folds import (DEFAULT_FOLDS, MIN_GROUPS, load_folds, make_folds, save_folds,
                                   small_units, unit_coverage)

OUT = DEFAULT_FOLDS.parent
MAX_SEEDS = 200

if __name__ == '__main__':
    old = load_folds()
    if old.get('version', 1) != 1:
        raise SystemExit('folds.json is already version 2: the refreeze happens once')
    sup = OUT / 'superseded' / 'v1'
    sup.mkdir(parents=True, exist_ok=False)
    for name in ('folds.json', 'folds.json.sha256', 'logo_small_units.json', 'logo_small_units.json.sha256'):
        shutil.move(str(OUT / name), str(sup / name))
    caps = pd.read_csv(OUT / 'captures.csv')
    tried = []
    for seed in range(MAX_SEEDS):
        f = make_folds(caps, seed=seed, exclude_small=True)
        cov = unit_coverage(f)
        bad = {u: v for u, v in cov.items() if min(v) < 1}
        tried.append(seed)
        if not bad:
            break
    else:
        raise SystemExit(f'no seed in 0..{MAX_SEEDS - 1} meets the coverage constraint')
    f['seed_rule'] = f'first seed in 0..{MAX_SEEDS - 1} meeting the coverage constraint; seeds tried {tried}'
    digest = save_folds(f)
    F = load_folds()
    print(f'folds.json v2 sha256 {digest}; seed {F["seed"]} (seeds tried: {tried})')
    caps['unit'] = caps.source + '|' + caps.app
    inc = caps[caps.capture_key.isin(F['captures'])]
    rows = []
    for k, fo in enumerate(F['folds']):
        for part in ('train', 'val', 'test'):
            sub = inc[inc.capture_key.isin(fo[part])]
            rows.append(dict(fold=k, part=part, captures=len(sub), groups=sub.group.nunique(),
                             units=sub.unit.nunique(), **sub.source.value_counts().to_dict()))
    print(pd.DataFrame(rows).fillna(0).to_string(index=False))
    test_fold = {c: k for k, fo in enumerate(F['folds']) for c in fo['test']}
    inc = inc.assign(test_fold=inc.capture_key.map(test_fold))
    print('\nper unit: groups, training groups per fold, test folds it appears in')
    cov = unit_coverage(F)
    for u, d in inc.groupby('unit'):
        print(f'  {u:28s} groups {d.group.nunique():2d}  train groups/fold {cov[u]}  test folds {sorted(d.test_fold.unique())}')
    print('\nexcluded (LOGO only):', sorted(small_units(caps)), f'-> {len(F["excluded"])} captures')
    logo = {'seed': F['seed'], 'version': 2,
            'rule': f'app units (source|app) with fewer than {MIN_GROUPS} groups: not in the 3-fold split; each '
                    'group is held out once, training on every capture outside that group; never in primary macro-F1',
            'units': {}}
    for u in small_units(caps):
        d = caps[caps.unit == u]
        logo['units'][u] = [{'test_group': g, 'test': sorted(dd.capture_key)} for g, dd in d.groupby('group')]
    p = OUT / 'logo_small_units.json'
    p.write_text(json.dumps(logo, indent=1, sort_keys=True) + '\n')
    (OUT / 'logo_small_units.json.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest() + '  logo_small_units.json\n')
    print('logo_small_units.json sha256', hashlib.sha256(p.read_bytes()).hexdigest())
