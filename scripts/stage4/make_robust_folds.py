"""Pre-registered robustness check (docs/preregistration.md, "Robustness check"): repeated grouped
3-fold CV over split seeds 0-4, the same function, groups and strata as the frozen folds
(netjepa_prep.v2.folds.make_folds, exclude_small=True). The frozen folds are NOT touched: the
files go to data/processed_v2/robust_folds/folds_seed<r>.json (+ .sha256). Seed 0 must
reproduce the frozen folds exactly (checked). The coverage constraint used to pick the frozen
seed is reported, not enforced (the pre-registration fixes seeds 0-4).

Usage: PYTHONPATH=src .venv/bin/python scripts/stage4/make_robust_folds.py
"""
import json
from pathlib import Path

import pandas as pd

from netjepa_prep.v2.folds import DEFAULT_FOLDS, load_folds, make_folds, save_folds, unit_coverage

OUT = Path('data/processed_v2/robust_folds')

if __name__ == '__main__':
    caps = pd.read_csv(DEFAULT_FOLDS.parent / 'captures.csv')
    frozen = load_folds()
    for r in range(5):
        f = make_folds(caps, seed=r, exclude_small=True)
        f['seed_rule'] = 'robustness check: split seeds 0-4 (pre-registered); not frozen folds'
        if r == 0:
            assert f['folds'] == frozen['folds'], 'seed 0 does not reproduce the frozen folds'
        p = OUT / f'folds_seed{r}.json'
        digest = save_folds(f, p) if not p.exists() else load_folds(p) and open(str(p) + '.sha256').read().split()[0]
        cov = unit_coverage(f)
        vlc = {u: v for u, v in cov.items() if u.startswith('VLC|')}
        print(f'seed {r}: sha {digest[:12]}; VLC training groups per fold: {json.dumps(vlc)}')
