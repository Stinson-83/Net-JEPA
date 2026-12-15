"""Frozen capture-level folds (CLAUDE.md rule 2).

3 outer folds; groups = capture, except web captures (grouped by web site) and game captures
(grouped by game); stratified by app x source. Each outer fold also holds out a validation set
of whole groups from its training side. Written once in Stage 0 to data/folds/folds.json with a
sha256 next to it; load_folds() refuses a file whose hash does not match.

Capture keys are '<source>:<file stem>' (stable across machines and file orderings), not the
order-dependent v2 capture_id.

Version 2 (Stage 0b round 2): app units (source|app) with fewer than MIN_GROUPS groups are left
out of the 3-fold split (key 'excluded'; they are evaluated only in the leave-one-group-out table
and never enter primary macro-F1), and every remaining unit must keep at least one group on the
training side (train, not val) of every fold (``unit_coverage``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FOLDS = ROOT / 'data' / 'folds' / 'folds.json'
N_FOLDS = 3
N_INNER = 4              # validation = 1 of 4 group-folds of each outer training side
MIN_GROUPS = 3           # units with fewer groups go to the LOGO table only


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def small_units(captures: pd.DataFrame) -> list[str]:
    g = (captures['source'] + '|' + captures['app']).rename('unit')
    n = captures.groupby(g)['group'].nunique()
    return sorted(n[n < MIN_GROUPS].index)


def unit_coverage(folds: dict) -> dict:
    """{unit: [n training groups in fold 0, 1, 2]} for the units in the split."""
    meta, groups = folds['meta'], folds['groups']
    units = sorted({f"{m['source']}|{m['app']}" for k, m in meta.items() if k in set(folds['captures'])})
    out = {}
    for u in units:
        out[u] = [len({groups[c] for c in f['train'] if f"{meta[c]['source']}|{meta[c]['app']}" == u})
                  for f in folds['folds']]
    return out


def make_folds(captures: pd.DataFrame, seed: int = 0, exclude_small: bool = False) -> dict:
    """captures: one row per capture with columns capture_key, source, app, group."""
    excluded = []
    if exclude_small:
        small = set(small_units(captures))
        unit = captures['source'] + '|' + captures['app']
        excluded = sorted(captures.loc[unit.isin(small), 'capture_key'])
        captures_all, captures = captures, captures[~unit.isin(small)]
    else:
        captures_all = captures
    c = captures.sort_values('capture_key').reset_index(drop=True)
    keys = c['capture_key'].to_numpy()
    strat = (c['source'] + '|' + c['app']).to_numpy()
    groups = c['group'].to_numpy()
    folds = []
    outer = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(outer.split(keys, strat, groups)):
        inner = StratifiedGroupKFold(N_INNER, shuffle=True, random_state=seed + 1 + k)
        a, v = next(inner.split(keys[tr], strat[tr], groups[tr]))
        folds.append({'train': sorted(keys[tr][a].tolist()), 'val': sorted(keys[tr][v].tolist()),
                      'test': sorted(keys[te].tolist())})
    ca = captures_all.sort_values('capture_key')
    return {
        'version': 2 if exclude_small else 1,
        'excluded': excluded,
        'excluded_rule': f'app units (source|app) with fewer than {MIN_GROUPS} groups' if exclude_small else '',
        'method': f'StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True, random_state={seed}) on '
                  f'strata source|app and groups; val = first split of StratifiedGroupKFold('
                  f'{N_INNER}, shuffle=True, random_state={seed}+1+fold) on the training side',
        'seed': seed,
        'captures': sorted(keys.tolist()),
        'groups': dict(zip(ca['capture_key'], ca['group'])),
        'meta': {r.capture_key: {'source': r.source, 'app': r.app, 'traffic_class': r.traffic_class}
                 for r in ca.itertuples()},
        'folds': folds,
    }


def save_folds(folds: dict, path: Path = DEFAULT_FOLDS) -> str:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} exists: folds are frozen (CLAUDE.md rule 2)')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(folds, indent=1, sort_keys=True) + '\n')
    digest = _sha(path)
    Path(str(path) + '.sha256').write_text(f'{digest}  {path.name}\n')
    return digest


def load_folds(path: Path = DEFAULT_FOLDS) -> dict:
    path = Path(path)
    want = Path(str(path) + '.sha256').read_text().split()[0]
    got = _sha(path)
    if got != want:
        raise ValueError(f'{path}: sha256 {got} does not match the frozen hash {want}')
    return json.loads(path.read_text())
