"""Frozen capture-level folds (CLAUDE.md rule 2).

3 outer folds; groups = capture, except web captures (grouped by web site) and game captures
(grouped by game); stratified by app x source. Each outer fold also holds out a validation set
of whole groups from its training side. Written once in Stage 0 to data/folds/folds.json with a
sha256 next to it; load_folds() refuses a file whose hash does not match.

Capture keys are '<source>:<file stem>' (stable across machines and file orderings), not the
order-dependent v2 capture_id.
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


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_folds(captures: pd.DataFrame, seed: int = 0) -> dict:
    """captures: one row per capture with columns capture_key, source, app, group."""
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
    return {
        'version': 1,
        'method': f'StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True, random_state={seed}) on '
                  f'strata source|app and groups; val = first split of StratifiedGroupKFold('
                  f'{N_INNER}, shuffle=True, random_state={seed}+1+fold) on the training side',
        'seed': seed,
        'captures': sorted(keys.tolist()),
        'groups': dict(zip(c['capture_key'], c['group'])),
        'meta': {r.capture_key: {'source': r.source, 'app': r.app, 'traffic_class': r.traffic_class}
                 for r in c.itertuples()},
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
