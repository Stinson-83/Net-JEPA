"""Stage 1 pre-check: labelled FLOW counts per app unit per frozen fold (train / val / test).

Labelled = label_group 'app' with confidence >= MIN_CONF (the fine-tuning / evaluation set).
Floor (pre-registered 2026-12-15, before any model): a unit with fewer than FLOOR labelled flows
in some fold's training part is reported but excluded from primary macro-F1.
Usage: PYTHONPATH=src .venv/bin/python scripts/stage1/label_counts.py RUN_DIR [MIN_CONF]
"""
import json
import sys
from pathlib import Path

import pandas as pd

from netjepa_prep.v2.folds import load_folds
from netjepa_prep.v2.step7_assemble import capture_key

FLOOR = 30

if __name__ == '__main__':
    run = Path(sys.argv[1]); min_conf = sys.argv[2] if len(sys.argv) > 2 else 'medium'
    rank = {'low': 0, 'medium': 1, 'high': 2}
    F = load_folds()
    man = pd.read_parquet(run / 'manifest.parquet')
    man['key'] = capture_key(man)
    lab = pd.read_parquet(run / 'flow_labels.parquet').merge(man[['capture_id', 'key']], on='capture_id')
    ok = lab.label_group.eq('app') & (lab.confidence.map(rank).fillna(-1) >= rank[min_conf])
    lab = lab[ok]
    meta = F['meta']
    lab['unit'] = lab.key.map(lambda k: f"{meta[k]['source']}|{meta[k]['app']}" if k in meta else 'not_in_folds')
    rows = []
    for k, fo in enumerate(F['folds']):
        for part in ('train', 'val', 'test'):
            sub = lab[lab.key.isin(fo[part])]
            for (u, l), n in sub.groupby(['unit', 'label']).size().items():
                rows.append(dict(fold=k, part=part, unit=u, label=l, flows=n))
    t = pd.DataFrame(rows)
    units = sorted({f"{m['source']}|{m['app']}" for kk, m in meta.items() if kk in set(F['captures']) and m['source'] == 'VLC'})
    piv = t.pivot_table(index=['unit', 'label'], columns=['fold', 'part'], values='flows', aggfunc='sum', fill_value=0)
    piv = piv.reindex(columns=pd.MultiIndex.from_product([[0, 1, 2], ['train', 'val', 'test']]), fill_value=0)
    pd.set_option('display.width', 250)
    print(f'labelled flows (label_group app, confidence >= {min_conf}) per unit / label, fold, part\n')
    print(piv.to_string())
    own = t[t.apply(lambda r: r.unit != 'not_in_folds', axis=1)]
    tr = own[own.part == 'train'].groupby(['unit', 'fold']).flows.sum().unstack(fill_value=0) \
        .reindex(index=units, columns=[0, 1, 2], fill_value=0)
    print('\nlabelled training flows per unit and fold (all labels):'); print(tr.to_string())
    below = tr[tr.min(axis=1) < FLOOR]
    print(f'\nunits below the floor ({FLOOR} labelled training flows in some fold): '
          f'{below.index.tolist() if len(below) else "none"}')
    out = {'floor': FLOOR, 'min_conf': min_conf, 'run': run.name, 'folds_sha': open('data/folds/folds.json.sha256').read().split()[0],
           'train_flows': {u: tr.loc[u].tolist() for u in tr.index}, 'excluded_by_floor': below.index.tolist()}
    print('\n' + json.dumps(out))
