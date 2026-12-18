"""Stage 4 item 3 (EXPLORATORY, validation pools only): tables for the pre-declared grid.

Reads RUN/stage4/explore/<config>/f<k>_s0/<readout>/val_predictions.npz and, as reference, the
Net-JEPA v1 without P validation predictions (RUN/stage1/netjepa_v1_noP/f<k>_s0/val_predictions.npz).
Macro-F1 over the primary classes (label-floor units VLC|roblox, VLC|spotify left out), pooled over
the validation pools of frozen folds 0-2, group bootstrap (2000, seed 0), group-weighted alongside.
No test-pool file is opened.

Usage: PYTHONPATH=src:scripts/stage1 .venv/bin/python scripts/stage4/explore_tables.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from evalkit import bootstrap_groups, per_class_f1
from netjepa_prep.v2.config import RunContext
from netjepa_prep.v2.folds import load_folds
from netjepa_prep.v2.step7_assemble import capture_key
from netjepa_prep.v2.store import pool_table

RUN = Path('data/processed_v2/s2_vlc_e7bafeb6')
EXCLUDED = {'VLC|roblox', 'VLC|spotify'}
ARMS = {
    '3a read-out parity (3000 steps)': [
        *[(f'{m} / standard kNN', f'{"steps_" + m + "_3000" if m in ("jepa", "mae") else "std3k_" + m}', 'knn')
          for m in ('jepa', 'mae', 'contrastive', 'random', 'jepa_vicreg')],
        *[(f'{m} / standard fine-tune', f'{"steps_" + m + "_3000" if m in ("jepa", "mae") else "std3k_" + m}', 'finetune')
          for m in ('jepa', 'mae', 'contrastive', 'random', 'jepa_vicreg')],
        *[(f'{m} / v1 read-out (SupCon + centering + kNN)', f'supcon_{m}', 'supcon')
          for m in ('jepa', 'mae', 'contrastive', 'random', 'jepa_vicreg')]],
    '3b training length (standard read-outs)': [
        (f'{m} {s} steps / {ro}', f'steps_{m}_{s}', ro) for m in ('jepa', 'mae') for ro in ('knn', 'finetune')
        for s in (3000, 10000, 30000)],
    '3b regulariser at 10000 steps (standard read-outs)': [
        (f'{name} / {ro}', cfg, ro) for ro in ('knn', 'finetune')
        for name, cfg in (('SIGReg 0.02', 'lam_jepa_0.02_10000'), ('SIGReg 0.05', 'steps_jepa_10000'),
                          ('SIGReg 0.1', 'lam_jepa_0.1_10000'), ('VICReg', 'vicreg_10000'))],
    '3c pretraining source (10000 steps, masked features)': [
        (f'{m} pretrained on {src} / {ro}', f'scale_{m}_{key}', ro) for m in ('jepa', 'mae') for ro in ('knn', 'finetune')
        for src, key in (('VLC', 'self'), ('Purdue', 'purdue'), ('Purdue + CESNET-QUIC22', 'purdue_cesnet'))],
}


def main() -> None:
    ctx = RunContext.open(RUN)
    F = load_folds()
    man = pd.read_parquet(RUN / 'manifest.parquet')
    key_of = dict(zip(man.capture_id, capture_key(man)))
    unit_of = {k: f"{m['source']}|{m['app']}" for k, m in F['meta'].items()}
    bases = {}
    for k in range(3):
        t = pool_table(ctx, k)
        t = t[t['pool'].str.split(',').map(lambda ps: 'val' in ps)]
        t = t[[unit_of.get(key_of[c], '') not in EXCLUDED for c in t.capture_id]]
        bases[k] = pd.DataFrame({'fold': k, 'flow_id': t.flow_id.to_numpy(), 'y': t.label.to_numpy(),
                                 'group': [F['groups'][key_of[c]] for c in t.capture_id]})

    def frame(path_of) -> pd.DataFrame | None:
        parts = []
        for k in range(3):
            f = path_of(k)
            if not f.exists():
                return None
            z = np.load(f, allow_pickle=True)
            cl = np.asarray(z['classes'])
            p = pd.DataFrame({'flow_id': z['flow_id'], 'pred': cl[z['pred']]})
            parts.append(bases[k].merge(p, on='flow_id'))
        return pd.concat(parts, ignore_index=True).assign(seed=0)

    ref = frame(lambda k: RUN / 'stage1' / 'netjepa_v1_noP' / f'f{k}_s0' / 'val_predictions.npz')
    classes = sorted(pd.concat(bases.values()).y.unique())
    print(f'EXPLORATORY, validation pools of frozen folds 0-2 only; primary classes {classes}; '
          f'val flows {sum(len(b) for b in bases.values())}, val groups {pd.concat(bases.values()).group.nunique()}\n')
    for arm, rows in ARMS.items():
        dfs = {'Net-JEPA v1 without P (reference, own read-out)': ref} if ref is not None else {}
        missing = []
        for label, cfg, ro in rows:
            d = frame(lambda k: RUN / 'stage4' / 'explore' / cfg / f'f{k}_s0' / ro / 'val_predictions.npz')
            if d is None:
                missing.append(label)
            else:
                dfs[label] = d
        if not dfs:
            continue
        b = bootstrap_groups(dfs, classes)
        bw = bootstrap_groups(dfs, classes, weighted=True)
        print(f'## {arm}\n')
        out = []
        for name, d in dfs.items():
            pc = per_class_f1(d.y, d.pred, classes)
            out.append({'config': name, 'macro_f1': round(b[name][0], 3), 'ci95': f'[{b[name][1]:.3f}, {b[name][2]:.3f}]',
                        'macro_f1_gw': round(bw[name][0], 3), **{f'F1 {c}': round(v, 3) for c, v in pc.items()}})
        print(pd.DataFrame(out).to_string(index=False))
        if missing:
            print(f'  (not yet available: {missing})')
        print()


if __name__ == '__main__':
    main()
