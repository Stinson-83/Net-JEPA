"""Pre-registered robustness check for P2 / P3: repeated grouped 3-fold CV over split seeds 0-4
(runs s4_robust_seed<r>, fold files from make_robust_folds.py), Nadeau-Bengio corrected resampled
t-test (k = 3, r = 5, df = 14), reported next to the frozen-fold bootstrap.

  P2: netjepa_knn - gbdt        P3: netjepa_ft - random_ft
Per split seed r and fold k: macro-F1 over the primary classes (label-floor units VLC|roblox and
VLC|spotify left out, as in the frozen table) on that fold's test pool. Net-JEPA / random init:
model seed 0 (split seed 0 = the frozen folds: the Stage 3 runs of s2_vlc_e7bafeb6, seed 0).
GBDT: S+H, the Stage 1 recipe (HGB 300 iterations, lr 0.1, balanced, random_state 0).
Corrected variance: (1 / (k r) + n_test / n_train) * s^2, with n_test / n_train the mean ratio of
test to finetune flows over the 15 cells.

Usage: PYTHONPATH=src:scripts/stage1 .venv/bin/python scripts/stage4/robust_nb.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.ensemble import HistGradientBoostingClassifier as HGB

from baselines import stats
from evalkit import macro_f1
from netjepa_prep.v2.config import RunContext
from netjepa_prep.v2.folds import load_folds
from netjepa_prep.v2.step7_assemble import capture_key
from netjepa_prep.v2.store import FeatureStore, load_pool

EXCLUDED = {'VLC|roblox', 'VLC|spotify'}
ROOT = Path('data/processed_v2')
FROZEN = ROOT / 's2_vlc_e7bafeb6'


def preds(path: Path) -> pd.Series:
    z = np.load(path, allow_pickle=True)
    cl = list(z['classes'])
    return pd.Series([cl[i] for i in z['pred']], index=z['flow_id'])


def main() -> None:
    F = load_folds()
    unit_of = {k: f"{m['source']}|{m['app']}" for k, m in F['meta'].items()}
    rows = []
    for r in range(5):
        run = ROOT / f's4_robust_seed{r}'
        ctx = RunContext.open(run)
        store = FeatureStore(ctx)
        man = pd.read_parquet(FROZEN / 'manifest.parquet')
        key_of = dict(zip(man.capture_id, capture_key(man)))
        nn_dir = (FROZEN if r == 0 else run) / 'stage3'
        for k in range(3):
            tr, te = load_pool(ctx, k, 'finetune', store), load_pool(ctx, k, 'test', store)
            keep = np.array([unit_of[key_of[c]] not in EXCLUDED for c in te['capture_id']])
            y = pd.Series(te['label'], index=te['flow_id'])[keep]
            classes = sorted(set(y))
            g = HGB(max_iter=300, learning_rate=0.1, class_weight='balanced', random_state=0)
            gp = pd.Series(g.fit(stats(tr), tr['label']).predict(stats(te)), index=te['flow_id'])[keep]
            cell = {'split_seed': r, 'fold': k, 'n_test': int(keep.sum()), 'n_train': len(tr['label']),
                    'gbdt': macro_f1(y, gp, classes)}
            for name, (m, ro) in {'netjepa_knn': ('jepa', 'knn'), 'netjepa_ft': ('jepa', 'finetune'),
                                  'random_ft': ('random', 'finetune')}.items():
                p = preds(nn_dir / m / f'f{k}_s0' / ro / 'test_predictions.npz').loc[y.index]
                cell[name] = macro_f1(y, p, classes)
            rows.append(cell)
            print(f'split seed {r} fold {k}: ' + ', '.join(f'{c} {v:.3f}' if isinstance(v, float) else f'{c} {v}'
                                                            for c, v in cell.items() if c not in ('split_seed', 'fold')))
    df = pd.DataFrame(rows)
    ratio = float((df.n_test / df.n_train).mean())
    kr = len(df)
    print(f'\ncells {kr} (5 split seeds x 3 folds); mean n_test / n_train {ratio:.3f}\n')
    print(df.groupby('split_seed')[['gbdt', 'netjepa_knn', 'netjepa_ft', 'random_ft']].mean().round(3).to_string())
    for name, (a, b) in {'P2': ('netjepa_knn', 'gbdt'), 'P3': ('netjepa_ft', 'random_ft')}.items():
        d = df[a] - df[b]
        var = (1 / kr + ratio) * d.var(ddof=1)
        t = d.mean() / np.sqrt(var)
        p = 2 * st.t.sf(abs(t), kr - 1)
        half = st.t.ppf(0.975, kr - 1) * np.sqrt(var)
        print(f'{name}: {a} - {b}: mean {d.mean():+.3f}, SD over cells {d.std(ddof=1):.3f}, corrected t {t:+.2f} '
              f'(df {kr - 1}), p {p:.4f}, 95% CI [{d.mean() - half:+.3f}, {d.mean() + half:+.3f}]')
    df.to_csv(ROOT / 'robust_folds' / 'robust_cells.csv', index=False)


if __name__ == '__main__':
    main()
