"""P2 and P3 as pre-registered (docs/preregistration.md), on the Stage 3 predictions.

  P2 (C3): Net-JEPA embedding + kNN read-out (netjepa_knn) vs GBDT on per-flow statistics (gbdt),
           no host features.
  P3 (C3): Net-JEPA pretrain + fine-tune (netjepa_ft) vs the same architecture trained from
           scratch on the same labels (random_ft: random init, the same fine-tune recipe).

Test: paired bootstrap over test groups (10 000 resamples, seed 0), macro-F1 over the primary
classes (label floor applied), mean over seeds; two-sided p = 2 * min(P(d <= 0), P(d >= 0)).
Holm across P1-P3 (family alpha .05). P1 has not been run yet, so the Holm step uses the
conservative order (P1 assumed to have the largest p): the smaller of P2 / P3 is multiplied by 3,
the other by 2. Null results: TOST with a +-5-point margin (equivalent if the 90% bootstrap
interval lies inside (-0.05, +0.05)).

Usage: PYTHONPATH=src:scripts/stage1 .venv/bin/python scripts/stage3/prereg_tests.py RUN_DIR
(reads RUN_DIR/stage3/baselines_predictions.parquet written by baselines.py --table stage3)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evalkit import f1_from_counts, group_counts

N_BOOT, MARGIN, ALPHA = 10_000, 0.05, 0.05
TESTS = {'P2': ('netjepa_knn', 'gbdt'), 'P3': ('netjepa_ft', 'random_ft')}


def counts(d: pd.DataFrame, classes, groups) -> np.ndarray:
    gi = {g: i for i, g in enumerate(groups)}
    out = []
    for _, ds in d.groupby('seed'):
        gs, cnt = group_counts(ds, classes)
        full = np.zeros((len(groups), len(classes), 3))
        full[[gi[g] for g in gs]] = cnt
        out.append(full)
    return np.stack(out)


def score(c: np.ndarray, sel=None) -> float:
    s = c.sum(axis=1) if sel is None else c[:, sel].sum(axis=1)
    return float(f1_from_counts(s[..., 0], s[..., 1], s[..., 2]).mean(axis=1).mean())


def main(run: Path) -> None:
    df = pd.read_parquet(run / 'stage3' / 'baselines_predictions.parquet')
    excluded = ['VLC|roblox', 'VLC|spotify']              # label floor (preregistration.md)
    prim = df[~df.unit.isin(excluded)]
    classes = sorted(prim.y.unique())
    groups = sorted(prim.group.unique())
    rng = np.random.RandomState(0)
    idx = rng.randint(0, len(groups), size=(N_BOOT, len(groups)))
    res = {}
    for name, (a, b) in TESTS.items():
        ca, cb = counts(prim[prim.method == a], classes, groups), counts(prim[prim.method == b], classes, groups)
        d0 = score(ca) - score(cb)
        d = np.array([score(ca, i) - score(cb, i) for i in idx])
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        lo90, hi90 = np.percentile(d, [5, 95])
        lo95, hi95 = np.percentile(d, [2.5, 97.5])
        res[name] = dict(a=a, b=b, diff=d0, ci95=(lo95, hi95), ci90=(lo90, hi90), p=p,
                         equivalent=bool(-MARGIN < lo90 and hi90 < MARGIN))
    order = sorted(res, key=lambda k: res[k]['p'])
    for mult, k in zip((3, 2), order):                    # conservative Holm (P1 pending)
        res[k]['p_holm'] = min(1.0, res[k]['p'] * mult)
    prev = 0.0
    for k in order:                                       # Holm adjusted p are monotone
        res[k]['p_holm'] = prev = max(prev, res[k]['p_holm'])
    print(f'run {run.name}; primary classes {classes}; test groups {len(groups)}; '
          f'{N_BOOT} paired group resamples (seed 0)\n')
    for k, r in res.items():
        sig = r['p_holm'] < ALPHA
        verdict = (f'{r["a"]} better' if r['diff'] > 0 else f'{r["b"]} better') if sig else \
            ('equivalent within +-5 points (TOST)' if r['equivalent'] else 'inconclusive')
        print(f'{k}: {r["a"]} - {r["b"]} = {r["diff"]:+.3f}  95% CI [{r["ci95"][0]:+.3f}, {r["ci95"][1]:+.3f}]  '
              f'90% CI [{r["ci90"][0]:+.3f}, {r["ci90"][1]:+.3f}]  p {r["p"]:.4f}  Holm p {r["p_holm"]:.4f}  -> {verdict}')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
