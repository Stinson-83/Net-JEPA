"""Robustness — packet loss, retransmission and reordering injected into the
TEST captures (cf. TrafficScope; Rosetta).

The perturbation is applied to the Step 2 packet tables of the test captures,
then Steps 3-6 are redone for those captures, so cleaning, flow building and
features all see the damaged traffic. The classifier is trained on the
untouched finetune pool."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd

from ..cli import run_steps
from ..config import RunContext
from ..store import FeatureStore, load_pool
from .common import GROUPS, fit_predict, flatten, labels_for_features, scores, write_report


def perturb(df: pd.DataFrame, kind: str, rate: float, rng: np.random.RandomState) -> pd.DataFrame:
    """Damage one capture's packet table. Only data packets are touched."""
    data = (df['payload_len'] > 0).to_numpy()
    hit = data & (rng.rand(len(df)) < rate)
    if kind == 'loss':
        return df[~hit].reset_index(drop=True)
    if kind == 'retransmission':
        extra = df[hit].copy()
        extra['ts'] = extra['ts'] + rng.uniform(0.001, 0.2, len(extra))
        return pd.concat([df, extra], ignore_index=True).sort_values('ts', kind='stable').reset_index(drop=True)
    if kind == 'reordering':
        out = df.copy()
        out.loc[hit, 'ts'] = out.loc[hit, 'ts'] + rng.uniform(0.001, 0.05, int(hit.sum()))
        return out.sort_values('ts', kind='stable').reset_index(drop=True)
    raise ValueError(kind)


def rerun_test_captures(ctx: RunContext, tag: str, test_caps: list[str], transform) -> RunContext:
    """Child run holding transformed Step 2 packets of the test captures, with
    Steps 3-6 recomputed for them."""
    cfg = copy.deepcopy(ctx.cfg)
    cfg['paths']['out'] = str(ctx.run_dir / 'derived')
    cfg['capture_subset'] = list(test_caps)
    child = RunContext.create(cfg, run_id=tag, derive_from=ctx.run_dir)
    for cid in test_caps:
        df = pd.read_parquet(ctx.resolve('packets', f'{cid}.parquet'))
        transform(df, cid).to_parquet(child.path('packets', f'{cid}.parquet'), index=False)
    run_steps(child, [3, 4, 5, 6])
    return child


def run(ctx, seed: int = 0) -> None:
    split = json.loads(ctx.resolve('splits.json').read_text())['seeds'][str(seed)]
    test_caps = sorted(c for c, s in split.items() if s == 'test')
    kind_clf = ctx.cfg['step8']['classifier']
    store = FeatureStore(ctx)
    tr = load_pool(ctx, seed, 'finetune', store)
    te = load_pool(ctx, seed, 'test', store)
    x_tr = flatten(tr, GROUPS)
    rows = [{'perturbation': 'clean', 'rate': 0.0,
             **scores(te['label'], fit_predict(x_tr, tr['label'], flatten(te, GROUPS), kind_clf, seed))}]
    for kind in ('loss', 'retransmission', 'reordering'):
        for rate in ctx.cfg['step8']['robustness_rates']:
            rng = np.random.RandomState(seed)
            child = rerun_test_captures(ctx, f'rob_{kind}_{rate}', test_caps,
                                        lambda df, _cid: perturb(df, kind, rate, rng))
            feats = labels_for_features(child, FeatureStore(child).load(), ctx.cfg['step7']['eval_min_confidence'])
            pred = fit_predict(x_tr, tr['label'], flatten(feats, GROUPS), kind_clf, seed)
            rows.append({'perturbation': kind, 'rate': rate, **scores(feats['label'], pred)})
    write_report(ctx, 'robustness', rows)
