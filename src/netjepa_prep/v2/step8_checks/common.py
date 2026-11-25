"""Shared helpers for the Step 8 checks: a fast tabular classifier on flattened
features, and derived runs that recompute only the steps a setting affects."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from ..cli import run_steps
from ..config import RunContext, set_dotted
from ..store import FeatureStore, load_labels, load_pool

GROUPS = 'XBHSP'


def flatten(data: dict, groups: str = GROUPS) -> np.ndarray:
    """Concatenate the chosen feature groups into one row per flow."""
    n = len(data['S'])
    parts = []
    for g in groups:
        if g == 'P':
            parts += [data['P'], data['P_valid'].reshape(n, 1).astype(np.float32)]
        else:
            parts.append(data[g].reshape(n, -1))
    return np.concatenate(parts, axis=1) if parts else np.zeros((n, 0), np.float32)


def make_classifier(kind: str = 'auto', seed: int = 0):
    if kind in ('auto', 'xgboost'):
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                                 colsample_bytree=0.8, tree_method='hist', random_state=seed, n_jobs=-1)
        except ImportError:
            if kind == 'xgboost':
                raise
    if kind == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, random_state=seed)


def fit_predict(x_tr, y_tr, x_te, kind: str = 'auto', seed: int = 0) -> np.ndarray:
    """Train on (x_tr, y_tr), predict x_te. Labels may be any hashable values."""
    classes, y_enc = np.unique(y_tr, return_inverse=True)
    if len(classes) < 2:
        return np.repeat(classes[:1], len(x_te))
    clf = make_classifier(kind, seed)
    clf.fit(x_tr, y_enc)
    return classes[np.asarray(clf.predict(x_te)).astype(int)]


def scores(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    if not len(y_true):
        return {'n_test': 0, 'accuracy': np.nan, 'balanced_accuracy': np.nan, 'macro_f1': np.nan}
    return {'n_test': int(len(y_true)), 'accuracy': float(accuracy_score(y_true, y_pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
            'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0))}


def classify(ctx: RunContext, seed: int, groups: str = GROUPS, train_pool: str = 'finetune',
             test_pool: str = 'test', test_data: dict | None = None) -> dict:
    """Train the tabular baseline on ``train_pool`` and score it on ``test_pool``
    (or on ``test_data``, a dict with features and ``label``)."""
    store = FeatureStore(ctx)
    tr = load_pool(ctx, seed, train_pool, store)
    te = test_data if test_data is not None else load_pool(ctx, seed, test_pool, store)
    if not len(tr['label']) or not len(te['label']):
        return {'n_train': int(len(tr['label'])), **scores([], [])}
    pred = fit_predict(flatten(tr, groups), tr['label'], flatten(te, groups),
                       ctx.cfg['step8']['classifier'], seed)
    return {'n_train': int(len(tr['label'])), **scores(te['label'], pred)}


def labelled_flows(ctx: RunContext, seed: int) -> dict:
    """All labelled flows of a seed (finetune + val + test) with their metadata."""
    store = FeatureStore(ctx)
    parts = [load_pool(ctx, seed, p, store) for p in ('finetune', 'val', 'test')]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def derive(ctx: RunContext, tag: str, overrides: list[str], steps: list[int],
           extra_cfg: dict | None = None) -> RunContext:
    """A child run of ``ctx`` with some settings changed; only ``steps`` are
    recomputed, everything upstream is read from the parent."""
    cfg = copy.deepcopy(ctx.cfg)
    for o in overrides:
        set_dotted(cfg, o)
    cfg.update(extra_cfg or {})
    cfg['paths']['out'] = str(ctx.run_dir / 'derived')
    child = RunContext.create(cfg, run_id=tag, derive_from=ctx.run_dir)
    run_steps(child, steps)
    return child


def write_report(ctx: RunContext, name: str, rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    path = ctx.report(f'step8_{name}.csv')
    df.to_csv(path, index=False)
    if df.empty:
        ctx.log.warning('step8 %s: nothing to report (not enough data for this check)', name)
        return df
    ctx.log.info('step8 %s -> %s\n%s', name, path, df.round(4).to_string(index=False))
    return df


def labels_for_features(ctx: RunContext, feats: dict, min_conf: str = 'high') -> dict:
    """Attach Step 5 labels to a feature dict and keep evaluable flows only
    (app flows of sufficient confidence + background)."""
    lab = pd.read_parquet(ctx.resolve('flow_labels.parquet')).set_index('flow_id').loc[feats['flow_id']]
    known = set(load_labels(ctx))
    ok = ((lab['label_group'] == 'background')
          | ((lab['label_group'] == 'app') & ((lab['confidence'] == 'high') | (min_conf == 'low')))).to_numpy()
    ok = ok & lab['label'].isin(known).to_numpy()
    out = {k: v[ok] for k, v in feats.items()}
    out['label'] = lab['label'].to_numpy()[ok]
    return out
