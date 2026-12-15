"""Stage 1 evaluation helpers: macro-F1 over a fixed class list, per-fold and per-group scores,
and a bootstrap over test groups (resampling whole groups; per-group confusion counts are
summed, so a resample is cheap).

Every frame passed in has one row per test flow: fold, seed, group, unit, y, pred.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def f1_from_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def per_class_f1(y, pred, classes) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    out = {}
    for c in classes:
        tp = int(((y == c) & (pred == c)).sum())
        fp = int(((y != c) & (pred == c)).sum())
        fn = int(((y == c) & (pred != c)).sum())
        out[c] = float(f1_from_counts(np.array(tp), np.array(fp), np.array(fn)))
    return out


def macro_f1(y, pred, classes) -> float:
    return float(np.mean(list(per_class_f1(y, pred, classes).values())))


def group_counts(df: pd.DataFrame, classes, weighted: bool = False) -> tuple[list, np.ndarray]:
    """groups, counts[g, class, (tp, fp, fn)]. ``weighted``: every flow counts 1 / (flows of its
    group), so each test group carries the same total weight (group-weighted F1)."""
    groups = sorted(df['group'].unique())
    gi = {g: i for i, g in enumerate(groups)}
    cnt = np.zeros((len(groups), len(classes), 3))
    g = df['group'].map(gi).to_numpy()
    w = 1.0 / np.bincount(g, minlength=len(groups))[g] if weighted else np.ones(len(g))
    y, p = df['y'].to_numpy(), df['pred'].to_numpy()
    for j, c in enumerate(classes):
        np.add.at(cnt[:, j, 0], g, w * ((y == c) & (p == c)))
        np.add.at(cnt[:, j, 1], g, w * ((y != c) & (p == c)))
        np.add.at(cnt[:, j, 2], g, w * ((y == c) & (p != c)))
    return groups, cnt


def bootstrap_groups(dfs: dict, classes, n_boot: int = 2000, seed: int = 0, weighted: bool = False) -> dict:
    """``dfs``: {name: frame of one method, all seeds}. Macro-F1 (mean over seeds) for each
    method and every paired difference, resampling test groups (the same resample for every
    method and seed). Returns {name: (point, lo, hi)} and {'a - b': (point, lo, hi)}.
    ``weighted``: group-weighted counts (see group_counts)."""
    names = list(dfs)
    allg = sorted(set().union(*[set(d['group']) for d in dfs.values()]))
    gi = {g: i for i, g in enumerate(allg)}
    counts = {}
    for n, d in dfs.items():
        per_seed = []
        for _, ds in d.groupby('seed'):
            groups, cnt = group_counts(ds, classes, weighted)
            full = np.zeros((len(allg), len(classes), 3))
            full[[gi[g] for g in groups]] = cnt
            per_seed.append(full)
        counts[n] = np.stack(per_seed)                        # seeds x groups x classes x 3
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(allg), size=(n_boot, len(allg)))

    def score(c, sel=None):
        s = c.sum(axis=1) if sel is None else c[:, sel].sum(axis=1)      # seeds x classes x 3
        return f1_from_counts(s[..., 0], s[..., 1], s[..., 2]).mean(axis=1).mean()

    point = {n: score(counts[n]) for n in names}
    boots = {n: np.array([score(counts[n], i) for i in idx]) for n in names}
    out = {n: (point[n], *np.percentile(boots[n], [2.5, 97.5])) for n in names}
    for a in names:
        for b in names:
            if a < b:
                diff = boots[a] - boots[b]
                out[f'{a} - {b}'] = (point[a] - point[b], *np.percentile(diff, [2.5, 97.5]))
    return out


def group_scores(df: pd.DataFrame) -> pd.Series:
    """Per test group: accuracy of its flows (groups are single-app, so this is that app's
    recall), averaged over seeds."""
    return df.assign(ok=df['y'] == df['pred']).groupby(['seed', 'group'])['ok'].mean() \
        .groupby('group').mean()
