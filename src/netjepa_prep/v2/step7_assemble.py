"""Step 7 — capture-level splits, pools, normalisers, dataset statistics.

Outputs
  splits.json                 capture_id -> train|val|test per seed, + leave-one-source-out
  labels.json                 class list (8 app classes + Background) and ids
  pools/<seed>/index.parquet  one row per flow: pools it belongs to, label, buckets
  pools/<seed>/<pool>.txt     flow_ids of each pool (pretrain, finetune, val, test,
                              test_uncertain, finetune_10/25/50)
  pools/<seed>/scalers.json   per-feature mean/std fitted on the finetune pool ONLY
  dataset_stats.md

A capture is never split: all of its flows share one split, test captures are
never used for pretraining, and nothing is fitted on val or test data."""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd

from .config import RunContext
from .step1_inventory import usable_captures
from .step5_label import BACKGROUND
from .store import FeatureStore

POOLS = ['pretrain', 'finetune', 'val', 'test', 'test_uncertain']
# X columns that are continuous; the rest are binary / signs and are left as they are.
X_CONTINUOUS = (0, 2)


def _per_class_split(caps: pd.DataFrame, cfg: dict, seed: int) -> dict:
    rng = np.random.RandomState(seed)
    out = {}
    for _cls, g in caps.groupby('capture_class'):
        ids = g['capture_id'].to_numpy()[rng.permutation(len(g))]
        n = len(ids)
        n_test = max(1, round(cfg['test'] * n)) if n >= 2 else 0
        n_val = max(1, round(cfg['val'] * n)) if n >= 3 else 0
        while n - n_test - n_val < 1:
            if n_val:
                n_val -= 1
            else:
                n_test -= 1
        for i, c in enumerate(ids):
            out[c] = 'test' if i < n_test else 'val' if i < n_test + n_val else 'train'
    return out


def _sgkf_split(caps: pd.DataFrame, cfg: dict, seed: int, balance_source: bool) -> dict | None:
    from sklearn.model_selection import StratifiedGroupKFold
    ids = caps['capture_id'].to_numpy()
    y = caps['capture_class'].to_numpy()
    n_test = max(2, round(1.0 / cfg['test']))
    n_val = max(2, round((1.0 - cfg['test']) / cfg['val']))
    if balance_source:
        ys = (caps['capture_class'] + '|' + caps['source']).to_numpy()
        if pd.Series(ys).value_counts().min() >= max(n_test, n_val):
            y = ys
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rest, test = next(StratifiedGroupKFold(n_test, shuffle=True, random_state=seed)
                              .split(ids, y, groups=ids))
            tr, va = next(StratifiedGroupKFold(n_val, shuffle=True, random_state=seed)
                          .split(ids[rest], y[rest], groups=ids[rest]))
    except ValueError:
        return None
    out = {c: 'test' for c in ids[test]}
    out.update({c: 'val' for c in ids[rest][va]})
    out.update({c: 'train' for c in ids[rest][tr]})
    return out


def _split_ok(caps: pd.DataFrame, split: dict) -> bool:
    """Every class must be in train; in test if it has >= 2 captures; in val if >= 3."""
    s = caps['capture_id'].map(split)
    for _cls, g in caps.assign(_s=s).groupby('capture_class'):
        have = set(g['_s'])
        need = {'train'} | ({'test'} if len(g) >= 2 else set()) | ({'val'} if len(g) >= 3 else set())
        if not need <= have:
            return False
    return True


def capture_key(caps: pd.DataFrame) -> pd.Series:
    """'<source>:<file stem>', the key of data/folds/folds.json."""
    from pathlib import Path
    return caps['source'].astype(str) + ':' + caps['path'].map(lambda p: Path(p).stem)


def frozen_split(caps: pd.DataFrame, fold: int, path=None) -> dict:
    """train / val / test of one outer fold of the frozen folds; captures outside the 3-fold
    split (small units, or not in the folds file) are 'unused'."""
    from .folds import DEFAULT_FOLDS, load_folds
    F = load_folds(path or DEFAULT_FOLDS)
    part = {}
    for name in ('train', 'val', 'test'):
        part.update({k: name for k in F['folds'][fold][name]})
    keys = capture_key(caps)
    return {cid: part.get(k, 'unused') for cid, k in zip(caps['capture_id'], keys)}


def split_captures(caps: pd.DataFrame, cfg7: dict, seed: int, log=None) -> dict:
    sp = cfg7['split']
    if cfg7['split_method'] == 'frozen':
        return frozen_split(caps, seed, cfg7.get('folds_path'))
    if cfg7['split_method'] == 'sgkf':
        split = _sgkf_split(caps, sp, seed, cfg7['balance_source'])
        if split is not None and _split_ok(caps, split):
            return split
        if log:
            log.warning('step7: StratifiedGroupKFold left a class out of a split (seed %d) — '
                        'using the per-class allocator instead', seed)
    return _per_class_split(caps, sp, seed)


def leave_one_source_out(caps: pd.DataFrame) -> dict:
    """For every source: test on its captures of classes that also exist in
    another source, train on all other sources."""
    n_src = caps.groupby('capture_class')['source'].nunique()
    shared = set(n_src[n_src >= 2].index)
    out = {}
    for src in sorted(caps['source'].unique()):
        held = caps[(caps['source'] == src) & caps['capture_class'].isin(shared)]
        if held.empty:
            continue
        assign = {c: 'train' for c in caps.loc[caps['source'] != src, 'capture_id']}
        assign.update({c: 'unused' for c in caps.loc[caps['source'] == src, 'capture_id']})
        assign.update({c: 'test' for c in held['capture_id']})
        out[src] = {'classes': sorted(held['capture_class'].unique()), 'captures': assign}
    return out


def _bucket(n: np.ndarray, edges: list[int]) -> np.ndarray:
    names = [f'<{edges[0]}'] + [f'{edges[i]}-{edges[i + 1] - 1}' for i in range(len(edges) - 1)] \
        + [f'{edges[-1]}+']
    return np.asarray(names, dtype=object)[np.searchsorted(edges, n, side='right')]


def fit_scalers(data: dict) -> dict:
    """Mean/std per feature. X and B use real (unpadded) slots only."""
    def ms(v: np.ndarray, cols=None) -> dict:
        d = v.shape[-1]
        mean, std = np.zeros(d), np.ones(d)
        if len(v):
            use = range(d) if cols is None else cols
            for c in use:
                mean[c] = float(v[:, c].mean())
                s = float(v[:, c].std())
                std[c] = s if s > 1e-6 else 1.0
        return {'mean': mean.tolist(), 'std': std.tolist()}

    return {'X': ms(data['X'][data['X_mask']], X_CONTINUOUS), 'B': ms(data['B'][data['B_mask']]),
            'H': ms(data['H']), 'S': ms(data['S']), 'P': ms(data['P']),
            'n_fit_flows': int(len(data['S']))}


def _md_table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    head = '| ' + ' | '.join(str(c) for c in df.columns) + ' |'
    sep = '|' + '|'.join(['---'] * len(df.columns)) + '|'
    rows = ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join([head, sep] + rows)


def run(ctx: RunContext) -> None:
    cfg7, log = ctx.cfg['step7'], ctx.log
    caps = usable_captures(ctx)
    store = FeatureStore(ctx)
    labels = pd.read_parquet(ctx.resolve('flow_labels.parquet'))
    flows = pd.read_parquet(ctx.resolve('flows.parquet'))[['flow_id', 'n_data_pkts']]

    table = store.index[['flow_id', 'capture_id', 'source', 'n_seq']] \
        .merge(labels[['flow_id', 'label_group', 'label', 'label_source', 'confidence']], on='flow_id') \
        .merge(flows, on='flow_id') \
        .merge(caps[['capture_id', 'capture_class']], on='capture_id')

    app_classes = sorted((set(caps['capture_class']) | set(table.loc[table['label_group'] == 'app', 'label']))
                         - {'unknown', BACKGROUND, None})
    classes = app_classes + [cfg7['background_label']]
    class_id = {c: i for i, c in enumerate(classes)}
    class_id[BACKGROUND] = len(classes) - 1
    ctx.path('labels.json').write_text(json.dumps({'classes': classes, 'class2id': class_id}, indent=2))
    table['label_id'] = table['label'].map(class_id).fillna(-1).astype(int)
    table['length_bucket'] = _bucket(table['n_data_pkts'].to_numpy(), cfg7['length_buckets'])

    is_app, is_bg = table['label_group'] == 'app', table['label_group'] == 'background'
    rank = {'low': 0, 'medium': 1, 'high': 2}
    conf = table['confidence'].map(rank).fillna(-1)
    ft_ok = is_app & (conf >= rank[cfg7['finetune_min_confidence']])
    ev_ok = is_app & (conf >= rank[cfg7['eval_min_confidence']])
    if not cfg7.get('background_in_pools', True):     # app classes only in finetune / val / test
        is_bg = pd.Series(False, index=table.index)

    splits = {'seeds': {}, 'loso': leave_one_source_out(caps)}
    stats_md = ['# Dataset statistics (preprocessing v2)', '',
                f'Run: `{ctx.run_dir.name}`', '',
                '## Captures', '', _md_table(caps.groupby(['source', 'capture_class']).size().rename('captures')),
                '', '## Label cleaning: capture-level label -> per-flow outcome', '',
                _md_table(table.assign(outcome=np.where(is_app, 'app_' + table['confidence'], table['label_group']))
                          .pivot_table(index='capture_class', columns='outcome', values='flow_id',
                                       aggfunc='count', fill_value=0))]

    for seed in cfg7['split']['seeds']:
        split = split_captures(caps, cfg7, seed, log)
        splits['seeds'][str(seed)] = split
        sp = table['capture_id'].map(split)
        member = {
            'pretrain': (sp == 'train') & (table['n_data_pkts'] >= cfg7['pretrain_min_pkts']),
            'finetune': (sp == 'train') & (ft_ok | is_bg),
            'val': (sp == 'val') & (ev_ok | is_bg),
            'test': (sp == 'test') & (ev_ok | is_bg),
            'test_uncertain': (sp == 'test') & (table['label_group'] == 'uncertain'),
        }
        t = table.assign(split=sp)
        t['pool'] = [','.join(p for p in POOLS if member[p].iloc[i]) for i in range(len(t))]
        t.to_parquet(ctx.path('pools', str(seed), 'index.parquet'), index=False)
        for p in POOLS:
            ctx.path('pools', str(seed), f'{p}.txt').write_text('\n'.join(t.loc[member[p], 'flow_id']) + '\n')

        # nested label-efficiency subsets of finetune, by capture
        rng = np.random.RandomState(seed)
        train_caps = caps[caps['capture_id'].map(split) == 'train']
        order = {cls: g['capture_id'].to_numpy()[rng.permutation(len(g))]
                 for cls, g in train_caps.groupby('capture_class')}
        for frac in cfg7['label_fractions']:
            keep = {c for ids in order.values() for c in ids[:max(1, math.ceil(frac * len(ids)))]}
            sub = member['finetune'] & t['capture_id'].isin(keep)
            ctx.path('pools', str(seed), f'finetune_{round(frac * 100)}.txt').write_text(
                '\n'.join(t.loc[sub, 'flow_id']) + '\n')

        ft_ids = t.loc[member['finetune'], 'flow_id']
        if len(ft_ids) == 0:
            log.warning('step7: seed %d has an EMPTY finetune pool — scalers are the identity. '
                        'Fill domains.yaml (Step 5) or lower finetune_min_confidence.', seed)
        scalers = fit_scalers(store.load(ft_ids))
        ctx.path('pools', str(seed), 'scalers.json').write_text(json.dumps(scalers))

        counts = pd.DataFrame({p: t[member[p]].groupby('label', dropna=False).size() for p in POOLS}) \
            .fillna(0).astype(int)
        counts.index = counts.index.map(lambda x: 'unlabelled' if x is None or x != x else x)
        stats_md += ['', f'## Seed {seed}', '',
                     'Captures per split: ' + json.dumps(pd.Series(split).value_counts().to_dict()), '',
                     '### Flows per label and pool', '', _md_table(counts), '',
                     '### Labelled flows (finetune / val / test) per class, split and source', '',
                     _md_table(t[t['pool'].str.contains('finetune|val|test') & (t['label_id'] >= 0)]
                               .pivot_table(index='label', columns=['split', 'source'], values='flow_id',
                                            aggfunc='count', fill_value=0))]
        log.info('step7: seed %s pools: %s', seed, {p: int(member[p].sum()) for p in POOLS})

    ctx.path('splits.json').write_text(json.dumps(splits, indent=2))
    ctx.path('dataset_stats.md').write_text('\n'.join(stats_md) + '\n')
