"""Read access to the Step 6 feature shards and Step 7 pools (numpy only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RunContext

ARRAYS = ('X', 'X_mask', 'B', 'B_mask', 'H', 'S', 'P', 'P_valid')


class FeatureStore:
    def __init__(self, run: RunContext | str | Path):
        self.ctx = run if isinstance(run, RunContext) else RunContext.open(run)
        self.index = pd.read_parquet(self.ctx.resolve('features', 'index.parquet'))
        self.schema = json.loads(self.ctx.resolve('feature_schema.json').read_text())

    def load(self, flow_ids=None) -> dict:
        """Arrays for ``flow_ids`` (in that order), or for every flow."""
        idx = self.index
        if flow_ids is not None:
            order = pd.DataFrame({'flow_id': list(flow_ids)})
            idx = order.merge(idx, on='flow_id', how='inner')
        n = len(idx)
        sh = self.schema['shapes']
        out = {'X': np.zeros((n, *sh['X']), np.float32), 'X_mask': np.zeros((n, sh['X'][0]), bool),
               'B': np.zeros((n, *sh['B']), np.float32), 'B_mask': np.zeros((n, sh['B'][0]), bool),
               'H': np.zeros((n, *sh['H']), np.float32), 'S': np.zeros((n, *sh['S']), np.float32),
               'P': np.zeros((n, *sh['P']), np.float32), 'P_valid': np.zeros(n, bool)}
        pos = np.arange(n)
        for shard, g in idx.assign(_pos=pos).groupby('shard', sort=False):
            with np.load(self.ctx.resolve('features', shard)) as z:
                rows = g['row'].to_numpy()
                for k in ARRAYS:
                    out[k][g['_pos'].to_numpy()] = z[k][rows]
        out['flow_id'] = idx['flow_id'].to_numpy()
        out['capture_id'] = idx['capture_id'].to_numpy()
        out['source'] = idx['source'].to_numpy()
        out['n_seq'] = idx['n_seq'].to_numpy()
        return out


def pool_table(ctx: RunContext, seed: int) -> pd.DataFrame:
    """flow_id, pool, label, label_id, ... for one split seed (Step 7 output)."""
    return pd.read_parquet(ctx.resolve('pools', str(seed), 'index.parquet'))


def load_pool(ctx: RunContext, seed: int, pool: str, store: FeatureStore | None = None) -> dict:
    """Features + labels of one pool. ``label_id`` is -1 for unlabelled flows."""
    t = pool_table(ctx, seed)
    t = t[t['pool'].str.split(',').map(lambda ps: pool in ps)]
    data = (store or FeatureStore(ctx)).load(t['flow_id'])
    t = t.set_index('flow_id').loc[data['flow_id']]
    data['label'] = t['label'].to_numpy()
    data['label_id'] = t['label_id'].to_numpy()
    data['capture_class'] = t['capture_class'].to_numpy()
    data['length_bucket'] = t['length_bucket'].to_numpy()
    data['is_app'] = (t['label_group'] == 'app').to_numpy()
    return data


def load_labels(ctx: RunContext) -> list[str]:
    return json.loads(ctx.resolve('labels.json').read_text())['classes']


def load_scalers(ctx: RunContext, seed: int) -> dict:
    return json.loads(ctx.resolve('pools', str(seed), 'scalers.json').read_text())


def standardise(data: dict, scalers: dict) -> dict:
    """Apply Step 7 scalers (fitted on the finetune pool). Padded slots stay 0."""
    out = dict(data)
    for k in ('X', 'B', 'H', 'S', 'P'):
        mean = np.asarray(scalers[k]['mean'], np.float32)
        std = np.asarray(scalers[k]['std'], np.float32)
        v = (data[k] - mean) / std
        if k in ('X', 'B'):
            v = v * data[f'{k}_mask'][..., None]
        out[k] = v.astype(np.float32)
    return out
