"""PyTorch dataset over the v2 feature shards.

Each item is a dict:
    X [N, 13]  X_mask [N]  B [K, 4]  B_mask [K]  H [26]  S [19]  P [5]  label []
(+ ``X_deg`` / ``X_deg_mask`` — a degraded view of X — when ``augment=True``; every
packet keeps its position in the degraded view, dropped packets are only masked).
Augmentation randomness: one RandomState per DataLoader worker and epoch, seeded from
``torch.initial_seed()`` (which PyTorch sets to base_seed + worker_id, with a fresh base_seed
every epoch); in the main process the dataset's own RandomState(seed) is used.
``X_mask`` / ``B_mask`` are True on real slots. Raw per-packet inputs and
masks are exposed as they are, so a model can mask at the INPUT (I-JEPA style)
without any change here.

label_mode
    'flow'     Step 5 per-flow labels (8 classes + Background); pools as built by Step 7.
    'capture'  capture-level labels (the original Net-JEPA setting, for comparison):
               every flow of a capture carries the capture's class; 'finetune' / 'val' / 'test' are then
               ALL flows of the train / val / test captures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from netjepa.datasets.availability import apply as apply_availability
from torch.utils.data import Dataset, WeightedRandomSampler, get_worker_info

from netjepa_prep.v2.config import RunContext
from netjepa_prep.v2.store import FeatureStore, load_labels, load_scalers, pool_table
from .augment_v2 import degrade

_SPLIT_OF_POOL = {'pretrain': 'train', 'finetune': 'train', 'val': 'val', 'test': 'test'}


class FlowDatasetV2(Dataset):
    def __init__(self, run_dir: str | Path, seed: int = 0, pool: str = 'finetune',
                 normalise: bool = True, augment: bool = False, label_mode: str = 'flow',
                 aug_kwargs: dict | None = None, availability: str | None = None,
                 scalers: dict | None = None):
        """``pool`` may also be 'all_app': every app-labelled flow of the finetune / val / test pools
        (cross-source evaluation). ``availability``: see netjepa.datasets.availability.
        ``scalers``: use these (e.g. the training run's) instead of this run's own."""
        ctx = RunContext.open(run_dir)
        table = pool_table(ctx, seed)
        if label_mode == 'capture' and pool != 'pretrain':
            self.classes = sorted(c for c in table['capture_class'].unique() if c != 'unknown')
            table = table[(table['split'] == _SPLIT_OF_POOL[pool]) & (table['capture_class'] != 'unknown')]
            table = table.assign(_y=table['capture_class'].map({c: i for i, c in enumerate(self.classes)}))
        elif pool == 'all_app':
            self.classes = load_labels(ctx)
            table = table[table['pool'].str.split(',').map(lambda ps: bool({'finetune', 'val', 'test'} & set(ps)))
                          & (table['label_group'] == 'app')]
        else:
            self.classes = load_labels(ctx)
            table = table[table['pool'].str.split(',').map(lambda ps: pool in ps)]
            table = table.assign(_y=table['label_id'])
        store = FeatureStore(ctx)
        self.data = apply_availability(store.load(table['flow_id']), availability)
        table = table.set_index('flow_id').loc[self.data['flow_id']]
        self.labels = table['_y'].to_numpy(np.int64) if '_y' in table else table['label_id'].to_numpy(np.int64)
        self.label_names = table['label'].to_numpy()          # -1 = unlabelled (pretrain pool)
        self.groups = np.where(table['label_group'].to_numpy() == 'app', 'app', 'other')
        self.buckets = table['length_bucket'].to_numpy()
        self.scalers = (scalers or load_scalers(ctx, seed)) if normalise else None
        if self.scalers is not None:
            self._mean = {k: np.asarray(self.scalers[k]['mean'], np.float32) for k in 'XBHSP'}
            self._std = {k: np.asarray(self.scalers[k]['std'], np.float32) for k in 'XBHSP'}
        self.augment = augment
        self.aug_kwargs = aug_kwargs or {}
        self.rng = np.random.RandomState(seed)
        self._rng_seed = None                                  # torch seed the worker RNG was built from
        self.shapes = store.schema['shapes']

    def _worker_rng(self) -> np.random.RandomState:
        if get_worker_info() is None:
            return self.rng
        seed = torch.initial_seed()
        if seed != self._rng_seed:                     # new worker, or new epoch
            self._rng_seed = seed
            self.rng = np.random.RandomState(seed % (2 ** 32))
        return self.rng

    def __len__(self) -> int:
        return len(self.labels)

    def _norm(self, key: str, v: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self.scalers is not None:
            v = (v - self._mean[key]) / self._std[key]
            if mask is not None:
                v = v * mask[:, None]
        return np.ascontiguousarray(v, np.float32)

    def __getitem__(self, i: int) -> dict:
        d = self.data
        x, xm = d['X'][i], d['X_mask'][i]
        item = {
            'X': torch.from_numpy(self._norm('X', x, xm)), 'X_mask': torch.from_numpy(xm.copy()),
            'B': torch.from_numpy(self._norm('B', d['B'][i], d['B_mask'][i])),
            'B_mask': torch.from_numpy(d['B_mask'][i].copy()),
            'H': torch.from_numpy(self._norm('H', d['H'][i])),
            'S': torch.from_numpy(self._norm('S', d['S'][i])),
            'P': torch.from_numpy(self._norm('P', d['P'][i])),
            'label': torch.tensor(int(self.labels[i]), dtype=torch.long),
            'flow_idx': torch.tensor(i, dtype=torch.long),
        }
        if self.augment:
            xd, md = degrade(x, xm, self._worker_rng(), **self.aug_kwargs)
            item['X_deg'] = torch.from_numpy(self._norm('X', xd, md))
            item['X_deg_mask'] = torch.from_numpy(md)
        return item


def _sampler(keys: np.ndarray) -> WeightedRandomSampler:
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inv]
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(keys), replacement=True)


def make_class_balanced_sampler(ds: FlowDatasetV2) -> WeightedRandomSampler:
    """Fine-tuning sampler: every class drawn equally often."""
    return _sampler(ds.labels)


def make_pretrain_sampler(ds: FlowDatasetV2) -> WeightedRandomSampler:
    """Pretraining sampler: balanced over (app vs background/uncertain) x length bucket."""
    return _sampler(np.char.add(np.char.add(ds.groups.astype(str), '|'), ds.buckets.astype(str)))
