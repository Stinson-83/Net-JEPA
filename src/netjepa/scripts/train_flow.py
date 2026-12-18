"""Stage 3: pretrain one flow-level method on one frozen fold, then two read-outs.

  python -m netjepa.scripts.train_flow --run-dir RUN --fold K --seed S --method METHOD --out DIR
         [--device cuda] [--steps 3000]

METHOD: jepa (Net-JEPA, SIGReg) | jepa_vicreg (ablation) | mae | contrastive | random (no pretraining)

Equal compute for every pretrained method: the same optimiser (AdamW, lr 3e-4, wd 0.05, 5% warm-up
then cosine), batch 256, ``--steps`` optimiser steps on the fold's pretrain pool (train captures
only; exact-duplicate packet sequences removed, validation 03 item 2e). Input: Step 6 X only
(standardised with the fold's Step 7 scalers), no S / H / P / B.

Read-outs (fixed, the same for every method, no model selection on test):
  knn        cosine kNN (k 5) on z: finetune pool -> test pool
  finetune   encoder + attention pool + linear head, cross-entropy, class-balanced sampling,
             30 epochs, AdamW lr 1e-4 (backbone) / 1e-3 (head), batch 128
Writes DIR/{knn,finetune}/test_predictions.npz (flow_id, y, pred, emb, classes) and results.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

from netjepa.datasets.availability import apply as apply_availability
from netjepa.model.flow_jepa import FlowClassifier, FlowContrastive, FlowJEPA, FlowMAE, FlowRandom
from netjepa.training.masking import sample_masks
from netjepa_prep.v2.config import RunContext
from netjepa_prep.v2.store import FeatureStore, load_scalers, pool_table

BATCH, LR, WD, WARM = 256, 3e-4, 0.05, 0.05
FT_EPOCHS, FT_BATCH, FT_LR_BB, FT_LR_HEAD, KNN_K = 30, 128, 1e-4, 1e-3, 5


def load(ctx: RunContext, fold: int, pool: str, store: FeatureStore, scal: dict, avail: str | None = None) -> dict:
    """``pool`` 'all_app': every app-labelled flow of the finetune / val / test pools (cross-source
    evaluation, with the TRAINING run's scalers passed in ``scal``)."""
    t = pool_table(ctx, fold)
    if pool == 'all_app':
        t = t[t['pool'].str.split(',').map(lambda ps: bool({'finetune', 'val', 'test'} & set(ps)))
              & (t['label_group'] == 'app')]
    else:
        t = t[t['pool'].str.split(',').map(lambda ps: pool in ps)]
    d = apply_availability(store.load(t['flow_id']), avail)
    t = t.set_index('flow_id').loc[d['flow_id']]
    mean, std = np.asarray(scal['X']['mean'], np.float32), np.asarray(scal['X']['std'], np.float32)
    x = ((d['X'] - mean) / std) * d['X_mask'][..., None]
    return {'X': torch.as_tensor(x, dtype=torch.float32), 'M': torch.as_tensor(d['X_mask']),
            'len': d['X_mask'].sum(1), 'flow_id': d['flow_id'], 'label': t['label'].to_numpy()}


def dedup(d: dict) -> dict:
    keys = [hashlib.sha1(x[m].tobytes()).hexdigest() for x, m in zip(d['X'].numpy(), d['M'].numpy())]
    _, first = np.unique(keys, return_index=True)
    keep = np.sort(first)
    return {k: (v[keep] if not isinstance(v, torch.Tensor) else v[torch.as_tensor(keep)]) for k, v in d.items()}


def build(method: str, n_features: int):
    if method in ('jepa', 'jepa_vicreg'):
        return FlowJEPA(n_features, reg='sigreg' if method == 'jepa' else 'vicreg',
                        lam=0.05 if method == 'jepa' else 1.0)
    return {'mae': FlowMAE, 'contrastive': FlowContrastive, 'random': FlowRandom}[method](n_features)


def pretrain(model, method: str, data: dict, steps: int, device, rng: np.random.Generator, log) -> None:
    if method == 'random':
        return
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    warm = int(WARM * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    n = len(data['flow_id'])
    model.train()
    t0 = time.time()
    for step in range(steps):
        idx = torch.as_tensor(rng.choice(n, min(BATCH, n), replace=False))
        x, m = data['X'][idx].to(device), data['M'][idx].to(device)
        lens = data['len'][idx.numpy()]
        masks = sample_masks(lens, rng, max_len=x.size(1)).to(device)
        if method == 'contrastive':
            out = model.loss(x, m, masks, sample_masks(lens, rng, max_len=x.size(1)).to(device))
        else:
            out = model.loss(x, m, masks)
        opt.zero_grad(set_to_none=True)
        out['loss'].backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if hasattr(model, 'update_target'):       # EMA momentum 0.996 -> 1.0, cosine per step
            model.update_target(1 - (1 - 0.996) * (math.cos(math.pi * step / steps) + 1) / 2)
        if step % 500 == 0 or step == steps - 1:
            log(f'[pretrain {step:5d}] ' + ' '.join(f'{k}={float(v):.4f}' for k, v in out.items())
                + f' ({time.time() - t0:.0f}s)')


@torch.no_grad()
def embed(fn, data, device) -> np.ndarray:
    out = []
    for i in range(0, len(data['flow_id']), 1024):
        out.append(fn(data['X'][i:i + 1024].to(device), data['M'][i:i + 1024].to(device)).float().cpu())
    return torch.cat(out).numpy()


def save(out: Path, te: dict, pred_idx: np.ndarray, emb: np.ndarray, classes: list) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'test_predictions.npz', flow_id=te['flow_id'], y=te['label'], pred=pred_idx, emb=emb,
             classes=np.asarray(classes))
    p = np.asarray(classes)[pred_idx]
    return {'accuracy': float(accuracy_score(te['label'], p)),
            'macro_f1_all_classes': float(f1_score(te['label'], p, average='macro'))}


def finetune(model, ft: dict, classes: list, device, rng: np.random.Generator, log) -> FlowClassifier:
    enc, pool = model.backbone()
    clf = FlowClassifier(enc, pool, len(classes)).to(device)
    y = torch.as_tensor(np.searchsorted(classes, ft['label']))
    w = 1.0 / np.bincount(y.numpy(), minlength=len(classes))[y.numpy()]
    w = w / w.sum()
    n = len(y)
    opt = torch.optim.AdamW([{'params': list(clf.encoder.parameters()) + list(clf.pool.parameters()), 'lr': FT_LR_BB},
                             {'params': clf.head.parameters(), 'lr': FT_LR_HEAD}], weight_decay=WD)
    clf.train()
    for ep in range(FT_EPOCHS):
        tot = 0.0
        for _ in range(max(1, n // FT_BATCH)):
            idx = torch.as_tensor(rng.choice(n, FT_BATCH, replace=True, p=w))
            loss = F.cross_entropy(clf(ft['X'][idx].to(device), ft['M'][idx].to(device)), y[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss)
        if ep % 10 == 0 or ep == FT_EPOCHS - 1:
            log(f'[finetune {ep:2d}] loss={tot / max(1, n // FT_BATCH):.4f}')
    return clf.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--method', required=True, choices=['jepa', 'jepa_vicreg', 'mae', 'contrastive', 'random'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument('--avail', default=None, help='feature availability mode (netjepa.datasets.availability)')
    ap.add_argument('--cross-eval', default=None, help='also predict every app flow of this run (kNN and fine-tune)')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'log.txt', 'a')

    def log(s):
        print(s, flush=True)
        logf.write(s + '\n'); logf.flush()

    dev = torch.device(a.device)
    ctx = RunContext.open(a.run_dir)
    store, scal = FeatureStore(ctx), load_scalers(ctx, a.fold)
    pre = dedup(load(ctx, a.fold, 'pretrain', store, scal, a.avail))
    ft, te = load(ctx, a.fold, 'finetune', store, scal, a.avail), load(ctx, a.fold, 'test', store, scal, a.avail)
    classes = sorted(set(ft['label']))
    log(f'fold {a.fold} seed {a.seed} method {a.method}: pretrain {len(pre["flow_id"])} (dedup), '
        f'finetune {len(ft["flow_id"])}, test {len(te["flow_id"])}, classes {classes}')
    model = build(a.method, pre['X'].size(-1)).to(dev)
    pretrain(model, a.method, pre, a.steps, dev, rng, log)
    model.eval()
    res = {'method': a.method, 'fold': a.fold, 'seed': a.seed, 'steps': a.steps if a.method != 'random' else 0,
           'n_pretrain': len(pre['flow_id']), 'classes': classes}
    z_ft, z_te = embed(model.embed, ft, dev), embed(model.embed, te, dev)
    knn = KNeighborsClassifier(KNN_K, metric='cosine').fit(z_ft, np.searchsorted(classes, ft['label']))
    res['knn'] = save(out / 'knn', te, knn.predict(z_te), z_te, classes)
    clf = finetune(model, ft, classes, dev, rng, log)
    logits = embed(clf, te, dev)
    res['finetune'] = save(out / 'finetune', te, logits.argmax(1), embed(clf.features, te, dev), classes)
    if a.cross_eval:
        cb = RunContext.open(a.cross_eval)
        xb = load(cb, 0, 'all_app', FeatureStore(cb), scal, a.avail)
        zb = embed(model.embed, xb, dev)
        for ro, pred, emb in (('knn', knn.predict(zb), zb),
                              ('finetune', embed(clf, xb, dev).argmax(1), embed(clf.features, xb, dev))):
            (out / 'cross' / ro).mkdir(parents=True, exist_ok=True)
            np.savez(out / 'cross' / ro / 'predictions.npz', flow_id=xb['flow_id'], y_name=xb['label'].astype(str),
                     pred=pred, emb=emb, classes=np.asarray(classes))
        res['cross_eval'] = {'run': a.cross_eval, 'n': len(xb['flow_id'])}
    res['avail'] = a.avail
    (out / 'results.json').write_text(json.dumps(res, indent=1))
    log(json.dumps({k: res[k] for k in ('knn', 'finetune')}))


if __name__ == '__main__':
    main()
