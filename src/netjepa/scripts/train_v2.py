"""Train Net-JEPA on preprocessing-v2 tensors.

    python -m netjepa.scripts.train_v2 --run-dir data/processed_v2/<run_id> --seed 0 \\
        --ckpt-dir checkpoints/v2 --device cuda [--phase all|1|2b|3] [--label-mode flow|capture]

Phase 1  JEPA pretraining on the `pretrain` pool (labels ignored): VICReg on
         predicted vs EMA-target latents of masked positions + the pooled-encoder
         alignment term, with timing / packet-loss degradation of the online view.
Phase 2b supervised contrastive fine-tuning on `finetune`, then alpha-centering.
Phase 3  frozen encoder, cosine k-NN fitted on `finetune`; scored on `val` and `test`.

The model is the original Net-JEPA architecture, run through netjepa.adapters.v2
(masking is still applied after fusion and the DBSCAN term is omitted because it
never activated — both are model-side issues outside the preprocessing work). Hyper-
parameters must be chosen on the val pool; test is only reported."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from netjepa.adapters.v2 import NetJEPAV2  # noqa: E402
from netjepa.datasets.v2 import (FlowDatasetV2, make_class_balanced_sampler,  # noqa: E402
                                     make_pretrain_sampler)
from netjepa.loss.supcon import supcon_loss  # noqa: E402
from netjepa.loss.vicreg import vicreg_loss  # noqa: E402
from netjepa.training.masking import adaptive_mask, masked_mean  # noqa: E402
from netjepa.training.scheduler import ema_momentum  # noqa: E402

DEFAULT_CFG = Path(__file__).resolve().parents[1] / 'configs' / 'v2_model_adapter.yaml'


def _to(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


def _save(model, path: Path, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state': model.state_dict(), **extra}, path)
    print(f'saved {path}')


def phase1(model, args, cfg, device) -> None:
    tr, loss_cfg, mk = cfg['training'], cfg['loss'], cfg['masking']
    ds = FlowDatasetV2(args.run_dir, args.seed, 'pretrain', augment=True, aug_kwargs=cfg['augmentation'],
                       availability=args.avail)
    loader = DataLoader(ds, batch_size=tr['batch_size'], sampler=make_pretrain_sampler(ds),
                        drop_last=True, num_workers=tr['num_workers'])
    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if 'target' not in n],
                            lr=tr['lr_phase1'], weight_decay=tr['weight_decay'])
    epochs = args.epochs1 or tr['phase1_epochs']
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    vic = dict(alpha=loss_cfg['vicreg_alpha'], beta=loss_cfg['vicreg_beta'], gamma=loss_cfg['vicreg_gamma'])
    for epoch in range(epochs):
        model.train()
        mom, total, n = ema_momentum(epoch), 0.0, 0
        for batch in loader:
            batch = _to(batch, device)
            true_len = max(int(batch['X_deg_mask'].sum(dim=1).median().item()), 2)
            visible, masked = adaptive_mask(true_len, mk['short_flow_threshold'],
                                             mk['short_flow_ratio'], mk['normal_flow_ratio'])
            fused = model.forward_online(batch, degraded=True)
            pred = model.core.predictor(fused[:, visible, :], masked)
            target = model.forward_target(batch)[:, masked, :].detach()
            loss, _ = vicreg_loss(pred, target, **vic)
            if loss_cfg['align_weight'] > 0:
                on = model.core.temporal_encoder(batch['X_deg'], batch['X_deg_mask'])
                with torch.no_grad():
                    tg = model.core.target_temporal(batch['X'], batch['X_mask'])
                align, _ = vicreg_loss(masked_mean(on, batch['X_deg_mask']).unsqueeze(1),
                                       masked_mean(tg, batch['X_mask']).unsqueeze(1).detach(), **vic)
                loss = loss + loss_cfg['align_weight'] * align
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_target(mom)
            total, n = total + loss.item(), n + 1
        sched.step()
        print(f'[phase1 {epoch:03d}] loss={total / max(n, 1):.4f} ema={mom:.4f}', flush=True)
    _save(model, Path(args.ckpt_dir) / 'phase1.pt', {'epoch': epochs})


def phase2b(model, args, cfg, device) -> None:
    tr = cfg['training']
    ds = FlowDatasetV2(args.run_dir, args.seed, 'finetune', label_mode=args.label_mode, availability=args.avail)
    loader = DataLoader(ds, batch_size=tr['batch_size'], sampler=make_class_balanced_sampler(ds),
                        drop_last=True, num_workers=tr['num_workers'])
    head = list(model.core.embed_head.parameters()) + (list(model.burst.parameters()) if model.burst else [])
    head_ids = {id(p) for p in head}
    encoder = [p for n, p in model.named_parameters()
               if id(p) not in head_ids and 'target' not in n and 'predictor' not in n]
    opt = torch.optim.AdamW([{'params': encoder, 'lr': tr['lr_phase2b_encoder']},
                             {'params': head, 'lr': tr['lr_phase2b_head']}], weight_decay=tr['weight_decay'])
    epochs = args.epochs2 or tr['phase2b_epochs']
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for epoch in range(epochs):
        model.train()
        total, n = 0.0, 0
        for batch in loader:
            batch = _to(batch, device)
            loss = supcon_loss(model.forward_downstream(batch), batch['label'], tr['supcon_temperature'])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total, n = total + loss.item(), n + 1
        sched.step()
        print(f'[phase2b {epoch:03d}] loss={total / max(n, 1):.4f}', flush=True)
    emb, _ = embed(model, ds, tr, device)                       # centering is still off here
    model.set_centering(torch.from_numpy(emb).mean(dim=0), tr['center_alpha'])
    _save(model, Path(args.ckpt_dir) / 'phase2b.pt', {'epoch': epochs, 'classes': ds.classes})


@torch.no_grad()
def embed(model, ds, tr, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out = []
    for batch in DataLoader(ds, batch_size=256, shuffle=False, num_workers=tr['num_workers']):
        out.append(model.forward_downstream(_to(batch, device)).cpu().numpy())
    emb = np.concatenate(out) if out else np.zeros((0, model.core.embed_dim), np.float32)
    return emb, ds.labels


def phase3(model, args, cfg, device) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neighbors import KNeighborsClassifier
    tr = cfg['training']
    sets = {p: FlowDatasetV2(args.run_dir, args.seed, p, label_mode=args.label_mode, availability=args.avail)
            for p in ('finetune', 'val', 'test')}
    x_tr, y_tr = embed(model, sets['finetune'], tr, device)
    knn = KNeighborsClassifier(n_neighbors=tr['knn_k'], metric='cosine').fit(x_tr, y_tr)
    classes = sets['finetune'].classes
    results = {'label_mode': args.label_mode, 'seed': args.seed, 'model_seed': args.model_seed,
               'host_context': not args.no_host_context,
               'classes': classes, 'n_train': int(len(y_tr))}
    for p in ('val', 'test'):
        x, y = embed(model, sets[p], tr, device)
        if not len(y):
            continue
        pred = knn.predict(x)
        Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(args.ckpt_dir) / f'{p}_predictions.npz', flow_id=sets[p].data['flow_id'],
                            y=y, pred=pred, emb=x, classes=np.asarray(classes))
        per_class = f1_score(y, pred, average=None, labels=list(range(len(classes))), zero_division=0)
        results[p] = {'n': int(len(y)), 'accuracy': float(accuracy_score(y, pred)),
                      'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
                      'per_class_f1': dict(zip(classes, per_class.round(4).tolist()))}
        print(f"[phase3] {p}: n={len(y)} accuracy={results[p]['accuracy']:.4f} macro_f1={results[p]['macro_f1']:.4f}")
    import joblib
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(knn, Path(args.ckpt_dir) / 'knn.joblib')
    if args.cross_eval:                       # cross-source: the other run's app flows, this run's scalers
        dsb = FlowDatasetV2(args.cross_eval, 0, 'all_app', availability=args.avail, scalers=sets['finetune'].scalers)
        x, _ = embed(model, dsb, tr, device)
        np.savez_compressed(Path(args.ckpt_dir) / 'cross_predictions.npz', flow_id=dsb.data['flow_id'],
                            y_name=dsb.label_names.astype(str), pred=knn.predict(x), emb=x, classes=np.asarray(classes))
        results['cross_eval'] = {'run': str(args.cross_eval), 'n': int(len(x))}
    (Path(args.ckpt_dir) / 'results.json').write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', required=True, help='preprocessing v2 run directory')
    ap.add_argument('--seed', type=int, default=0, help='split seed (Step 7); the fold id with split_method=frozen')
    ap.add_argument('--model-seed', type=int, default=None, help='torch / numpy seed (default: --seed)')
    ap.add_argument('--config', default=str(DEFAULT_CFG))
    ap.add_argument('--ckpt-dir', default='checkpoints/v2')
    ap.add_argument('--phase', default='all', choices=['all', '1', '2b', '3'])
    ap.add_argument('--label-mode', default='flow', choices=['flow', 'capture'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs1', type=int, default=None, help='override phase-1 epochs')
    ap.add_argument('--epochs2', type=int, default=None, help='override phase-2b epochs')
    ap.add_argument('--no-pretrain', action='store_true', help='ablation: skip phase 1')
    ap.add_argument('--num-workers', type=int, default=None, help='override training.num_workers')
    ap.add_argument('--threads', type=int, default=None, help='torch CPU threads')
    ap.add_argument('--no-host-context', action='store_true',
                    help='ablation: leave the host features P out of the context input')
    ap.add_argument('--avail', default=None, help='feature availability mode (netjepa.datasets.availability)')
    ap.add_argument('--cross-eval', default=None, help='after phase 3, kNN-predict every app flow of this run')
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.num_workers is not None:
        cfg['training']['num_workers'] = args.num_workers
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.model_seed is None:
        args.model_seed = args.seed
    torch.manual_seed(args.model_seed)
    np.random.seed(args.model_seed)
    random.seed(args.model_seed)
    device = torch.device(args.device if args.device != 'cuda' or torch.cuda.is_available() else 'cpu')
    from netjepa_prep.v2.config import RunContext
    shapes = json.loads(RunContext.open(args.run_dir).resolve('feature_schema.json').read_text())['shapes']
    model = NetJEPAV2(shapes, cfg['adapter']['burst_encoder'], cfg['adapter']['burst_dim'],
                      use_host_context=not args.no_host_context, **cfg['model']).to(device)
    ckpt = Path(args.ckpt_dir)

    def load(name: str) -> None:
        model.load_state_dict(torch.load(ckpt / name, map_location=device)['model_state'])

    if args.phase in ('all', '1') and not args.no_pretrain:
        phase1(model, args, cfg, device)
    if args.phase in ('all', '2b'):
        if args.phase == '2b' and not args.no_pretrain:
            load('phase1.pt')
        phase2b(model, args, cfg, device)
    if args.phase in ('all', '3'):
        if args.phase == '3':
            load('phase2b.pt')
        phase3(model, args, cfg, device)


if __name__ == '__main__':
    main()
