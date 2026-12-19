"""Stage 5 (exploratory): cross-source transfer, video_conferencing (VC) vs other.

Design pre-declared in docs/results_log.md ("Stage 5 cross-source transfer"). Runs:
scripts/stage5/run_transfer_gpu.sh on the derived runs s5_vlc_vcbin / s5_purdue_vcbin
(scripts/stage5/make_vcbin_runs.py). GBDT (S+H) and kNN (L1, raw first 32) are fitted here on the
source's fold-0 finetune pool, seeds 0-2, availability 'no_flags_payload'.

For each direction and method: precision, recall, F1 of VC on every labelled target flow (mean over
seeds, 95% CI by bootstrap over target captures with the 3 seeds pooled), the confusion matrix
(counts summed over seeds), the in-source reference (source fold-0 test pool), the source probe
(source-VC vs target-VC flows on the representation, seed 0) and a capture probe on the target
VC flows (seed 0). Then the pre-declared mechanism criterion for the degradation arms.

Usage: PYTHONPATH=src:scripts/stage1 .venv/bin/python -W ignore scripts/stage5/transfer_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

from baselines import capture_probe, raw, stats
from netjepa.datasets.availability import apply as avail
from netjepa_prep.v2.config import RunContext
from netjepa_prep.v2.store import FeatureStore, load_pool, pool_table

ROOT = Path('data/processed_v2')
RUNS = {'vlc': ROOT / 's5_vlc_vcbin', 'purdue': ROOT / 's5_purdue_vcbin'}
DIRS = {'vlc_to_purdue': ('vlc', 'purdue'), 'purdue_to_vlc': ('purdue', 'vlc')}
AV, POS, SEEDS, NB = 'no_flags_payload', 'video_conferencing', (0, 1, 2), 2000
FLOW = ['jepa', 'jepa_deg', 'mae', 'mae_deg', 'contrastive', 'random']
NAMES = {'jepa': 'Net-JEPA', 'jepa_deg': 'Net-JEPA + v1 degradation', 'mae': 'MAE', 'mae_deg': 'MAE + v1 degradation',
         'contrastive': 'contrastive', 'random': 'random init', 'netjepa_v1_noP': 'Net-JEPA v1 without P',
         'gbdt': 'GBDT', 'knn': 'kNN (raw)'}


def target_flows(name: str) -> dict:
    ctx = RunContext.open(RUNS[name])
    t = pool_table(ctx, 0)
    t = t[t['pool'].str.split(',').map(lambda ps: bool({'finetune', 'val', 'test'} & set(ps))) & (t.label_group == 'app')]
    d = avail(FeatureStore(ctx).load(t.flow_id), AV)
    t = t.set_index('flow_id').loc[d['flow_id']]
    d['label'], d['capture_id'] = t.label.to_numpy(), t.capture_id.to_numpy()
    return d


def prf(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    tp = np.sum((y == POS) & (p == POS)); fp = np.sum((y != POS) & (p == POS)); fn = np.sum((y == POS) & (p != POS))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def boot_f1(df: pd.DataFrame, rng_seed: int = 0) -> tuple[float, float]:
    """95% CI of F1 by resampling target captures (the seeds' predictions pooled)."""
    caps = df.capture_id.unique()
    g = {c: x for c, x in df.groupby('capture_id')}
    rng, out = np.random.RandomState(rng_seed), []
    for _ in range(NB):
        s = pd.concat([g[c] for c in rng.choice(caps, len(caps))])
        out.append(prf(s.y.to_numpy(), s.pred.to_numpy())[2])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_diff(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float, float]:
    """F1(a) - F1(b), paired bootstrap over target captures."""
    caps = a.capture_id.unique()
    ga, gb = {c: x for c, x in a.groupby('capture_id')}, {c: x for c, x in b.groupby('capture_id')}
    rng, out = np.random.RandomState(0), []
    for _ in range(NB):
        pick = rng.choice(caps, len(caps))
        sa, sb = pd.concat([ga[c] for c in pick]), pd.concat([gb[c] for c in pick])
        out.append(prf(sa.y.to_numpy(), sa.pred.to_numpy())[2] - prf(sb.y.to_numpy(), sb.pred.to_numpy())[2])
    pt = prf(a.y.to_numpy(), a.pred.to_numpy())[2] - prf(b.y.to_numpy(), b.pred.to_numpy())[2]
    return float(pt), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def neural_preds(src: str, m: str, s: int, ro: str | None):
    """(cross DataFrame flow_id/pred, in-source DataFrame flow_id/y/pred, cross emb, own-test emb) or None."""
    base = RUNS[src] / 'stage5' / 'transfer' / m / f's{s}'
    if m == 'netjepa_v1_noP':
        fc, fo = base / 'cross_predictions.npz', base / 'test_predictions.npz'
        if not fc.exists():
            return None
        zc, zo = np.load(fc, allow_pickle=True), np.load(fo, allow_pickle=True)
        cl = np.asarray(zo['classes'])
        own = pd.DataFrame({'flow_id': zo['flow_id'], 'y': cl[zo['y']], 'pred': cl[zo['pred']]})
        return (pd.DataFrame({'flow_id': zc['flow_id'], 'pred': cl[zc['pred']]}), own, zc['emb'], zo['emb'], zo['flow_id'])
    fc, fo = base / 'cross' / ro / 'predictions.npz', base / ro / 'test_predictions.npz'
    if not fc.exists():
        return None
    zc, zo = np.load(fc, allow_pickle=True), np.load(fo, allow_pickle=True)
    cl = np.asarray(zc['classes'])
    own = pd.DataFrame({'flow_id': zo['flow_id'], 'y': zo['y'], 'pred': cl[zo['pred']]})
    return (pd.DataFrame({'flow_id': zc['flow_id'], 'pred': cl[zc['pred']]}), own, zc['emb'], zo['emb'], zo['flow_id'])


def source_probe(Rs, gs, Rt, gt, metric) -> float:
    """Balanced accuracy of telling source-VC from target-VC flows (SGKF(3) by capture, seed 0)."""
    R, y, g = np.vstack([Rs, Rt]), np.r_[np.zeros(len(Rs)), np.ones(len(Rt))], np.r_[gs, gt]
    pred = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(R, y, g):
        clf = HGB(max_iter=200, random_state=0) if metric == 'hgb' else KNeighborsClassifier(5, metric=metric)
        pred[te] = clf.fit(R[tr], y[tr]).predict(R[te])
    return float(balanced_accuracy_score(y, pred))


def pick_caps(cap: np.ndarray, n: int = 60) -> np.ndarray:
    u = np.unique(cap)
    return np.isin(cap, np.random.RandomState(0).choice(u, min(n, len(u)), replace=False))


def main() -> None:
    T = {k: target_flows(k) for k in RUNS}
    rows, cms, preds, probes = [], {}, {}, {}
    for direction, (src, tgt) in DIRS.items():
        ctx = RunContext.open(RUNS[src])
        store = FeatureStore(ctx)
        tr = avail(load_pool(ctx, 0, 'finetune', store), AV)
        te_own = avail(load_pool(ctx, 0, 'test', store), AV)
        B = T[tgt]
        info = pd.DataFrame({'flow_id': B['flow_id'], 'y': B['label'], 'capture_id': B['capture_id']})
        own_caps = pd.Series(te_own['capture_id'], index=te_own['flow_id'])
        src_vc = te_own['label'] == POS
        tgt_vc = (B['label'] == POS) & pick_caps(B['capture_id']) if tgt == 'purdue' else B['label'] == POS
        cand = []
        for s in SEEDS:                                              # GBDT and kNN fitted here
            g = HGB(max_iter=300, learning_rate=0.1, class_weight='balanced', random_state=s).fit(stats(tr), tr['label'])
            cand.append(('gbdt', s, g.predict(stats(B)), g.predict(stats(te_own))))
            cl = np.unique(tr['label'])                     # kNN is deterministic: the same for every seed
            k = KNeighborsClassifier(5, metric='manhattan').fit(raw(tr), np.searchsorted(cl, tr['label']))
            cand.append(('knn', s, cl[k.predict(raw(B))], cl[k.predict(raw(te_own))]))
        for m, s, pc, po in cand:
            preds[(direction, m, s)] = info.assign(pred=pc)
            preds[(direction, m, s, 'own')] = pd.DataFrame({'y': te_own['label'], 'pred': po})
        probes[(direction, 'gbdt')] = source_probe(stats({'S': te_own['S'][src_vc], 'H': te_own['H'][src_vc]}),
                                                   te_own['capture_id'][src_vc],
                                                   stats({'S': B['S'][tgt_vc], 'H': B['H'][tgt_vc]}), B['capture_id'][tgt_vc], 'hgb')
        probes[(direction, 'knn')] = source_probe(raw({'X': te_own['X'][src_vc]}), te_own['capture_id'][src_vc],
                                                  raw({'X': B['X'][tgt_vc]}), B['capture_id'][tgt_vc], 'manhattan')
        for m in FLOW + ['netjepa_v1_noP']:
            for ro in ((None,) if m == 'netjepa_v1_noP' else ('knn', 'finetune')):
                key = m if ro is None else f'{m}_{"ft" if ro == "finetune" else "knn"}'
                for s in SEEDS:
                    r = neural_preds(src, m, s, ro)
                    if r is None:
                        continue
                    cross, own, ec, eo, eo_ids = r
                    preds[(direction, key, s)] = info.merge(cross, on='flow_id')
                    preds[(direction, key, s, 'own')] = own
                    if s == 0:
                        ec_df = pd.DataFrame(ec, index=cross.flow_id).loc[B['flow_id'][tgt_vc]].to_numpy()
                        eo_df = pd.DataFrame(eo, index=eo_ids).loc[te_own['flow_id'][src_vc]].to_numpy()
                        probes[(direction, key)] = source_probe(eo_df, te_own['capture_id'][src_vc], ec_df,
                                                                B['capture_id'][tgt_vc], 'cosine')
                        cp = capture_probe(ec_df, np.zeros(len(ec_df)).astype(str), B['capture_id'][tgt_vc], 'cosine')
                        probes[(direction, key, 'capture')] = cp[0]
        # capture probe for gbdt / knn on the same target VC flows
        probes[(direction, 'gbdt', 'capture')] = capture_probe(
            stats({'S': B['S'][tgt_vc], 'H': B['H'][tgt_vc]}), np.zeros(int(tgt_vc.sum())).astype(str), B['capture_id'][tgt_vc], 'hgb')[0]
        probes[(direction, 'knn', 'capture')] = capture_probe(
            raw({'X': B['X'][tgt_vc]}), np.zeros(int(tgt_vc.sum())).astype(str), B['capture_id'][tgt_vc], 'manhattan')[0]

    methods = ['gbdt', 'knn'] + [f'{m}_{r}' for m in FLOW for r in ('knn', 'ft')] + ['netjepa_v1_noP']
    out = {}
    for direction, (src, tgt) in DIRS.items():
        print(f'\n## {direction}: train {src} (fold-0 finetune pool), test every labelled {tgt} flow '
              f'(VC {int((T[tgt]["label"] == POS).sum())}, other {int((T[tgt]["label"] != POS).sum())}, '
              f'captures {len(np.unique(T[tgt]["capture_id"]))})\n')
        tab = []
        for m in methods:
            per = [prf(preds[(direction, m, s)].y.to_numpy(), preds[(direction, m, s)].pred.to_numpy())
                   for s in SEEDS if (direction, m, s) in preds]
            if not per:
                continue
            pooled = pd.concat([preds[(direction, m, s)] for s in SEEDS if (direction, m, s) in preds])
            lo, hi = boot_f1(pooled)
            own = [prf(preds[(direction, m, s, 'own')].y.to_numpy(), preds[(direction, m, s, 'own')].pred.to_numpy())[2]
                   for s in SEEDS if (direction, m, s, 'own') in preds]
            y, p = pooled.y.to_numpy(), pooled.pred.to_numpy()
            cm = dict(TP=int(np.sum((y == POS) & (p == POS))), FN=int(np.sum((y == POS) & (p != POS))),
                      FP=int(np.sum((y != POS) & (p == POS))), TN=int(np.sum((y != POS) & (p != POS))))
            pa = np.asarray(per)
            tab.append(dict(method=m, seeds=len(per), precision=pa[:, 0].mean(), recall=pa[:, 1].mean(), F1=pa[:, 2].mean(),
                            F1_sd=pa[:, 2].std(ddof=1) if len(per) > 1 else np.nan, F1_ci=f'[{lo:.3f}, {hi:.3f}]',
                            F1_in_source=float(np.mean(own)), source_probe=probes.get((direction, m), np.nan),
                            capture_probe=probes.get((direction, m, 'capture'), np.nan),
                            FPR=cm['FP'] / max(cm['FP'] + cm['TN'], 1), base_rate=float(np.mean(y == POS)), **cm))
        S = pd.DataFrame(tab).set_index('method')
        pd.set_option('display.width', 250)
        print(S.round(3).to_string())
        out[direction] = S.reset_index().to_dict('records')

    print('\n## Mechanism criterion (pre-declared): degraded arm recovers >= 1/2 of the plain -> v1-without-P F1 gap '
          '(kNN read-outs) in BOTH directions, and the CI of (degraded - plain) excludes 0\n')
    verdict = {}
    for base in ('jepa', 'mae'):
        ok = True
        for direction in DIRS:
            pool = lambda m: pd.concat([preds[(direction, m, s)] for s in SEEDS if (direction, m, s) in preds])
            if not all((direction, m, 0) in preds for m in (f'{base}_knn', f'{base}_deg_knn', 'netjepa_v1_noP')):
                print(f'  {base} {direction}: runs missing'); ok = False; continue
            plain, deg, v1 = pool(f'{base}_knn'), pool(f'{base}_deg_knn'), pool('netjepa_v1_noP')
            f = lambda d: prf(d.y.to_numpy(), d.pred.to_numpy())[2]
            gap = f(v1) - f(plain)
            d, lo, hi = boot_diff(deg, plain)
            frac = d / gap if gap > 0 else float('nan')
            passed = gap > 0 and frac >= 0.5 and lo > 0
            ok &= passed
            print(f'  {base:5s} {direction:14s} F1 plain {f(plain):.3f}, degraded {f(deg):.3f}, v1 without P {f(v1):.3f}; '
                  f'gap {gap:+.3f}, degraded - plain {d:+.3f} [{lo:+.3f}, {hi:+.3f}], recovered {frac:.2f} -> '
                  f'{"meets" if passed else "does not meet"}')
        verdict[base] = ok
        print(f'  {base}: {"SUPPORTED" if ok else "NOT SUPPORTED"} (both directions required)\n')
    out['mechanism'] = verdict
    (ROOT / 's5_vlc_vcbin' / 'stage5').mkdir(parents=True, exist_ok=True)
    (ROOT / 's5_vlc_vcbin' / 'stage5' / 'transfer_tables.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
