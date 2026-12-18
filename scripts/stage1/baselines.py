"""Stage 1, network-level table: honest baselines on VLC (v2 pipeline), frozen v2 folds.

Methods (all on the same folds; GBDT and Net-JEPA v1 on model seeds 0, 1, 2; kNN is deterministic):
  gbdt        no-context GBDT on per-flow statistics: Step 6 S (19) + H (26). HistGradientBoosting,
              max_iter 300, learning_rate 0.1, class_weight balanced. Fixed before any result.
  gbdt_p      the same GBDT with the host features P (5) appended to S + H (Stage 2 item 1b).
  knn         kNN, L1 (manhattan), k = 5, on the raw first N = 32 packets of Step 6 X:
              size (IP length / 1500), direction, inter-arrival channel. Fixed before any result.
  netjepa_v1  the v1 Net-JEPA model through the v2 adapter (scripts/stage1/run_netjepa_v1*.sh):
              its cosine-kNN read-out predictions on the test pool. Context input S, H, P (+ burst).
  netjepa_v1_noP  the same model with P left out of the context input (--no-host-context).

Also reported: per-app (unit) test flow counts and recall (apps share classes, so per-app
precision / F1 is not defined; the class F1 table gives the class level), and a group-weighted
macro-F1 where every flow counts 1 / (flows of its test group), so each test group weighs the same.

Training set: the fold's finetune pool (app-labelled flows, confidence >= medium, all classes).
Primary macro-F1: test flows of app units that pass the label floor (>= 30 labelled training flows
in every fold), mean F1 over the classes of those units. Pooled over the 3 test folds (every
capture is tested exactly once), averaged over seeds; 95% CI from a bootstrap over test groups.

Probes on each representation (stats = S+H, raw = first-N X, netjepa = test embeddings):
  source probe   n/a: one source (VLC) in this table; see Stage 0b (VLC vs 5G = 0.994)
  OS probe       Linux vs Windows capture host, within class, StratifiedGroupKFold(3) by capture
                 (the within-source stand-in for a source probe)
  capture probe  which capture a flow comes from, within class, 2-fold stratified over flows;
                 balanced accuracy vs chance 1 / n_captures

Stage 3 table (``--table stage3``; no P anywhere): gbdt, knn, netjepa_v1_noP (Stage 2 runs) and the
Stage 3 flow-level methods from RUN_DIR/stage3/<method>/f<k>_s<s>/<readout>/test_predictions.npz:
netjepa (fixed Net-JEPA), mae, contrastive, random (init), netjepa_vicreg (ablation), each with the
read-outs knn (cosine kNN on z) and ft (fine-tune).

Usage: PYTHONPATH=src:scripts/stage1 .venv/bin/python scripts/stage1/baselines.py RUN_DIR [--table stage3]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from evalkit import bootstrap_groups, group_scores, macro_f1, per_class_f1
from netjepa_prep.v2.config import RunContext
from netjepa_prep.v2.folds import load_folds
from netjepa_prep.v2.step7_assemble import capture_key
from netjepa_prep.v2.store import FeatureStore, load_pool

FLOOR, N_RAW, K = 30, 32, 5
SEEDS = (0, 1, 2)
X_RAW = [0, 1, 2]                    # size, dir, iat


def stats(d):
    return np.hstack([d['S'], d['H']])


def stats_p(d):
    return np.hstack([d['S'], d['H'], d['P']])


def raw(d):
    return d['X'][:, :N_RAW, X_RAW].reshape(len(d['X']), -1)


def capture_probe(R, y, cap, metric='hgb') -> tuple[float, float, int]:
    accs, chance, w = [], [], []
    for c in np.unique(y):
        m = y == c
        caps, n = np.unique(cap[m], return_counts=True)
        keep = np.isin(cap, caps[n >= 4]) & m
        if len(np.unique(cap[keep])) < 2:
            continue
        Xc, yc = R[keep], cap[keep]
        pred = np.empty(len(yc), dtype=object)
        for tr, te in StratifiedKFold(2, shuffle=True, random_state=0).split(Xc, yc):
            clf = (HGB(max_iter=200, random_state=0) if metric == 'hgb'
                   else KNeighborsClassifier(K, metric=metric))
            u = np.unique(yc[tr])
            pred[te] = u[clf.fit(Xc[tr], np.searchsorted(u, yc[tr])).predict(Xc[te])]
        accs.append(balanced_accuracy_score(yc, pred.astype(str))); chance.append(1 / len(np.unique(yc)))
        w.append(keep.sum())
    if not accs:
        return float('nan'), float('nan'), 0
    w = np.asarray(w, float)
    return float(np.average(accs, weights=w)), float(np.average(chance, weights=w)), len(accs)


def os_probe(R, y, os_, cap, metric='hgb') -> tuple[float, int]:
    accs, w = [], []
    for c in np.unique(y):
        m = y == c
        if any(len(np.unique(cap[m & (os_ == o)])) < 2 for o in ('linux', 'windows')):
            continue
        Xc, oc, gc = R[m], os_[m], cap[m]
        pred = np.empty(len(oc), dtype=object)
        n_split = min(3, min(len(np.unique(gc[oc == o])) for o in ('linux', 'windows')))
        for tr, te in StratifiedGroupKFold(n_split, shuffle=True, random_state=0).split(Xc, oc, gc):
            clf = (HGB(max_iter=200, random_state=0) if metric == 'hgb'
                   else KNeighborsClassifier(K, metric=metric))
            u = np.unique(oc[tr])
            pred[te] = u[clf.fit(Xc[tr], np.searchsorted(u, oc[tr])).predict(Xc[te])]
        accs.append(balanced_accuracy_score(oc, pred.astype(str))); w.append(m.sum())
    if not accs:
        return float('nan'), 0
    return float(np.average(accs, weights=np.asarray(w, float))), len(accs)


STAGE3 = [('netjepa', 'jepa'), ('mae', 'mae'), ('contrastive', 'contrastive'), ('random', 'random'),
          ('netjepa_vicreg', 'jepa_vicreg')]


def main(run: Path, table: str = 'stage1') -> None:
    ctx = RunContext.open(run)
    store = FeatureStore(ctx)
    F = load_folds()
    man = pd.read_parquet(run / 'manifest.parquet')
    man['key'] = capture_key(man)
    key_of = dict(zip(man.capture_id, man.key))
    unit_of = {k: f"{m['source']}|{m['app']}" for k, m in F['meta'].items()}
    if table == 'stage3':
        nj_dirs = {'netjepa_v1_noP': lambda k, s: run / 'stage1' / 'netjepa_v1_noP' / f'f{k}_s{s}' / 'test_predictions.npz'}
        for name, d in STAGE3:
            for ro, sub in (('knn', 'knn'), ('ft', 'finetune')):
                nj_dirs[f'{name}_{ro}'] = (lambda d_, sub_: lambda k, s: run / 'stage3' / d_ / f'f{k}_s{s}' / sub_
                                           / 'test_predictions.npz')(d, sub)
    else:
        nj_dirs = {n: (lambda n_: lambda k, s: run / 'stage1' / n_ / f'f{k}_s{s}' / 'test_predictions.npz')(n)
                   for n in ('netjepa_v1', 'netjepa_v1_noP')}

    rows, train_counts = [], {}
    reps = {'stats': [], 'stats_p': [], 'raw': [], **{n: [] for n in nj_dirs}}
    for k in range(3):
        tr, te = load_pool(ctx, k, 'finetune', store), load_pool(ctx, k, 'test', store)
        tr_unit = pd.Series([unit_of[key_of[c]] for c in tr['capture_id']])
        train_counts[k] = tr_unit.value_counts().to_dict()
        base = pd.DataFrame({'fold': k, 'flow_id': te['flow_id'], 'capture_id': te['capture_id'],
                             'group': [F['groups'][key_of[c]] for c in te['capture_id']],
                             'unit': [unit_of[key_of[c]] for c in te['capture_id']],
                             'os': [key_of[c].split('_')[1] for c in te['capture_id']], 'y': te['label']})
        for s in SEEDS:
            clf = HGB(max_iter=300, learning_rate=0.1, class_weight='balanced', random_state=s)
            rows.append(base.assign(method='gbdt', seed=s, pred=clf.fit(stats(tr), tr['label']).predict(stats(te))))
            if table != 'stage3':
                clf = HGB(max_iter=300, learning_rate=0.1, class_weight='balanced', random_state=s)
                rows.append(base.assign(method='gbdt_p', seed=s,
                                        pred=clf.fit(stats_p(tr), tr['label']).predict(stats_p(te))))
        lab = np.unique(tr['label'])                     # integer codes (sklearn kNN fails on str labels)
        knn = KNeighborsClassifier(K, metric='manhattan').fit(raw(tr), np.searchsorted(lab, tr['label']))
        p = lab[knn.predict(raw(te))]
        for s in SEEDS:
            rows.append(base.assign(method='knn', seed=s, pred=p))
        reps['stats'].append((base, stats(te))); reps['stats_p'].append((base, stats_p(te)))
        reps['raw'].append((base, raw(te)))
        for name, path_of in nj_dirs.items():
            for s in SEEDS:
                f = path_of(k, s)
                if not f.exists():
                    continue
                z = np.load(f, allow_pickle=True)
                cl = list(z['classes'])
                nj = pd.DataFrame({'flow_id': z['flow_id'], 'pred': [cl[i] for i in z['pred']]})
                rows.append(base.merge(nj, on='flow_id').assign(method=name, seed=s))
                if s == 0:
                    emb = pd.DataFrame(z['emb']).assign(flow_id=z['flow_id']).set_index('flow_id').loc[base.flow_id]
                    reps[name].append((base, emb.to_numpy()))
    df = pd.concat(rows, ignore_index=True)

    units = sorted(set(unit_of[key_of[c]] for c in man.capture_id if key_of[c] in unit_of
                       and key_of[c] in set(F['captures'])))
    tc = pd.DataFrame(train_counts).reindex(units).fillna(0).astype(int)
    excluded = sorted(tc.index[tc.min(axis=1) < FLOOR])
    prim = df[~df.unit.isin(excluded)]
    classes = sorted(prim.y.unique())
    ex_classes = sorted(set(df[df.unit.isin(excluded)].y.unique()) - set(classes))
    order = ('gbdt', 'gbdt_p', 'knn', 'netjepa_v1', 'netjepa_v1_noP') + tuple(n for n in nj_dirs if n not in
                                                                             ('netjepa_v1', 'netjepa_v1_noP'))
    methods = [m for m in order if m in set(df.method)]

    def shown(pair: str) -> bool:                     # stage3: only pairs with GBDT, and P2 / P3 pairs
        if table != 'stage3':
            return True
        a, b = pair.split(' - ')
        return 'gbdt' in (a, b) or {a, b} in ({'netjepa_ft', 'random_ft'}, {'netjepa_knn', 'random_knn'},
                                              {'netjepa_knn', 'netjepa_v1_noP'}, {'netjepa_ft', 'netjepa_v1_noP'},
                                              {'mae_knn', 'netjepa_knn'}, {'contrastive_knn', 'netjepa_knn'},
                                              {'mae_ft', 'netjepa_ft'}, {'contrastive_ft', 'netjepa_ft'},
                                              {'netjepa_knn', 'netjepa_vicreg_knn'}, {'netjepa_ft', 'netjepa_vicreg_ft'})
    n_nj = {n: df[df.method == n].groupby(['fold', 'seed']).ngroups for n in nj_dirs}
    pd.set_option('display.width', 250)
    print(f'run {run.name}; folds sha {open("data/folds/folds.json.sha256").read().split()[0][:12]}; '
          f'Net-JEPA runs found: ' + ', '.join(f'{n} {c}/9' for n, c in n_nj.items()))
    print(f'labelled training flows per unit and fold:\n{tc.to_string()}')
    print(f'excluded by the floor ({FLOOR}): {excluded}; primary classes {classes}; '
          f'test flows in primary set {len(prim[(prim.method == "gbdt") & (prim.seed == 0)])}')

    boot = bootstrap_groups({m: prim[prim.method == m] for m in methods}, classes)
    boot_gw = bootstrap_groups({m: prim[prim.method == m] for m in methods}, classes, weighted=True)
    summary, perclass, spread = [], {}, {}
    gs = {m: group_scores(prim[prim.method == m]) for m in methods}
    for m in methods:
        d = prim[prim.method == m]
        seed_f1 = [macro_f1(ds.y, ds.pred, classes) for _, ds in d.groupby('seed')]
        fold_f1 = {f: np.mean([macro_f1(dd.y, dd.pred, classes) for _, dd in df_.groupby('seed')])
                   for f, df_ in d.groupby('fold')}
        perclass[m] = {c: np.mean([per_class_f1(ds.y, ds.pred, classes)[c] for _, ds in d.groupby('seed')])
                       for c in classes}
        pt, lo, hi = boot[m]
        gpt, glo, ghi = boot_gw[m]
        summary.append(dict(method=m, macro_f1=round(pt, 3), ci95=f'[{lo:.3f}, {hi:.3f}]',
                            macro_f1_gw=round(gpt, 3), ci95_gw=f'[{glo:.3f}, {ghi:.3f}]',
                            fold0=round(fold_f1.get(0, np.nan), 3), fold1=round(fold_f1.get(1, np.nan), 3),
                            fold2=round(fold_f1.get(2, np.nan), 3),
                            fold_sd=round(float(np.std(list(fold_f1.values()), ddof=1)), 3) if len(fold_f1) > 1 else np.nan,
                            seed_sd=round(float(np.std(seed_f1, ddof=1)) if len(seed_f1) > 1 else 0.0, 3),
                            group_sd=round(float(gs[m].std(ddof=1)), 3), n_groups=len(gs[m])))
    S = pd.DataFrame(summary).set_index('method')

    probe = {}
    for name, metric in [('stats', 'hgb'), ('stats_p', 'hgb'), ('raw', 'manhattan')] + [(n, 'cosine') for n in nj_dirs]:
        if not reps[name]:
            continue
        cp = [capture_probe(R, b.y.to_numpy(), b.capture_id.to_numpy(), metric) for b, R in reps[name]]
        R = np.vstack([r for _, r in reps[name]]); b = pd.concat([b for b, _ in reps[name]], ignore_index=True)
        op = os_probe(R, b.y.to_numpy(), b.os.to_numpy(), b.capture_id.to_numpy(), metric)
        probe[name] = dict(capture_probe=round(np.nanmean([c[0] for c in cp]), 3),
                           capture_chance=round(np.nanmean([c[1] for c in cp]), 3),
                           os_probe=round(op[0], 3), os_probe_classes=op[1], source_probe='n/a (one source)')
    rep_of = {'gbdt': 'stats', 'gbdt_p': 'stats_p', 'knn': 'raw', **{n: n for n in nj_dirs}}
    for col in ('source_probe', 'os_probe', 'capture_probe', 'capture_chance'):
        S[col] = [probe.get(rep_of[m], {}).get(col, np.nan) for m in S.index]
    print('\n## Network-level table (VLC, v2 pipeline), primary set\n'); print(S.to_string())
    print('\n## Per-class F1 (primary classes), mean over seeds\n')
    print(pd.DataFrame(perclass).T.round(3).to_string())
    print('\n## Per-app test flows and recall (all units; primary units first), mean over seeds\n')
    one = df[(df.method == methods[0]) & (df.seed == df.seed.min())]
    app = one.groupby(['unit', 'y']).agg(test_flows=('flow_id', 'size'), test_groups=('group', 'nunique'))
    app['share_of_class'] = (app.test_flows / app.groupby('y').test_flows.transform('sum')).round(3)
    for m in methods:
        d = df[df.method == m]
        app[m] = d.assign(ok=d.y == d.pred).groupby(['seed', 'unit', 'y']).ok.mean().groupby(['unit', 'y']).mean()
    app['primary'] = [u not in excluded for u, _ in app.index]
    app = app.reset_index().sort_values(['primary', 'y', 'unit'], ascending=[False, True, True])
    print(app.round(3).to_string(index=False))
    print('\n## Paired differences in macro-F1, bootstrap over test groups (descriptive; not the pre-registered tests)\n')
    for kname, v in boot.items():
        if ' - ' in kname and shown(kname):
            print(f'  {kname:28s} {v[0]:+.3f}  95% CI [{v[1]:+.3f}, {v[2]:+.3f}]')
    print('\n## Per-group spread (for the power analysis; per-group score = accuracy of the group\'s flows)\n')
    for m in methods:
        print(f'  {m:12s} per-group score mean {gs[m].mean():.3f}, SD {gs[m].std(ddof=1):.3f} (n {len(gs[m])})')
    pair_sd = {}
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            dlt = (gs[a] - gs[b]).dropna()
            pair_sd[f'{a} - {b}'] = float(dlt.std(ddof=1))
            if not shown(f'{min(a, b)} - {max(a, b)}'):
                continue
            print(f'  per-group difference {a} - {b}: mean {dlt.mean():+.3f}, SD {dlt.std(ddof=1):.3f}')
    print('\n## Excluded units (below the floor), exploratory: F1 of their classes\n')
    exd = df[df.unit.isin(excluded)]
    allc = sorted(df.y.unique())
    for m in methods:
        d = df[df.method == m]
        f1s = {c: np.mean([per_class_f1(ds.y, ds.pred, allc)[c] for _, ds in d.groupby('seed')]) for c in ex_classes}
        acc = exd[exd.method == m].pipe(lambda x: (x.y == x.pred).mean())
        print(f'  {m:12s} ' + '  '.join(f'{c} F1 {v:.3f}' for c, v in f1s.items()) + f'  | accuracy on their flows {acc:.3f}')
    print('\n## Probes\n'); print(pd.DataFrame(probe).T.to_string())
    out = run / ('stage3' if table == 'stage3' else 'stage1') / 'baselines_predictions.parquet'
    out.parent.mkdir(exist_ok=True)
    df.to_parquet(out, index=False)
    print('\n## Paired differences, group-weighted macro-F1 (descriptive)\n')
    for kname, v in boot_gw.items():
        if ' - ' in kname and shown(kname):
            print(f'  {kname:28s} {v[0]:+.3f}  95% CI [{v[1]:+.3f}, {v[2]:+.3f}]')
    print('\n' + json.dumps({'summary': S.reset_index().to_dict('records'), 'pair_group_sd': pair_sd,
                             'excluded': excluded, 'classes': classes}, default=float))


if __name__ == '__main__':
    main(Path(sys.argv[1]), 'stage3' if '--table' in sys.argv and sys.argv[sys.argv.index('--table') + 1] == 'stage3'
         else 'stage1')
