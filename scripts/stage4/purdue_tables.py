"""Stage 4 item D: Purdue VCA tables (exploratory; Purdue is never pooled into the primary table).

1. Within-Purdue 4-app classification (webex / meet / teams / zoom) on the Purdue folds
   (capture-grouped 3-fold, strata app x scenario; data/processed_v2/purdue_folds/folds.json):
   GBDT (S+H), kNN (L1, raw first 32 size / dir / IAT), and the Stage 3 methods (kNN and fine-tune
   read-outs, seeds 0-2), all with feature availability 'no_flags_payload'. Macro-F1 with a group
   bootstrap (group = capture), group-weighted macro-F1, per-class F1, per-group SD and the
   per-group difference SD vs GBDT (with the implied MDE), capture probe and scenario probe.
2. Cross-source Teams: VLC -> Purdue Teams flows (recall of video_conferencing) and Purdue -> VLC
   Teams flows (recall of teams), for GBDT, Net-JEPA v1 without P and Net-JEPA (seed 0, folds
   0-2); source probe VLC Teams vs Purdue Teams on each representation.
3. Context check on the TCPBackground / UDPBackground scenarios (real concurrent traffic):
   no context vs stacked GBDT (mean level-1 probabilities of the host's past-60-s context flows,
   background / DNS excluded) vs the label-set oracle, on those test captures.

Usage: PYTHONPATH=src:scripts/stage1 .venv/bin/python scripts/stage4/purdue_tables.py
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
from scipy.stats import norm

from baselines import capture_probe, raw, stats
from evalkit import bootstrap_groups, group_scores, macro_f1, per_class_f1
from netjepa.datasets.availability import apply as avail
from netjepa_prep.v2.config import RunContext
from netjepa_prep.v2.step6_features import host_context  # noqa: F401  (documented dependency)
from netjepa_prep.v2.store import FeatureStore, load_pool

ROOT = Path('data/processed_v2')
RUN_P, RUN_V = ROOT / 'purdue4_s4', ROOT / 's2_vlc_e7bafeb6'
AV = 'no_flags_payload'
SEEDS = (0, 1, 2)
METHODS = [('netjepa', 'jepa'), ('mae', 'mae'), ('contrastive', 'contrastive'), ('random', 'random'),
           ('netjepa_vicreg', 'jepa_vicreg')]
WINDOW = 60.0
rng0 = np.random.RandomState(0)


def hgb(seed=0):
    return HGB(max_iter=300, learning_rate=0.1, class_weight='balanced', random_state=seed)


def npz(path: Path):
    z = np.load(path, allow_pickle=True)
    cl = list(z['classes'])
    return z, cl


def scenario_probe(R, y, scen, cap, metric) -> float:
    accs, w = [], []
    for c in np.unique(y):
        m = y == c
        Xc, sc, gc = R[m], scen[m], cap[m]
        if min(len(np.unique(gc[sc == s])) for s in np.unique(sc)) < 3:
            continue
        pred = np.empty(len(sc), dtype=object)
        for tr, te in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(Xc, sc, gc):
            clf = HGB(max_iter=200, random_state=0) if metric == 'hgb' else KNeighborsClassifier(5, metric=metric)
            u = np.unique(sc[tr])
            pred[te] = u[clf.fit(Xc[tr], np.searchsorted(u, sc[tr])).predict(Xc[te])]
        accs.append(balanced_accuracy_score(sc, pred.astype(str))); w.append(m.sum())
    return float(np.average(accs, weights=w)) if accs else float('nan')


def sub_caps(cap, y, n=30):
    """Capture-probe subsample: n random captures per class (fresh seed 0, so every representation gets the same captures)."""
    keep = np.zeros(len(cap), bool)
    for c in np.unique(y):
        caps, cnt = np.unique(cap[y == c], return_counts=True)
        caps = caps[cnt >= 8]          # captures with >= 8 flows of the class, so the 2-fold kNN probe has neighbours
        pick = np.random.RandomState(0).choice(caps, min(n, len(caps)), replace=False)
        keep |= np.isin(cap, pick) & (y == c)
    return keep


def within_purdue() -> dict:
    ctx = RunContext.open(RUN_P)
    store = FeatureStore(ctx)
    man = pd.read_parquet(RUN_P / 'manifest.parquet').set_index('capture_id')
    scen_of = man.path.map(lambda p: Path(p).parts[4] if len(Path(p).parts) > 5 else '')
    rows, reps = [], {}
    for k in range(3):
        tr = avail(load_pool(ctx, k, 'finetune', store), AV)
        te = avail(load_pool(ctx, k, 'test', store), AV)
        base = pd.DataFrame({'fold': k, 'flow_id': te['flow_id'], 'capture_id': te['capture_id'],
                             'group': te['capture_id'], 'y': te['label'],
                             'scenario': scen_of.loc[te['capture_id']].to_numpy()})
        for s in SEEDS:
            rows.append(base.assign(method='gbdt', seed=s, pred=hgb(s).fit(stats(tr), tr['label']).predict(stats(te))))
        lab = np.unique(tr['label'])
        p = lab[KNeighborsClassifier(5, metric='manhattan').fit(raw(tr), np.searchsorted(lab, tr['label'])).predict(raw(te))]
        rows += [base.assign(method='knn', seed=s, pred=p) for s in SEEDS]
        reps.setdefault('stats', []).append((base, stats(te), 'hgb'))
        reps.setdefault('raw', []).append((base, raw(te), 'manhattan'))
        for name, d in METHODS:
            for ro, sub in (('knn', 'knn'), ('ft', 'finetune')):
                for s in SEEDS:
                    f = RUN_P / 'stage4' / 'purdue' / d / f'f{k}_s{s}' / sub / 'test_predictions.npz'
                    if not f.exists():
                        continue
                    z, cl = npz(f)
                    nj = pd.DataFrame({'flow_id': z['flow_id'], 'pred': [cl[i] for i in z['pred']]})
                    rows.append(base.merge(nj, on='flow_id').assign(method=f'{name}_{ro}', seed=s))
                    if s == 0:
                        e = pd.DataFrame(z['emb']).assign(flow_id=z['flow_id']).set_index('flow_id').loc[base.flow_id]
                        reps.setdefault(f'{name}_{ro}', []).append((base, e.to_numpy(), 'cosine'))
    df = pd.concat(rows, ignore_index=True)
    classes = sorted(df.y.unique())
    methods = [m for m in ['gbdt', 'knn'] + [f'{n}_{r}' for n, _ in METHODS for r in ('knn', 'ft')] if m in set(df.method)]
    boot = bootstrap_groups({m: df[df.method == m] for m in methods}, classes)
    boot_gw = bootstrap_groups({m: df[df.method == m] for m in methods}, classes, weighted=True)
    gs = {m: group_scores(df[df.method == m]) for m in methods}
    summ = []
    for m in methods:
        d = df[df.method == m]
        pc = {c: np.mean([per_class_f1(ds.y, ds.pred, classes)[c] for _, ds in d.groupby('seed')]) for c in classes}
        fold_f1 = [np.mean([macro_f1(x.y, x.pred, classes) for _, x in dd.groupby('seed')]) for _, dd in d.groupby('fold')]
        summ.append(dict(method=m, runs=d.groupby(['fold', 'seed']).ngroups, macro_f1=boot[m][0],
                         ci95=f'[{boot[m][1]:.3f}, {boot[m][2]:.3f}]', macro_f1_gw=boot_gw[m][0],
                         fold_sd=float(np.std(fold_f1, ddof=1)) if len(fold_f1) > 1 else np.nan,
                         group_sd=float(gs[m].std(ddof=1)), n_groups=len(gs[m]), **{f'F1_{c}': v for c, v in pc.items()}))
    S = pd.DataFrame(summ).set_index('method')
    probes = {}
    for name, lst in reps.items():
        b = pd.concat([x for x, _, _ in lst], ignore_index=True)
        R = np.vstack([r for _, r, _ in lst])
        metric = lst[0][2]
        keep = sub_caps(b.capture_id.to_numpy(), b.y.to_numpy())
        cp = capture_probe(R[keep], b.y.to_numpy()[keep], b.capture_id.to_numpy()[keep], metric)
        probes[name] = dict(capture_probe=cp[0], capture_chance=cp[1],
                            scenario_probe=scenario_probe(R, b.y.to_numpy(), b.scenario.to_numpy(),
                                                          b.capture_id.to_numpy(), metric))
    rep_of = {'gbdt': 'stats', 'knn': 'raw'}
    for col in ('capture_probe', 'capture_chance', 'scenario_probe'):
        S[col] = [probes.get(rep_of.get(m, m), {}).get(col, np.nan) for m in S.index]
    n = len(gs['gbdt'])
    pair = {}
    for m in methods[1:]:
        dl = (gs[m] - gs['gbdt']).dropna()
        sd = float(dl.std(ddof=1))
        pair[m] = dict(mean=float(dl.mean()), sd=sd,
                       mde_05=float((norm.ppf(0.975) + norm.ppf(0.8)) * sd / np.sqrt(len(dl))),
                       mde_holm=float((norm.ppf(1 - 0.05 / 6) + norm.ppf(0.8)) * sd / np.sqrt(len(dl))))
    pd.set_option('display.width', 250)
    print(f'## 1. Within-Purdue 4-app ({RUN_P.name}), classes {classes}, test groups (captures) {n}\n')
    print(S.round(3).to_string())
    print('\n## Paired differences vs GBDT (macro-F1, group bootstrap) and per-group difference SD\n')
    for m in methods[1:]:
        key = f'gbdt - {m}' if f'gbdt - {m}' in boot else f'{m} - gbdt'
        v = boot[key]; sgn = -1 if key.startswith('gbdt') else 1
        lo, hi = sorted((sgn * v[1], sgn * v[2]))
        print(f'  {m:20s} - gbdt {sgn * v[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]   per-group diff mean {pair[m]["mean"]:+.3f}, '
              f'SD {pair[m]["sd"]:.3f}, MDE (80% power) a.05 {pair[m]["mde_05"]:.3f} / Holm-3 {pair[m]["mde_holm"]:.3f}')
    return {'summary': S.reset_index().to_dict('records'), 'pair_vs_gbdt': pair}


def cross_source() -> dict:
    """Teams across sources."""
    out = {}
    cp = RunContext.open(RUN_P); cv = RunContext.open(RUN_V)
    sp, sv = FeatureStore(cp), FeatureStore(cv)

    def all_app(ctx, store):
        t = pd.read_parquet(ctx.resolve('pools', '0', 'index.parquet'))
        t = t[t['pool'].str.split(',').map(lambda ps: bool({'finetune', 'val', 'test'} & set(ps))) & (t.label_group == 'app')]
        d = avail(store.load(t.flow_id), AV)
        d['label'] = t.set_index('flow_id').loc[d['flow_id']].label.to_numpy()
        return d

    P_all, V_all = all_app(cp, sp), all_app(cv, sv)
    target = {'vlc_to_purdue': ('video_conferencing', 'teams'), 'purdue_to_vlc': ('teams', 'video_conferencing')}
    rows = []
    for k in range(3):
        for direction, (ctx, store, B, Bteams_label) in {
                'vlc_to_purdue': (cv, sv, P_all, 'teams'), 'purdue_to_vlc': (cp, sp, V_all, 'video_conferencing')}.items():
            tr = avail(load_pool(ctx, k, 'finetune', store), AV)
            m = B['label'] == Bteams_label           # VLC Teams flows = VLC video_conferencing (Teams only)
            tgt = target[direction][0]
            g = hgb(0).fit(stats(tr), tr['label'])
            rows.append(dict(direction=direction, fold=k, method='gbdt', n=int(m.sum()),
                             recall=float((g.predict(stats({'S': B['S'][m], 'H': B['H'][m]})) == tgt).mean())))
            for meth, sub in (('netjepa_knn', ('jepa', 'knn')), ('netjepa_ft', ('jepa', 'finetune')),
                              ('netjepa_v1_noP', ('netjepa_v1_noP', None))):
                if direction == 'vlc_to_purdue':
                    base = RUN_V / 'stage4' / 'vlc_avail' / sub[0] / f'f{k}_s0'
                else:
                    base = RUN_P / 'stage4' / 'purdue' / sub[0] / f'f{k}_s0'
                f = base / 'cross' / sub[1] / 'predictions.npz' if sub[1] else base / 'cross_predictions.npz'
                if not f.exists():
                    continue
                z, cl = npz(f)
                sel = z['y_name'] == Bteams_label
                rows.append(dict(direction=direction, fold=k, method=meth, n=int(sel.sum()),
                                 recall=float((np.asarray(cl)[z['pred'][sel]] == tgt).mean())))
    R = pd.DataFrame(rows)
    print('\n## 2. Cross-source Teams: recall of the Teams class on the other source\'s Teams flows (seed 0)\n')
    if len(R):
        print(R.pivot_table(index=['direction', 'method'], columns='fold', values='recall').assign(
            mean=lambda x: x.mean(axis=1)).round(3).to_string())
    # source probe: VLC Teams vs Purdue Teams (60 random Purdue Teams captures of fold 0's test part, seed 0)
    vt = V_all['label'] == 'video_conferencing'
    te0 = load_pool(cp, 0, 'test', sp)
    pt_caps = np.unique(te0['capture_id'][te0['label'] == 'teams'])
    pick = np.random.RandomState(0).choice(pt_caps, min(60, len(pt_caps)), replace=False)
    pt = np.isin(P_all['capture_id'], pick) & (P_all['label'] == 'teams')
    sub = lambda d, m: {'S': d['S'][m], 'H': d['H'][m], 'X': d['X'][m]}
    grp = np.r_[V_all['capture_id'][vt], P_all['capture_id'][pt]]
    reps = {'stats': (np.vstack([stats(sub(V_all, vt)), stats(sub(P_all, pt))]), 'hgb'),
            'raw': (np.vstack([raw(sub(V_all, vt)), raw(sub(P_all, pt))]), 'manhattan')}
    # one model: the Purdue-trained Net-JEPA / v1 of fold 0 (z of VLC flows from its cross file,
    # z of Purdue flows from its own fold-0 test predictions)
    for name, base, vfile, pfile in (
            ('netjepa_z', RUN_P / 'stage4' / 'purdue' / 'jepa' / 'f0_s0', 'cross/knn/predictions.npz', 'knn/test_predictions.npz'),
            ('netjepa_v1_noP_z', RUN_P / 'stage4' / 'purdue' / 'netjepa_v1_noP' / 'f0_s0', 'cross_predictions.npz', 'test_predictions.npz')):
        if not (base / vfile).exists():
            continue
        zv, _ = npz(base / vfile); zp, _ = npz(base / pfile)
        ev = pd.DataFrame(zv['emb'], index=zv['flow_id']).loc[V_all['flow_id'][vt]].to_numpy()
        ep = pd.DataFrame(zp['emb'], index=zp['flow_id']).loc[P_all['flow_id'][pt]].to_numpy()
        reps[name] = (np.vstack([ev, ep]), 'cosine')
    probes = {}
    for name, (Rm, metric) in reps.items():
        y = np.r_[np.zeros(int(vt.sum())), np.ones(int(pt.sum()))]
        accs = []
        for s_ in SEEDS:
            pred = np.zeros(len(y))
            for tr, te in StratifiedGroupKFold(3, shuffle=True, random_state=s_).split(Rm, y, grp):
                clf = HGB(max_iter=200, random_state=0) if metric == 'hgb' else KNeighborsClassifier(5, metric=metric)
                pred[te] = clf.fit(Rm[tr], y[tr]).predict(Rm[te])
            accs.append(balanced_accuracy_score(y, pred))
        probes[name] = (float(np.mean(accs)), float(np.std(accs)))
    print('\n## Source probe VLC Teams vs Purdue Teams (balanced accuracy, SGKF(3) by capture, seeds 0-2; chance 0.5)\n')
    for k_, v in probes.items():
        print(f'  {k_:28s} {v[0]:.3f} +- {v[1]:.3f}')
    out['recall'] = R.to_dict('records'); out['source_probe'] = probes
    return out


def context_check() -> dict:
    """TCPBackground / UDPBackground test captures: no context vs stacked GBDT vs oracle."""
    ctx = RunContext.open(RUN_P)
    store = FeatureStore(ctx)
    man = pd.read_parquet(RUN_P / 'manifest.parquet').set_index('capture_id')
    scen_of = man.path.map(lambda p: Path(p).parts[4] if len(Path(p).parts) > 5 else '')
    flows = pd.read_parquet(ctx.resolve('flows.parquet'), columns=['flow_id', 'capture_id', 'client_ip', 'start_ts',
                                                                   'server_port'])
    lab = pd.read_parquet(RUN_P / 'flow_labels.parquet', columns=['flow_id', 'label_group'])
    flows = flows.merge(lab, on='flow_id')
    flows = flows[(flows.label_group.isin(['app', 'uncertain'])) & (flows.server_port != 53)]
    rows = []
    for k in range(3):
        ft = avail(load_pool(ctx, k, 'finetune', store), AV)
        te = avail(load_pool(ctx, k, 'test', store), AV)
        classes = sorted(np.unique(ft['label']))
        l1 = hgb(0).fit(stats(ft), ft['label'])
        # out-of-fold level-1 on train captures, for the stacked model's training features
        oof = np.zeros((len(ft['label']), len(classes)))
        for itr, ite in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(ft['S'], ft['label'], ft['capture_id']):
            c = hgb(0).fit(stats({'S': ft['S'][itr], 'H': ft['H'][itr]}), ft['label'][itr])
            oof[ite] = c.predict_proba(stats({'S': ft['S'][ite], 'H': ft['H'][ite]}))
        part_caps = {'train': np.unique(ft['capture_id']), 'test': np.unique(te['capture_id'])}

        def ctx_feats(caps, own_ids, own_probs):
            """Mean level-1 probabilities of the host's past-60-s context flows (app + uncertain, no DNS)."""
            f = flows[flows.capture_id.isin(caps)]
            # context flows need features: probabilities from the full level-1 model for flows without own OOF probs
            cd = store.load(f.flow_id)
            cd = avail(cd, AV)
            pr = pd.DataFrame(l1.predict_proba(stats(cd)), index=cd['flow_id'])
            if own_probs is not None:
                pr.loc[own_ids] = own_probs
            f = f[f.flow_id.isin(pr.index)].sort_values(['capture_id', 'client_ip', 'start_ts'])
            out = {}
            for _, g in f.groupby(['capture_id', 'client_ip'], sort=False):
                st = g.start_ts.to_numpy()
                p = pr.loc[g.flow_id].to_numpy()
                cp = np.vstack([np.zeros((1, p.shape[1])), np.cumsum(p, axis=0)])
                lo = np.searchsorted(st, st - WINDOW, side='left'); hi = np.searchsorted(st, st, side='left')
                n = hi - lo
                mean = (cp[hi] - cp[lo]) / np.maximum(n, 1)[:, None]
                for fid, mrow, nn in zip(g.flow_id, mean, n):
                    out[fid] = np.r_[mrow, np.log1p(nn)]
            return out

        tr_ctx = ctx_feats(part_caps['train'], ft['flow_id'], oof)
        te_ctx = ctx_feats(part_caps['test'], None, None)
        z = np.zeros(len(classes) + 1)
        Ctr = np.vstack([tr_ctx.get(i, z) for i in ft['flow_id']])
        Cte = np.vstack([te_ctx.get(i, z) for i in te['flow_id']])
        st = hgb(0).fit(np.hstack([stats(ft), Ctr]), ft['label'])
        bg = np.isin(scen_of.loc[te['capture_id']].to_numpy(), ['TCPBackground', 'UDPBackground'])
        p0 = l1.predict(stats(te))
        p1 = st.predict(np.hstack([stats(te), Cte]))
        # label-set oracle: argmax of level-1 probabilities restricted to the capture's app set
        # (single-VCA captures: the set is that VCA, so the oracle is trivially exact)
        p2 = te['label'].copy()
        for name, p in (('no_context', p0), ('stacked_gbdt', p1), ('oracle', p2)):
            rows.append(pd.DataFrame({'fold': k, 'method': name, 'seed': 0, 'group': te['capture_id'], 'y': te['label'],
                                      'pred': p, 'bg': bg}))
    df = pd.concat(rows, ignore_index=True)
    out = {}
    print('\n## 3. Context check, Purdue background scenarios (real concurrent traffic), macro-F1 [95% CI]\n')
    for subset, d in (('TCPBackground + UDPBackground test captures', df[df.bg]), ('all test captures', df)):
        classes = sorted(d.y.unique())
        b = bootstrap_groups({m: d[d.method == m] for m in ('no_context', 'stacked_gbdt', 'oracle')}, classes)
        print(f'  {subset}: ' + ', '.join(f'{m} {b[m][0]:.3f} [{b[m][1]:.3f}, {b[m][2]:.3f}]'
                                         for m in ('no_context', 'stacked_gbdt', 'oracle')))
        v = b['no_context - stacked_gbdt']
        print(f'    stacked - no context {-v[0]:+.3f} [{-v[2]:+.3f}, {-v[1]:+.3f}]')
        out[subset] = {m: b[m] for m in ('no_context', 'stacked_gbdt', 'oracle')}
    return out


if __name__ == '__main__':
    res = {'within': within_purdue(), 'cross': cross_source(), 'context': context_check()}
    (RUN_P / 'stage4').mkdir(exist_ok=True)
    (RUN_P / 'stage4' / 'purdue_tables.json').write_text(json.dumps(res, default=str, indent=1))
