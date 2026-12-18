"""Stage 2 item 4: the C1 gate on same-source VLC mixtures, frozen v2 folds.

Mixtures (fixed before any result):
  * For every capture of a split part (train or test of fold k; VLC only), one mixture per
    repetition: the capture is the ANCHOR; 1-3 PARTNERS are drawn from captures of the same source,
    the same OS (a host has one OS) and the same split part, each from a different capture class
    than the anchor and than each other. Mixture size n = 2-4, uniform over the sizes the OS allows.
  * Client address rewrite: every client address of every component becomes one host.
  * Time: the anchor keeps its clock; each partner is shifted so it starts at a uniform random
    point of the anchor's span (if it is longer than the anchor it starts with it).
  * Flows: the union of the component flows. Steps 3-4 work per (address, port) endpoint, so the
    rewrite does not change them; 5-tuple collisions after the rewrite are counted and reported.
  * Context flows: label_group app or uncertain, server port != 53 (no DNS, no Background).
  * P is recomputed on the mixture with the shared function netjepa_prep.v2.step6_features.
    host_context (window = step6.context_window_s = 60 s, strictly earlier flows of the host).
  * Only the anchor's labelled flows are scored (test pool of fold k, conf >= medium), so every
    test flow is scored once per repetition. Test repetitions: 5; train repetitions: 3.

Models (HistGradientBoosting, max_iter 300, lr 0.1, class_weight balanced, random_state 0):
  no_context  GBDT on S + H, trained on the fold's finetune pool (the Stage 1 row).
  gbdt_p      GBDT on S + H + P(mixture), trained on the anchors' finetune flows of train mixtures.
  stacked     level 1 = no_context GBDT class probabilities for every context flow (out-of-fold on
              the train captures: StratifiedGroupKFold(3) by capture group); level 2 = GBDT on
              S + H + mean level-1 probabilities of the target's past-window context flows +
              log1p(number of those flows), trained on train mixtures.
  oracle      label-set oracle ceiling: no_context probabilities restricted to the capture classes
              present in the mixture (argmax over that set). Not a method; the C1 gate.

Context purity of a target flow = share of its past-window context flows from its own capture.
Bins: no context | < 0.5 | 0.5-0.75 | 0.75-1 | 1 (pure).

Pre-registered gate (docs/preregistration.md P1): if oracle - no_context < 3 macro-F1 points,
C1 is dropped as a method claim.

Usage: PYTHONPATH=src:scripts/stage1 .venv/bin/python scripts/stage2/c1_mixtures.py RUN_DIR
           [--partners other|any] [--n-partners 1-3|1]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import StratifiedGroupKFold

from evalkit import bootstrap_groups, macro_f1, per_class_f1
from netjepa_prep.v2.config import RunContext
from netjepa_prep.v2.folds import load_folds
from netjepa_prep.v2.step6_features import host_context
from netjepa_prep.v2.step7_assemble import capture_key
from netjepa_prep.v2.store import FeatureStore, pool_table

FLOOR = 30
R_TEST, R_TRAIN = 5, 3
# Exploratory variants (Stage 3 round, B): --partners any (partners of any capture class, the
# anchor's own class allowed; partner captures are still other captures) and --n-partners 1.
# The pre-registered gate is the default (other classes, 1-3 partners).
VARIANT = {'partners': 'other', 'n_partners': '1-3'}
BINS = ['no context', '<0.5', '0.5-0.75', '0.75-1', '1 (pure)']


def hgb():
    return HGB(max_iter=300, learning_rate=0.1, class_weight='balanced', random_state=0)


def proba(clf, X, classes):
    """predict_proba aligned to the global class list (classes absent from training get 0)."""
    p = np.zeros((len(X), len(classes)))
    if len(X):
        cols = [classes.index(c) for c in clf.classes_]
        p[:, cols] = clf.predict_proba(X)
    return p


def purity_bin(n_ctx, pur):
    return np.select([n_ctx == 0, pur < 0.5, pur < 0.75, pur < 1.0], BINS[:4], BINS[4])


class Data:
    def __init__(self, run: Path):
        self.ctx = RunContext.open(run)
        self.window = float(self.ctx.cfg['step6']['context_window_s'])
        F = load_folds()
        self.F = F
        man = pd.read_parquet(run / 'manifest.parquet')
        man['key'] = capture_key(man)
        man = man[man.source == 'vlc'].copy()
        man['os'] = man.key.str.split('_').str[1]
        man['group'] = man.key.map(F['groups'])
        man['unit'] = man.key.map(lambda k: f"{F['meta'][k]['source']}|{F['meta'][k]['app']}" if k in F['meta'] else None)
        self.man = man.set_index('capture_id')
        fl = pd.read_parquet(run / 'flows.parquet')
        lab = pd.read_parquet(run / 'flow_labels.parquet')[['flow_id', 'label_group']]
        fl = fl[fl.capture_id.isin(self.man.index)].merge(lab, on='flow_id')
        fl = fl[fl.label_group.isin(['app', 'uncertain']) & (fl.server_port != 53)]
        st = FeatureStore(self.ctx)
        d = st.load(fl.flow_id)
        self.SH = pd.DataFrame(np.hstack([d['S'], d['H']]), index=d['flow_id'])
        self.flows = fl[['flow_id', 'capture_id', 'client_ip', 'server_ip', 'server_port', 'client_port',
                         'proto', 'start_ts']].reset_index(drop=True)
        self.flows['has_feat'] = self.flows.flow_id.isin(self.SH.index)
        self.cap_span = self.flows.groupby('capture_id').start_ts.agg(['min', 'max'])

    def pools(self, k):
        t = pool_table(self.ctx, k)
        t = t[t.capture_id.isin(self.man.index)]
        ft = t[t['pool'].str.split(',').map(lambda ps: 'finetune' in ps)]
        te = t[t['pool'].str.split(',').map(lambda ps: 'test' in ps)]
        part = t.groupby('capture_id').split.first()
        return ft, te, part


def make_mixtures(D: Data, caps: list, rng) -> list[dict]:
    """One mixture per anchor capture: {'anchor', 'members': [(cid, offset)], 'classes'}."""
    out = []
    m = D.man.loc[caps]
    for a in caps:
        os_, cls = m.at[a, 'os'], m.at[a, 'capture_class']
        if VARIANT['partners'] == 'any':
            pool = m[(m.os == os_) & (m.index != a)]
        else:
            pool = m[(m.os == os_) & (m.capture_class != cls)]
        other = sorted(pool.capture_class.unique())
        if not other:
            continue
        hi = 1 if VARIANT['n_partners'] == '1' else 3
        a0, a1 = D.cap_span.loc[a]
        members = [(a, 0.0)]
        if VARIANT['partners'] == 'any':
            n_part = rng.randint(1, min(hi, len(pool)) + 1)
            draws = list(rng.choice(sorted(pool.index), n_part, replace=False))
            pick = [m.at[p, 'capture_class'] for p in draws]
        else:                       # pre-registered: same random-draw order as the gate run
            n_part = rng.randint(1, min(hi, len(other)) + 1)
            pick = list(rng.choice(other, n_part, replace=False))
            draws = pick
        for c in draws:
            p = c if VARIANT['partners'] == 'any' else rng.choice(sorted(pool.index[pool.capture_class == c]))
            p0, p1 = D.cap_span.loc[p]
            room = max(0.0, (a1 - a0) - (p1 - p0))
            members.append((p, a0 + rng.uniform(0, room) - p0))
        out.append({'anchor': a, 'members': members, 'classes': [cls] + list(pick)})
    return out


def mixture_frame(D: Data, mix: dict) -> pd.DataFrame:
    parts = []
    for cid, off in mix['members']:
        f = D.flows[D.flows.capture_id == cid].copy()
        f['start_ts'] = f.start_ts + off
        parts.append(f)
    f = pd.concat(parts, ignore_index=True)
    f['client_ip'] = 'mixhost'                                   # the address rewrite
    return f.sort_values('start_ts', kind='stable').reset_index(drop=True)


def collisions(f: pd.DataFrame) -> int:
    """5-tuples shared by flows of different components that overlap in time."""
    k = f.groupby(['server_ip', 'server_port', 'client_port', 'proto']).capture_id.nunique()
    return int((k > 1).sum())


def context_features(f: pd.DataFrame, probs: pd.DataFrame, window: float, anchor: str):
    """Per flow of f: P (shared host_context), mean level-1 probs of past-window context flows,
    their count, and purity (share from the anchor capture)."""
    P = host_context(f, window)
    st = f.start_ts.to_numpy()
    lo = np.searchsorted(st, st - window, side='left')
    hi = np.searchsorted(st, st, side='left')
    n_ctx = hi - lo
    own = (f.capture_id.to_numpy() == anchor).astype(float)
    cown = np.concatenate([[0], np.cumsum(own)])
    pur = np.where(n_ctx > 0, (cown[hi] - cown[lo]) / np.maximum(n_ctx, 1), np.nan)
    pr = probs.reindex(f.flow_id).to_numpy()
    has = ~np.isnan(pr[:, 0])
    pr = np.nan_to_num(pr)
    cp = np.vstack([np.zeros((1, pr.shape[1])), np.cumsum(pr, axis=0)])
    ch = np.concatenate([[0], np.cumsum(has)])
    nh = ch[hi] - ch[lo]
    mean_p = (cp[hi] - cp[lo]) / np.maximum(nh, 1)[:, None]
    return P, mean_p, n_ctx, pur


def run_fold(D: Data, k: int, classes: list, log) -> pd.DataFrame:
    ft, te, part = D.pools(k)
    train_caps = sorted(part.index[part == 'train'])
    test_caps = sorted(part.index[part == 'test'])
    y_ft = ft.set_index('flow_id').label
    # level 1, full train: no_context model
    l1 = hgb().fit(D.SH.loc[ft.flow_id].to_numpy(), ft.label.to_numpy())
    test_ctx = D.flows[D.flows.capture_id.isin(test_caps) & D.flows.has_feat].flow_id
    probs_test = pd.DataFrame(proba(l1, D.SH.loc[test_ctx].to_numpy(), classes), index=test_ctx)
    # level 1 out-of-fold on the train captures
    ftg = ft.capture_id.map(D.man.group).to_numpy()
    tr_ctx = D.flows[D.flows.capture_id.isin(train_caps) & D.flows.has_feat]
    probs_train = pd.DataFrame(0.0, index=tr_ctx.flow_id, columns=range(len(classes)))
    cap_group = tr_ctx.capture_id.map(D.man.group).to_numpy()
    for itr, ite in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(ft, ft.label, ftg):
        held = set(ftg[ite])
        clf = hgb().fit(D.SH.loc[ft.flow_id.iloc[itr]].to_numpy(), ft.label.iloc[itr].to_numpy())
        sel = np.isin(cap_group, list(held))
        probs_train.loc[tr_ctx.flow_id[sel].to_numpy()] = proba(clf, D.SH.loc[tr_ctx.flow_id[sel]].to_numpy(), classes)
    # groups never held out (no finetune flows) get the full-train level-1 model
    rest = ~np.isin(cap_group, list(set(ftg)))
    if rest.any():
        probs_train.loc[tr_ctx.flow_id[rest].to_numpy()] = proba(l1, D.SH.loc[tr_ctx.flow_id[rest]].to_numpy(), classes)

    def build(caps, labelled, probs, reps, seed0, with_pure=False):
        rows = []
        lab = labelled.set_index('flow_id')
        for r in range(reps):
            rng = np.random.RandomState(seed0 + r)
            mixes = make_mixtures(D, caps, rng)
            if with_pure and r == 0:
                mixes += [{'anchor': a, 'members': [(a, 0.0)], 'classes': [D.man.at[a, 'capture_class']],
                           'pure': True} for a in caps]
            for mx in mixes:
                f = mixture_frame(D, mx)
                P, mp, n_ctx, pur = context_features(f, probs, D.window, mx['anchor'])
                t = f.flow_id.isin(lab.index).to_numpy() & (f.capture_id == mx['anchor']).to_numpy()
                if not t.any():
                    continue
                fid = f.flow_id[t].to_numpy()
                rows.append(pd.DataFrame({
                    'rep': -1 if mx.get('pure') else r, 'anchor': mx['anchor'], 'n_mix': len(mx['members']),
                    'mix_classes': ','.join(sorted(mx['classes'])), 'collisions': collisions(f),
                    'flow_id': fid, 'y': lab.loc[fid, 'label'].to_numpy(),
                    'n_ctx': n_ctx[t], 'purity': pur[t]})
                    .join(pd.DataFrame(P[t], columns=[f'P{i}' for i in range(P.shape[1])]))
                    .join(pd.DataFrame(mp[t], columns=[f'C{i}' for i in range(mp.shape[1])])))
        return pd.concat(rows, ignore_index=True)

    trm = build(train_caps, ft, probs_train, R_TRAIN, 1000 * k + 500)
    tem = build(test_caps, te, probs_test, R_TEST, 1000 * k, with_pure=True)
    pc = [f'P{i}' for i in range(5)]
    cc = [f'C{i}' for i in range(len(classes))]

    def X(m, extra):
        return np.hstack([D.SH.loc[m.flow_id].to_numpy()] + [m[c].to_numpy() for c in extra]) if extra else \
            D.SH.loc[m.flow_id].to_numpy()

    gp = hgb().fit(X(trm, [pc]), trm.y.to_numpy())
    trm['logn'] = np.log1p(trm.n_ctx); tem['logn'] = np.log1p(tem.n_ctx)
    sk = hgb().fit(X(trm, [cc + ['logn']]), trm.y.to_numpy())
    p_nc = proba(l1, D.SH.loc[tem.flow_id].to_numpy(), classes)
    ci = {c: i for i, c in enumerate(classes)}
    mask = np.zeros_like(p_nc, bool)
    for j, mc in enumerate(tem.mix_classes):
        mask[j, [ci[c] for c in mc.split(',') if c in ci]] = True
    out = tem[['rep', 'anchor', 'n_mix', 'mix_classes', 'collisions', 'flow_id', 'y', 'n_ctx', 'purity']].copy()
    out['fold'] = k
    preds = {'no_context': np.asarray(classes)[p_nc.argmax(1)],
             'gbdt_p': gp.predict(X(tem, [pc])),
             'stacked': sk.predict(X(tem, [cc + ['logn']])),
             'oracle': np.asarray(classes)[np.where(mask, p_nc, -1).argmax(1)]}
    res = pd.concat([out.assign(method=m, pred=p) for m, p in preds.items()], ignore_index=True)
    log(f'fold {k}: train mixtures {trm.anchor.nunique()} anchors x {R_TRAIN} reps ({len(trm)} target rows), '
        f'test {tem[tem.rep >= 0].anchor.nunique()} anchors x {R_TEST} reps ({(tem.rep >= 0).sum()} rows); '
        f'max 5-tuple collisions in a mixture {int(max(trm.collisions.max(), tem.collisions.max()))}')
    return res


def main(run: Path) -> None:
    D = Data(run)
    classes = sorted(json.loads((run / 'labels.json').read_text())['classes'])
    classes = [c for c in classes if c != 'Background']
    log = print
    res = pd.concat([run_fold(D, k, classes, log) for k in range(3)], ignore_index=True)
    res['group'] = res.anchor.map(D.man.group)
    res['unit'] = res.anchor.map(D.man.unit)
    # floor (same rule as Stage 1, from the label counts of the frozen folds)
    tc = {}
    for k in range(3):
        ft, _, _ = D.pools(k)
        tc[k] = ft.capture_id.map(D.man.unit).value_counts()
    tc = pd.DataFrame(tc).fillna(0)
    excluded = sorted(tc.index[tc.min(axis=1) < FLOOR])
    prim = res[~res.unit.isin(excluded)]
    pcls = sorted(prim.y.unique())
    mix = prim[prim.rep >= 0].rename(columns={'rep': 'seed'})
    pure = prim[prim.rep < 0].assign(seed=0)
    methods = ['no_context', 'gbdt_p', 'stacked', 'oracle']
    pd.set_option('display.width', 250)
    print(f'\nexcluded by the floor: {excluded}; primary classes {pcls}')
    print(f'mixture sizes (test anchors x reps): {mix[mix.method == "no_context"].groupby("n_mix").anchor.size().to_dict()} target rows')

    def table(d, name):
        boot = bootstrap_groups({m: d[d.method == m] for m in methods}, pcls)
        rows = []
        for m in methods:
            dm = d[d.method == m]
            rep_f1 = [macro_f1(x.y, x.pred, pcls) for _, x in dm.groupby('seed')]
            pc = {c: np.mean([per_class_f1(x.y, x.pred, pcls)[c] for _, x in dm.groupby('seed')]) for c in pcls}
            rows.append(dict(method=m, macro_f1=round(boot[m][0], 3), ci95=f'[{boot[m][1]:.3f}, {boot[m][2]:.3f}]',
                             rep_sd=round(float(np.std(rep_f1, ddof=1)), 3) if len(rep_f1) > 1 else 0.0,
                             **{c: round(v, 3) for c, v in pc.items()}))
        print(f'\n## {name}\n'); print(pd.DataFrame(rows).set_index('method').to_string())
        for kk, v in boot.items():
            if ' - ' in kk:
                print(f'  {kk:24s} {v[0]:+.3f}  95% CI [{v[1]:+.3f}, {v[2]:+.3f}]')
        return boot

    bm = table(mix, 'Same-source VLC mixtures (test anchors, 5 reps), primary set')
    table(pure, 'Pure captures (no mixture, P recomputed without DNS / Background), primary set')

    mix = mix.assign(bin=purity_bin(mix.n_ctx.to_numpy(), mix.purity.to_numpy()))
    print('\n## By context purity (mixtures; macro-F1 over the primary classes present in the bin)\n')
    rows = []
    for b in BINS:
        d = mix[mix.bin == b]
        if not len(d):
            continue
        r = {'bin': b, 'rows': int(len(d[d.method == 'no_context'])),
             'n_classes': d.y.nunique(), 'test_groups': d.group.nunique()}
        present = sorted(d.y.unique())
        for m in methods:
            dm = d[d.method == m]
            r[m] = round(np.mean([macro_f1(x.y, x.pred, present) for _, x in dm.groupby('seed')]), 3)
        rows.append(r)
    print(pd.DataFrame(rows).set_index('bin').to_string())

    gain = bm['oracle'][0] - bm['no_context'][0]
    print(f'\n## C1 gate (pre-registered): oracle - no_context = {gain * 100:+.1f} points '
          f'(95% CI [{-bm["no_context - oracle"][2] * 100:+.1f}, {-bm["no_context - oracle"][1] * 100:+.1f}]); '
          f'threshold 3 points -> {"C1 KEPT as a method claim" if gain >= 0.03 else "C1 DROPPED as a method claim (P1 exploratory)"}')
    out = run / 'stage2'
    out.mkdir(exist_ok=True)
    tag = '' if VARIANT == {'partners': 'other', 'n_partners': '1-3'} else \
        f"_{VARIANT['partners']}_{VARIANT['n_partners']}"
    res.to_parquet(out / f'c1_predictions{tag}.parquet', index=False)
    print(json.dumps({'oracle_gain': gain, 'excluded': excluded, 'classes': pcls}))


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--partners' in a:
        VARIANT['partners'] = a[a.index('--partners') + 1]
    if '--n-partners' in a:
        VARIANT['n_partners'] = a[a.index('--n-partners') + 1]
    print(f'variant: {VARIANT}')
    main(Path(a[0]))
