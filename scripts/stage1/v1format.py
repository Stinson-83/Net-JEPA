"""Stage 1, extra tables in v1 format (first-N packet sequences): the CG table and the 5G table.

CG and 5G exist here only as v1 per-flow rows (data/raw/v1_traffic_csvs); no pcaps. So these
tables use a representation every source can produce: the first 64 packets of a flow (all packets,
pure ACKs included) as IP-length sizes, directions and gaps.
  - CG / 5G sizes: v1 minus link-layer bytes, super-segments re-segmented (scripts/stage0/v1_seq.py).
  - VLC: rebuilt from the v2 Step 4 packets of the same labelled flows as the network-level table.
  - The first 3 gaps of every flow are set to 0 (rule 1: no handshake timing; approximate, the same
    for every source).

Tables:
  cg   VLC + CG (Xbox Cloud) on the frozen folds. NOT primary: cloud gaming comes only from CG,
       so a source fingerprint is enough to score it. CG flows carry the capture label (v1 has no
       per-flow labels).
  5g   5G units in the frozen split, capture labels, exploratory (rule 5).
Methods: gbdt (validation flow_stats minus protocol / RTT / handshake-flag counts; HGB as in
baselines.py) and knn (L1, k 5, first 32 packets: size / 1500, direction, log1p(ms) / 10).
Probes: capture probe (within class); source probe VLC vs 5G on the shared classes (metaverse,
video conferencing, video on demand) with the same representation (StratifiedGroupKFold(3) by
capture, seeds 0-2, balanced accuracy).

Usage: PYTHONPATH=src:scripts/stage0:scripts/stage1:docs/h2_validation/scripts \
       .venv/bin/python scripts/stage1/v1format.py RUN_DIR
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

import v1_seq
from baselines import capture_probe
from evalkit import bootstrap_groups, group_scores, macro_f1, per_class_f1
from feats import flow_stats
from netjepa_prep.v2.folds import load_folds
from netjepa_prep.v2.step7_assemble import capture_key
from netjepa_prep.v2.store import load_pool
from netjepa_prep.v2.config import RunContext

N, N_RAW, K, FLOOR, SEEDS = 64, 32, 5, 30, (0, 1, 2)
DROP = ['protocol_id', 'rtt', 'rtt_valid', 'syn_count', 'fin_count', 'rst_count']
SHARED = ['metaverse', 'video_conferencing', 'video_on_demand']


def no_handshake_gaps(df):
    df = df.copy()
    df['iats'] = [[0.0] * min(3, len(t)) + list(t[3:]) for t in df.iats]
    return df


def vlc_sequences(run: Path, flow_ids: set) -> pd.DataFrame:
    fl = pd.read_parquet(run / 'flows.parquet', columns=['flow_id', 'capture_id', 'flow_idx'])
    fl = fl[fl.flow_id.isin(flow_ids)]
    rows = []
    for cid, g in fl.groupby('capture_id'):
        want = set(g.flow_idx)
        pk = pd.read_parquet(run / 'packets_flow' / f'{cid}.parquet', columns=['flow_idx', 'pos_in_flow', 'ts', 'ip_len', 'dir'])
        pk = pk[pk.flow_idx.isin(want)].sort_values(['flow_idx', 'pos_in_flow'])
        fid = dict(zip(g.flow_idx, g.flow_id))
        for fi, f in pk.groupby('flow_idx'):
            f = f.head(N)
            t = f.ts.to_numpy()
            rows.append(dict(flow_id=fid[fi], packet_sizes=f.ip_len.tolist(),
                             iats=np.diff(t, prepend=t[0]).tolist(), directions=f.dir.tolist()))
    df = pd.DataFrame(rows)
    for c in DROP:
        df[c] = 0.0
    return df


def v1_rows(sources) -> pd.DataFrame:
    df = v1_seq.load()
    df = df[df.source.isin(sources)].reset_index(drop=True)
    df = v1_seq.apply_resegment(df)
    df['packet_sizes'] = [[x - v1_seq.L2[s] for x in p] for p, s in zip(df.packet_sizes, df.source)]
    for c in ('packet_sizes', 'iats', 'directions'):
        df[c] = df[c].map(lambda v: list(v)[:N])
    stem = df.source_file.map(lambda s: re.sub(r'\.csv$', '', s.rsplit('/', 1)[-1]))
    df['key'] = df.source.str.lower().map({'cg': 'cg', '5g': '5g'}) + ':' + stem
    df['flow_id'] = df['key'] + '#' + df.groupby('key').cumcount().astype(str)
    df['y'] = df.traffic_type
    return df


def encode_raw(df) -> np.ndarray:
    out = np.zeros((len(df), N_RAW, 3), np.float32)
    for i, (s, t, d) in enumerate(zip(df.packet_sizes, df.iats, df.directions)):
        n = min(N_RAW, len(s))
        out[i, :n, 0] = np.asarray(s[:n], float) / 1500.0
        out[i, :n, 1] = d[:n]
        out[i, :n, 2] = np.log1p(np.asarray(t[:n], float) * 1000.0) / 10.0
    return out.reshape(len(df), -1)


def encode_stats(df) -> np.ndarray:
    return flow_stats(df).drop(columns=DROP).to_numpy(np.float64)


def evaluate(name: str, data: pd.DataFrame, F: dict, out: Path) -> dict:
    """data: flow_id, key, y, + sequences. Frozen folds by capture key."""
    unit_of = {k: f"{m['source']}|{m['app']}" for k, m in F['meta'].items()}
    data = data[data.key.isin(F['captures'])].reset_index(drop=True)
    data['unit'] = data.key.map(unit_of)
    data['group'] = data.key.map(F['groups'])
    Xs, Xr = encode_stats(data), encode_raw(data)
    rows, tc, cps = [], {}, {'stats': [], 'raw': []}
    for k, fo in enumerate(F['folds']):
        tr, te = data.key.isin(fo['train']).to_numpy(), data.key.isin(fo['test']).to_numpy()
        tc[k] = data[tr].unit.value_counts().to_dict()
        base = data.loc[te, ['flow_id', 'key', 'group', 'unit', 'y']].assign(fold=k)
        lab = np.unique(data.y[tr])
        ytr = np.searchsorted(lab, data.y[tr])
        for s in SEEDS:
            p = HGB(max_iter=300, learning_rate=0.1, class_weight='balanced', random_state=s).fit(Xs[tr], ytr).predict(Xs[te])
            rows.append(base.assign(method='gbdt', seed=s, pred=lab[p]))
        p = KNeighborsClassifier(K, metric='manhattan').fit(Xr[tr], ytr).predict(Xr[te])
        for s in SEEDS:
            rows.append(base.assign(method='knn', seed=s, pred=lab[p]))
        cps['stats'].append(capture_probe(Xs[te], data.y[te].to_numpy(), data.key[te].to_numpy(), 'hgb'))
        cps['raw'].append(capture_probe(Xr[te], data.y[te].to_numpy(), data.key[te].to_numpy(), 'manhattan'))
    df = pd.concat(rows, ignore_index=True)
    units = sorted(data.unit.unique())
    tcd = pd.DataFrame(tc).reindex(units).fillna(0).astype(int)
    excluded = sorted(tcd.index[tcd.min(axis=1) < FLOOR])
    prim = df[~df.unit.isin(excluded)]
    classes = sorted(prim.y.unique())
    boot = bootstrap_groups({m: prim[prim.method == m] for m in ('gbdt', 'knn')}, classes)
    print(f'\n# Table {name}: {data.key.nunique()} captures, {len(data)} flows\n')
    print(f'training flows per unit and fold:\n{tcd.to_string()}\nexcluded by the floor: {excluded}; classes {classes}')
    summ, perclass = [], {}
    for m in ('gbdt', 'knn'):
        d = prim[prim.method == m]
        fold_f1 = [np.mean([macro_f1(x.y, x.pred, classes) for _, x in dd.groupby('seed')]) for _, dd in d.groupby('fold')]
        gs = group_scores(d)
        rep = 'stats' if m == 'gbdt' else 'raw'
        pt, lo, hi = boot[m]
        summ.append(dict(method=m, macro_f1=round(pt, 3), ci95=f'[{lo:.3f}, {hi:.3f}]',
                         **{f'fold{i}': round(v, 3) for i, v in enumerate(fold_f1)},
                         fold_sd=round(float(np.std(fold_f1, ddof=1)), 3), group_sd=round(float(gs.std(ddof=1)), 3),
                         n_groups=len(gs),
                         capture_probe=round(np.nanmean([c[0] for c in cps[rep]]), 3),
                         capture_chance=round(np.nanmean([c[1] for c in cps[rep]]), 3)))
        perclass[m] = {c: np.mean([per_class_f1(x.y, x.pred, classes)[c] for _, x in d.groupby('seed')]) for c in classes}
    S = pd.DataFrame(summ).set_index('method')
    print(S.to_string()); print('\nper-class F1:'); print(pd.DataFrame(perclass).T.round(3).to_string())
    v = boot['gbdt - knn']
    print(f'gbdt - knn {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]')
    df.to_parquet(out / f'v1format_{name}_predictions.parquet', index=False)
    return dict(summary=S.reset_index().to_dict('records'), excluded=excluded, classes=classes)


def source_probe(vlc: pd.DataFrame, g5: pd.DataFrame) -> dict:
    a = vlc[vlc.y.isin(SHARED)].assign(src='VLC')
    b = g5[g5.y.isin(SHARED)].assign(src='5G')
    d = pd.concat([a, b], ignore_index=True)
    res = {}
    for rep, X, clf in (('stats', encode_stats(d), lambda: HGB(max_iter=300, random_state=0)),
                        ('raw', encode_raw(d), lambda: KNeighborsClassifier(K, metric='manhattan'))):
        y = (d.src == '5G').to_numpy().astype(int)
        strat = d.src + '|' + d.y
        accs = []
        for s in SEEDS:
            pred = np.zeros(len(d), int)
            for tr, te in StratifiedGroupKFold(3, shuffle=True, random_state=s).split(X, strat, d.key):
                pred[te] = clf().fit(X[tr], y[tr]).predict(X[te])
            accs.append(balanced_accuracy_score(y, pred))
        res[rep] = (round(float(np.mean(accs)), 3), round(float(np.std(accs)), 3))
    print(f'\nsource probe VLC vs 5G, shared classes {SHARED}, {a.key.nunique()} VLC + {b.key.nunique()} 5G captures: {res}')
    return res


def main(run: Path) -> None:
    F = load_folds()
    ctx = RunContext.open(run)
    out = run / 'stage1'
    out.mkdir(exist_ok=True)
    # VLC: the network-level labelled flows (finetune pools + test pools = every labelled flow once)
    man = pd.read_parquet(run / 'manifest.parquet'); man['key'] = capture_key(man)
    key_of = dict(zip(man.capture_id, man.key))
    lab = {}
    for k in range(3):
        for pool in ('finetune', 'test'):
            t = load_pool(ctx, k, pool)
            lab.update(dict(zip(t['flow_id'], zip(t['label'], t['capture_id']))))
    vlc = vlc_sequences(run, set(lab))
    vlc['y'] = vlc.flow_id.map(lambda f: lab[f][0])
    vlc['key'] = vlc.flow_id.map(lambda f: key_of[lab[f][1]])
    vlc = no_handshake_gaps(vlc)
    cg = no_handshake_gaps(v1_rows(['CG']))
    g5 = no_handshake_gaps(v1_rows(['5G']))
    for c in DROP:
        cg[c] = 0.0; g5[c] = 0.0
    cols = ['flow_id', 'key', 'y', 'packet_sizes', 'iats', 'directions'] + DROP
    res = {'cg': evaluate('cg', pd.concat([vlc[cols], cg[cols]], ignore_index=True), F, out),
           '5g': evaluate('5g', g5[cols], F, out),
           'source_probe_vlc_vs_5g': source_probe(vlc[cols], g5[cols])}
    print('\n' + json.dumps(res, default=float))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
