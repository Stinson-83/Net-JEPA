"""Stage 0b round 2: source probe and min-size probe on the classes shared by VLC and 5G
(metaverse, video_conferencing, video_on_demand), before and after each fidelity fix.

Sequences (first 64 packets of a flow, every packet, iat in seconds, first iat 0):
  VLC v1      main:data/traffic_csvs as derived (Ethernet frame sizes, raw doubling kept)
  VLC v2      this repo's Steps 1-4 on the VLC pcapng files (RUN_DIR): exact duplicates removed,
              size = IP total length (ip_len)
  5G          v1 derived sequences (raw-IP link type: size = IP total length), re-segmented at
              the path MSS (Stage 0a rule). The 5G raw pcaps are login-gated.
Stages
  before        VLC v1 vs 5G v1 as derived
  link layer    VLC v2 (IP total length) vs 5G re-segmented (IP total length)
  + quantum q   both sides, every timestamp floored to q. 5G has no absolute timestamps in v1, so
                its flow time is cumsum(iat) plus a random phase in [0, q) per flow (seed 0).

Probes (StratifiedGroupKFold(3) by capture, seeds 0,1,2; GBDT HistGradientBoosting, random_state 0)
  source probe    per-flow sequence statistics (feats.flow_stats without the v1-only columns
                  protocol_id, rtt, rtt_valid, syn/fin/rst counts)
  min-size probe  the single feature s_min (smallest packet of the flow)
  zero-gap rule   "any zero gap -> VLC", balanced accuracy

PRE-DECLARED quantum selection rule (classification accuracy is never used). Candidates q in GRID,
all >= the coarsest native resolution of any source (1 us, measured in Stage 0b).
  v1 (written before any run): the smallest q whose zero-gap rule balanced accuracy is <= 0.60;
     if none qualifies, the q with the lowest source-probe balanced accuracy.
  v2 (AMENDED after a dry run on 30 of 58 VLC files, before the full-data run): v1 counts a rule
     that is informative in reverse (bal-acc 0.305 = 0.695 inverted) as passing, and left the
     native 1 us out of the candidates. v2: the smallest q with |zero-gap bal-acc - 0.5| <= 0.10;
     if none qualifies, the q with the lowest source-probe balanced accuracy. The decision uses v2;
     both choices are printed.

Usage: PYTHONPATH=src:scripts/stage0:docs/h2_validation/scripts .venv/bin/python scripts/stage0/probe_round2.py RUN_DIR
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

import v1_seq
from feats import flow_stats

warnings.filterwarnings('ignore')
SEEDS = (0, 1, 2)
SHARED = ['metaverse', 'video_conferencing', 'video_on_demand']
GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]          # 1e-6 = the native 1 us of every source
VLC_CLASS = {'netflix': 'video_on_demand', 'prime': 'video_on_demand', 'youtube': 'video_on_demand',
             'teams': 'video_conferencing', 'roblox': 'metaverse'}
DROP = ['protocol_id', 'rtt', 'rtt_valid', 'syn_count', 'fin_count', 'rst_count']
N = 64


def vlc_v2(run: Path) -> pd.DataFrame:
    man = pd.read_parquet(run / 'manifest.parquet')
    rows = []
    for cid, path in man[['capture_id', 'path']].values:
        app = Path(path).stem.split('_')[0]
        if app not in VLC_CLASS:
            continue
        pk = pd.read_parquet(run / 'packets_flow' / f'{cid}.parquet', columns=['flow_idx', 'ts', 'ip_len', 'dir'])
        pk = pk[pk.flow_idx >= 0].sort_values(['flow_idx', 'ts'], kind='stable')
        for _, f in pk.groupby('flow_idx'):
            f = f.head(N)
            if len(f) < 2:
                continue
            rows.append(dict(source='VLC', traffic_type=VLC_CLASS[app], source_file=f'vlc:{Path(path).stem}',
                             packet_sizes=f.ip_len.tolist(), abs_ts=f.ts.to_numpy(), directions=f.dir.tolist()))
    df = pd.DataFrame(rows)
    df['iats'] = [np.diff(t, prepend=t[0]).tolist() for t in df.abs_ts]
    return df


def quantise(df: pd.DataFrame, q) -> pd.DataFrame:
    if q is None:
        return df
    df = df.copy()
    rng = np.random.default_rng(0)
    out = []
    for r in df.itertuples():
        t = r.abs_ts if isinstance(getattr(r, 'abs_ts', None), np.ndarray) else np.cumsum(r.iats) + rng.uniform(0, q)
        tq = np.floor(np.asarray(t) / q) * q
        out.append(np.round(np.diff(tq, prepend=tq[0]), 9).tolist())
    df['iats'] = out
    return df


def features(df):
    d = df.copy()
    for c in DROP:
        if c not in d:
            d[c] = 0.0
    X = flow_stats(d).drop(columns=DROP)
    return X


def _cv(X, df):
    cats = sorted(df.source.unique()); y = np.array([cats.index(s) for s in df.source]); g = df.source_file.values
    b = []
    for s in SEEDS:
        for tr, te in StratifiedGroupKFold(3, shuffle=True, random_state=s).split(X, y, g):
            if len(set(y[tr])) < len(cats):
                continue
            b.append(balanced_accuracy_score(y[te], HGB(max_iter=300, random_state=0).fit(X[tr], y[tr]).predict(X[te])))
    return float(np.mean(b)), float(np.std(b))


def zero_rule(df):
    pred = np.where([any(x == 0 for x in t[1:]) for t in df.iats], 'VLC', '5G')
    return balanced_accuracy_score(df.source, pred)


def report(name, df):
    X = features(df)
    sp = _cv(X.values, df); mp = _cv(X[['s_min']].values, df); zr = zero_rule(df)
    zshare = df.groupby('source').iats.apply(lambda s: np.mean([any(x == 0 for x in t[1:]) for t in s])).round(3).to_dict()
    print(f'{name:34s} source probe bal-acc {sp[0]:.3f}±{sp[1]:.3f} | min-size probe {mp[0]:.3f}±{mp[1]:.3f} | '
          f'zero-gap rule {zr:.3f} (flows with a zero gap {zshare}) | n {dict(df.source.value_counts())}, '
          f'captures {df.source_file.nunique()}')
    return sp[0], zr


if __name__ == '__main__':
    run = Path(sys.argv[1])
    v1 = v1_seq.load()
    v1 = v1[v1.traffic_type.isin(SHARED) & v1.source.isin(['VLC', '5G'])].reset_index(drop=True)
    g5 = v1_seq.apply_resegment(v1[v1.source == '5G'].reset_index(drop=True))
    vlc2 = vlc_v2(run)
    vlc_caps = sorted(vlc2.source_file.str.replace('vlc:', '').unique())
    print(f'VLC captures from {run}: {len(vlc_caps)} {vlc_caps}')
    keep = ['source', 'traffic_type', 'source_file', 'packet_sizes', 'iats', 'directions']
    before = v1[keep].copy()
    before['source_file'] = before.source_file.map(str)
    report('before (v1 VLC vs v1 5G)', before)
    report('before, same VLC captures as v2', before[(before.source == '5G') | before.source_file.str.extract(r'([^/]+)\.csv$')[0].isin(vlc_caps)])
    res = {}
    for q in GRID:
        both = pd.concat([quantise(vlc2, q)[keep], quantise(g5.assign(abs_ts=None), q)[keep]], ignore_index=True)
        res[q] = report(f'link layer fixed, quantum {q:g} s', both)
    lowest_probe = min(GRID, key=lambda q: res[q][0])
    ok1 = [q for q in GRID if q > 1e-6 and res[q][1] <= 0.60]
    ok2 = [q for q in GRID if abs(res[q][1] - 0.5) <= 0.10]
    print(f'rule v1 choice: {min(ok1) if ok1 else lowest_probe:g} s'
          f'{"" if ok1 else " (none passed; lowest source probe)"}')
    print(f'rule v2 choice (used): {min(ok2) if ok2 else lowest_probe:g} s'
          f'{"" if ok2 else " (none passed; lowest source probe)"}')
