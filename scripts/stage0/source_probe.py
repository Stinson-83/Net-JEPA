"""Stage 0a: source probe (GBDT on per-flow stats, capture-grouped 3-fold x 3 repeats, the
validation's Exp 4 protocol) before and after re-segmentation, on the 4 classes shared by sources.

Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/source_probe.py
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

import v1_seq
from feats import SHARED, flow_stats

warnings.filterwarnings('ignore')
SEEDS = (0, 1, 2)


def probe(df, cols=None):
    X = flow_stats(df)
    if cols == 'no_timing':
        X = X[[c for c in X.columns if not (c.startswith('lt_') or c in ('dur', 'rtt', 'rtt_valid'))]]
    X = X.values
    cats = sorted(df.source.unique()); ys = np.array([cats.index(s) for s in df.source]); g = df.source_file.values
    acc, bacc = [], []
    for r in SEEDS:
        for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=r).split(X, ys, g):
            if len(set(ys[a])) < len(cats):
                continue
            p = HGB(max_iter=300, random_state=0).fit(X[a], ys[a]).predict(X[b])
            acc.append(accuracy_score(ys[b], p)); bacc.append(balanced_accuracy_score(ys[b], p))
    return np.mean(acc), np.std(acc), np.mean(bacc), np.std(bacc)


def zero_gap_rule(df):
    sub = df[df.source.isin(['5G', 'VLC'])]
    pred = np.where([any(x == 0.0 for x in t[1:]) for t in sub.iats], 'VLC', '5G')
    return accuracy_score(sub.source, pred), balanced_accuracy_score(sub.source, pred)


def big_share(df):
    return {s: round(float(np.mean(np.concatenate([np.array(x) for x in d.packet_sizes]) > 1500)), 4)
            for s, d in df.groupby('source')}


if __name__ == '__main__':
    df = v1_seq.load()
    sh = df[df.traffic_type.isin(SHARED)].reset_index(drop=True)
    variants = {
        'v1 as derived (reference)': sh,
        'fix: re-segmented at path MSS': v1_seq.apply_resegment(sh),
        'exploratory: re-segmented + sizes at L3': v1_seq.strip_l2(v1_seq.apply_resegment(sh)),
        'exploratory: re-seg + L3 + no header-only': v1_seq.drop_small(v1_seq.apply_resegment(sh)),
    }
    print(f'shared classes {SHARED}; flows {len(sh)}; captures {sh.source_file.nunique()}; '
          f'{dict(sh.source.value_counts())}; seeds {SEEDS}')
    for name, d in variants.items():
        a, sa, b, sb = probe(d)
        a2, sa2, b2, sb2 = probe(d, 'no_timing')
        za, zb = zero_gap_rule(d)
        print(f'{name:42s} probe acc {a:.3f}±{sa:.3f} bal {b:.3f}±{sb:.3f} | no-timing feats acc {a2:.3f}±{sa2:.3f} '
              f'bal {b2:.3f}±{sb2:.3f} | zero-gap rule (5G vs VLC) acc {za:.3f} bal {zb:.3f} | L3>1500 share {big_share(d)}')
