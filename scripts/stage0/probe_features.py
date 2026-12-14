"""Stage 0a (exploratory): which single per-flow feature still identifies the source after
re-segmentation? GBDT on one feature at a time, same grouped protocol as source_probe.py (seed 0)."""
import warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
import v1_seq
from feats import SHARED, flow_stats
warnings.filterwarnings('ignore')
if __name__ == '__main__':
    df = v1_seq.apply_resegment(v1_seq.load().query('traffic_type in @SHARED').reset_index(drop=True))
    X = flow_stats(df); cats = sorted(df.source.unique()); y = np.array([cats.index(s) for s in df.source])
    res = []
    for c in X.columns:
        b = []
        for a, t in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X, y, df.source_file):
            b.append(balanced_accuracy_score(y[t], HGB(max_iter=100, random_state=0).fit(X[[c]].values[a], y[a]).predict(X[[c]].values[t])))
        res.append((np.mean(b), c))
    for b, c in sorted(res, reverse=True)[:12]:
        print(f'{c:12s} bal-acc {b:.3f}')
    for s, d in df.groupby('source'):
        print(s, 'min size per flow: median', int(np.median([min(x) for x in d.packet_sizes])),
              '| rtt_valid', round(d.rtt_valid.mean(), 3), '| protocol mix', d.protocol_id.value_counts(normalize=True).round(2).to_dict())
