"""Stage 0f: the validation's analytic power calculation (docs/h2_validation/scripts/power.py)
re-run on the Stage 0 group counts (data/folds/captures.csv), per table (rule 5: 5G separate
from network-level sources), at alpha .05 and at the Holm worst case for 3 primary comparisons.

Effective n = harmonic-mean-style count of test groups per class under macro averaging
(C^2 / sum(1/n_c)); paired per-group differences with SD 0.10 / 0.15 / 0.20 (assumed, as in the
validation). Nadeau-Bengio row: the frozen split has k=3, r=1, so J=3 and df=2.
Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/power.py
"""
from pathlib import Path
from statistics import NormalDist

import pandas as pd

N = NormalDist()
caps = pd.read_csv(Path(__file__).resolve().parents[2] / 'data' / 'folds' / 'captures.csv')
tables = {
    'network-level (VLC + CG)': caps[caps.source.isin(['VLC', 'CG'])],
    '5G (VPN mode)': caps[caps.source == '5G'],
    'all pooled (not allowed for primary tables until 0a passes)': caps,
}
for name, d in tables.items():
    g = d.groupby('traffic_class').group.nunique()
    n_eff = len(g) ** 2 / sum(1 / n for n in g)        # var(macro mean) = sd^2 / C^2 * sum(1/n_c)
    print(f'{name}: {len(d)} captures, {d.group.nunique()} groups, groups per class {g.to_dict()} -> effective n {n_eff:.1f}')
    for sd in (0.10, 0.15, 0.20):
        out = []
        for a, lab in ((0.05, 'a=.05'), (0.05 / 3, 'Holm worst a=.0167')):
            z = N.inv_cdf(1 - a / 2) + N.inv_cdf(0.8)
            out.append(f'{lab}: {z * sd / n_eff ** 0.5:.3f}')
        print(f'   per-group diff SD {sd:.2f}  MDE(80% power)  ' + '  '.join(out))
J, ratio, tc, tp = 3, 1 / 2, 4.303, 1.061
for s in (0.02, 0.03, 0.05):
    print(f'Nadeau-Bengio, frozen k=3 r=1 (df=2): fold-diff SD {s:.2f} -> MDE ~ {(tc + tp) * (1 / J + ratio) ** 0.5 * s:.3f}')
