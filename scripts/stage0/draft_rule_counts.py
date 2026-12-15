"""Stage 0d: per-rule flow and byte counts of domains.draft.yaml against the per-app discovery
table, plus the ambiguous names: names seen in more than one app, and high-byte names no rule covers.
Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/draft_rule_counts.py RUN_DIR
"""
import fnmatch
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def match(name, pats):
    hits = [p for p in pats if fnmatch.fnmatch(name, p) or (p.startswith('*.') and name == p[2:])]
    return max(hits, key=len) if hits else None


if __name__ == '__main__':
    run = Path(sys.argv[1])
    g = pd.read_csv(run / 'reports' / 'stage0_discovery_by_app.csv')
    d = yaml.safe_load((ROOT / 'src/netjepa_prep/configs/domains.draft.yaml').read_text())
    rules = [(c, role, p) for c, v in d['classes'].items() for role in ('main', 'helper') for p in v[role] or []]
    rules += [('background', 'background', p) for p in d['background']]
    rules += [('uncertain', 'uncertain', p) for p in d.get('uncertain') or []]
    pats = [r[2] for r in rules]
    g['rule'] = g.matched_name.map(lambda n: match(n.lower(), pats))
    info = {p: (c, role) for c, role, p in rules}
    tot = g.groupby('app').bytes.sum()
    rows = []
    for c, role, p in rules:
        s = g[g.rule == p]
        rows.append(dict(cls=c, role=role, pattern=p, flows=int(s.flows.sum()),
                         apps=','.join(f'{a}:{int(f)}' for a, f in s.groupby('app').flows.sum().items())))
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
    print(pd.DataFrame(rows).to_string(index=False))
    print('\nnames in more than one app:')
    multi = g[g.other_apps > 0].groupby('matched_name').agg(apps=('app', lambda s: ','.join(sorted(s))),
                                                            flows=('flows', 'sum'), rule=('rule', 'first'))
    print(multi.sort_values('flows', ascending=False).head(25).to_string())
    print('\nunmatched names with >= 0.5% of their app\'s bytes:')
    u = g[g.rule.isna()].assign(share=lambda x: x.bytes / x.app.map(tot))
    print(u[u.share >= 0.005].sort_values('share', ascending=False)[['app', 'matched_name', 'flows', 'share']].to_string(index=False))
    cov = g.assign(c=g.rule.notna() * g.flows).groupby('app').agg(named=('flows', 'sum'), covered=('c', 'sum'))
    print('\nnamed flows covered by a draft rule, per app:'); print(cov.assign(share=lambda x: (x.covered / x.named).round(3)).to_string())
