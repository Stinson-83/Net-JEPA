"""Stage 0d: SNI / DNS discovery per APP (Step 5's report is per capture class, and Step 1 keeps no
app name), as the input for a hand-written domains.draft.yaml.

For every app: the matched server names (SNI, else DNS answer joined in Step 5) ranked by bytes,
with flow count, bytes share within the app, number of captures, and in how many OTHER apps the
same name appears (shared infrastructure -> ambiguous).
Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/discover_by_app.py RUN_DIR [TOP_N]
"""
import sys
from pathlib import Path

import pandas as pd

if __name__ == '__main__':
    run, top = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 12
    lab = pd.read_parquet(run / 'flow_labels.parquet')
    fl = pd.read_parquet(run / 'flows.parquet')[['flow_id', 'bytes_up', 'bytes_down']]
    man = pd.read_parquet(run / 'manifest.parquet')[['capture_id', 'path']]
    man['app'] = man.path.map(lambda p: Path(p).stem.split('_')[0])
    d = lab.merge(fl, on='flow_id').merge(man, on='capture_id')
    d['bytes'] = d.bytes_up + d.bytes_down
    tot = d.groupby('app').agg(flows=('flow_id', 'size'), bytes=('bytes', 'sum'), captures=('capture_id', 'nunique'))
    named = d[d.matched_name != '']
    cov = named.groupby('app').agg(named_flows=('flow_id', 'size'), named_bytes=('bytes', 'sum'))
    print((tot.join(cov).assign(named_flow_share=lambda x: (x.named_flows / x.flows).round(3),
                                named_byte_share=lambda x: (x.named_bytes / x.bytes).round(3))).to_string())
    g = named.groupby(['app', 'matched_name']).agg(flows=('flow_id', 'size'), bytes=('bytes', 'sum'),
                                                   captures=('capture_id', 'nunique'),
                                                   kind=('name_kind', lambda s: ','.join(sorted(set(s))))).reset_index()
    apps_per_name = g.groupby('matched_name').app.nunique()
    g['other_apps'] = g.matched_name.map(apps_per_name) - 1
    g['byte_share'] = (g.bytes / g.app.map(tot.bytes)).round(4)
    out = g.sort_values(['app', 'bytes'], ascending=[True, False]).groupby('app').head(top)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print(out[['app', 'matched_name', 'flows', 'captures', 'byte_share', 'other_apps', 'kind']].to_string(index=False))
    g.to_csv(run / 'reports' / 'stage0_discovery_by_app.csv', index=False)
