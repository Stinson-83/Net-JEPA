"""Stage 0d round 2: what Step 5 did with the draft labels, per app (VLC run).

Per app: flows and bytes by outcome (app via sni / dns / ip_range; background; uncertain: shared
name, prior mismatch, unnamed), the share of the app's bytes labelled as its own class, and the
remaining ambiguities (names of other apps inside single-app captures, high-byte unlabelled flows).
Usage: PYTHONPATH=src .venv/bin/python scripts/stage0/label_outcomes.py RUN_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == '__main__':
    run = Path(sys.argv[1])
    lab = pd.read_parquet(run / 'flow_labels.parquet')
    fl = pd.read_parquet(run / 'flows.parquet')[['flow_id', 'bytes_up', 'bytes_down', 'server_port', 'proto']]
    man = pd.read_parquet(run / 'manifest.parquet')[['capture_id', 'path', 'capture_class', 'eval_tag']]
    man['app'] = man.path.map(lambda p: Path(p).stem.split('_')[0])
    man['capture'] = man.path.map(lambda p: Path(p).stem)
    d = lab.merge(fl, on='flow_id').merge(man, on='capture_id')
    d['bytes'] = d.bytes_up + d.bytes_down
    d['outcome'] = np.select(
        [d.label_group.eq('app') & d.label.eq(d.capture_class), d.label_group.eq('app'),
         d.label_group.eq('background'), d.label_source.str.endswith('_shared'), d.prior_mismatch,
         d.matched_name.ne('')],
        ['own_class', 'other_class', 'background', 'uncertain_shared', 'uncertain_mismatch', 'uncertain_named'],
        'uncertain_unnamed')
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    single = d[d.eval_tag != 'real_mixed']
    t = single.pivot_table(index='app', columns='outcome', values='bytes', aggfunc='sum', fill_value=0)
    print('share of each app\'s BYTES by outcome (single-app captures):')
    print(t.div(t.sum(axis=1), axis=0).round(3).to_string())
    f = single.pivot_table(index='app', columns='outcome', values='flow_id', aggfunc='count', fill_value=0)
    print('\nFLOWS by outcome:'); print(f.to_string())
    src = single[single.outcome == 'own_class'].groupby(['app', 'label_source']).bytes.sum().unstack(fill_value=0)
    print('\nown-class bytes by label source:'); print((src.div(src.sum(axis=1), axis=0)).round(3).to_string())
    print('\nreal-mixed captures (labelled per flow by own SNI only):')
    rm = d[d.eval_tag == 'real_mixed']
    print(rm.groupby(['capture', 'label_group', 'label'], dropna=False).agg(flows=('flow_id', 'size'), bytes=('bytes', 'sum')).to_string())
    print('\nambiguity A: other apps\' names inside single-app captures (prior mismatch), top 20 by flows:')
    mm = single[single.prior_mismatch].groupby(['app', 'matched_name', 'matched_pattern']).agg(
        flows=('flow_id', 'size'), bytes=('bytes', 'sum')).sort_values('flows', ascending=False).head(20)
    print(mm.to_string())
    print('\nambiguity B: captures whose other-app names suggest real mixing (>= 1% of capture bytes):')
    cb = single.groupby('capture').bytes.sum()
    mx = single[single.prior_mismatch].groupby('capture').bytes.sum().div(cb).dropna()
    print(mx[mx >= 0.01].round(3).to_string() if (mx >= 0.01).any() else '  none')
    print('\nambiguity C: largest unlabelled (uncertain_unnamed) flows per app (share of app bytes):')
    ab = single.groupby('app').bytes.sum()
    un = single[single.outcome == 'uncertain_unnamed'].assign(share=lambda x: x.bytes / x.app.map(ab))
    print(un.sort_values('share', ascending=False).groupby('app').head(3)[
        ['app', 'capture', 'proto', 'server_port', 'share']].round(4).to_string(index=False))
