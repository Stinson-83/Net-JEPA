"""Stage 2 item 5: Purdue VCA ingest report and the source probe VLC vs Purdue (video_conferencing).

Reports: capture counts per VCA x scenario, link type, max IP length vs MTU, Step 5 label outcomes
per VCA (flows, bytes), a label-contamination check (labelled flows whose address list belongs to
another VCA than the experiment's), and the source probe.

Source probe (fixed before any result): video_conferencing flows only, label_group app,
confidence >= medium. VLC = the VLC Teams captures; Purdue = 60 captures drawn at random
(seed s) from all Purdue VCAs, and separately 60 from Purdue Teams only. Target = source;
StratifiedGroupKFold(3) by capture, seeds 0, 1, 2; balanced accuracy.
  stats  HGB (max_iter 200, random_state 0) on S + H
  raw    kNN L1, k 5, on the first 32 packets' size / direction / gap (X channels 0-2)

Usage: PYTHONPATH=src .venv/bin/python scripts/stage2/purdue_report.py PURDUE_RUN VLC_RUN
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

from netjepa_prep.v2.config import RunContext
from netjepa_prep.v2.store import FeatureStore

RANK = {'low': 0, 'medium': 1, 'high': 2}
VCA_OF = {'zoom': 'Zoom', 'teams': 'MicrosoftTeams', 'webex': 'CiscoWebex', 'meet': 'GoogleMeet'}


def labelled_vc(run: Path, man: pd.DataFrame) -> pd.DataFrame:
    lab = pd.read_parquet(run / 'flow_labels.parquet')
    lab = lab[(lab.label_group == 'app') & (lab.label == 'video_conferencing')
              & (lab.confidence.map(RANK) >= 1)]
    return lab.merge(man[['capture_id', 'vca']], on='capture_id')


def feats(run: Path, ids) -> dict:
    return FeatureStore(RunContext.open(run)).load(ids)


def probe(Xs, y, g, kind, seed):
    pred = np.empty(len(y), dtype=y.dtype)
    for tr, te in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xs, y, g):
        clf = HGB(max_iter=200, random_state=0) if kind == 'stats' else KNeighborsClassifier(5, metric='manhattan')
        pred[te] = clf.fit(Xs[tr], y[tr]).predict(Xs[te])
    return balanced_accuracy_score(y, pred)


def main(prun: Path, vrun: Path) -> None:
    pd.set_option('display.width', 220)
    pm = pd.read_parquet(prun / 'manifest.parquet')
    pm = pm[pm.pcap_available.astype(bool)]           # drops ip_company_map.csv (an export, not a capture)
    pm['vca'] = pm.path.map(lambda p: Path(p).parts[-3])
    pm['scenario'] = pm.path.map(lambda p: Path(p).parts[-2])
    print('## Captures (converted experiments) per VCA x scenario\n')
    print(pm.pivot_table(index='vca', columns='scenario', values='capture_id', aggfunc='count', fill_value=0,
                         margins=True).to_string())
    print(f'\nlink types: {pm.link_type.value_counts().to_dict()}; capture_class: {pm.capture_class.value_counts().to_dict()}')
    mx, n, gt = 0, 0, 0
    for cid in pm.capture_id:
        p = pd.read_parquet(prun / 'packets_clean' / f'{cid}.parquet', columns=['ip_len'])
        mx, n, gt = max(mx, int(p.ip_len.max())), n + len(p), gt + int((p.ip_len > 1500).sum())
    print(f'max IP length {mx} B (Ethernet MTU 1500); share > 1500: {gt / max(n, 1):.5f} of {n} packets')

    fl = pd.read_parquet(prun / 'flows.parquet')
    lab = pd.read_parquet(prun / 'flow_labels.parquet')
    d = fl.merge(lab, on=['flow_id', 'capture_id']).merge(pm[['capture_id', 'vca']], on='capture_id')
    d['bytes'] = d.bytes_up + d.bytes_down
    print('\n## Step 5 outcomes per VCA (flows / byte share)\n')
    f = d.pivot_table(index='vca', columns='label_group', values='flow_id', aggfunc='count', fill_value=0)
    b = d.pivot_table(index='vca', columns='label_group', values='bytes', aggfunc='sum', fill_value=0)
    print(pd.concat({'flows': f, 'byte_share': b.div(b.sum(axis=1), axis=0).round(3)}, axis=1).to_string())
    app = d[d.label_group == 'app'].copy()
    app['list'] = app.matched_pattern.str.replace('range:video_conferencing_purdue_', '', regex=False).map(VCA_OF)
    cont = app.assign(other=app.list != app.vca).groupby('vca').agg(
        labelled=('flow_id', 'size'), other_vca_list=('other', 'sum'),
        other_bytes=('bytes', lambda x: float(x[app.loc[x.index, 'list'] != app.loc[x.index, 'vca']].sum())),
        bytes=('bytes', 'sum'))
    cont['other_byte_share'] = (cont.other_bytes / cont.bytes).round(4)
    print('\n## Label contamination: labelled flows on ANOTHER VCA\'s address list\n')
    print(cont[['labelled', 'other_vca_list', 'other_byte_share']].to_string())
    conf = lab.confidence.value_counts().to_dict()
    print(f'\nlabel confidence (all flows): {conf}')

    # source probe
    vm = pd.read_parquet(vrun / 'manifest.parquet')
    vm['vca'] = vm.path.map(lambda p: Path(p).name.split('_')[0])
    v = labelled_vc(vrun, vm)
    v = v[v.vca == 'teams']
    p = labelled_vc(prun, pm)
    print(f'\n## Source probe VLC vs Purdue, video_conferencing (VLC Teams: {v.capture_id.nunique()} captures, '
          f'{len(v)} flows; Purdue: {p.capture_id.nunique()} captures, {len(p)} flows)\n')
    fv = feats(vrun, v.flow_id)
    rows = []
    for subset in ('all VCAs', 'Teams only'):
        pp = p if subset == 'all VCAs' else p[p.vca == 'MicrosoftTeams']
        for s in (0, 1, 2):
            rng = np.random.RandomState(s)
            caps = rng.choice(sorted(pp.capture_id.unique()), min(60, pp.capture_id.nunique()), replace=False)
            fp = feats(prun, pp[pp.capture_id.isin(caps)].flow_id)
            y = np.r_[np.zeros(len(fv['flow_id']), int), np.ones(len(fp['flow_id']), int)]
            g = np.r_[fv['capture_id'], fp['capture_id']]
            stats = np.vstack([np.hstack([fv['S'], fv['H']]), np.hstack([fp['S'], fp['H']])])
            raw = np.vstack([fv['X'][:, :32, :3].reshape(len(fv['X']), -1), fp['X'][:, :32, :3].reshape(len(fp['X']), -1)])
            rows.append({'subset': subset, 'seed': s, 'purdue_flows': len(fp['flow_id']),
                         'stats': probe(stats, y, g, 'stats', s), 'raw': probe(raw, y, g, 'raw', s)})
    r = pd.DataFrame(rows)
    print(r.round(3).to_string(index=False))
    print('\nmean ± SD over seeds:')
    print(r.groupby('subset')[['stats', 'raw']].agg(['mean', 'std']).round(3).to_string())


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
