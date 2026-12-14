"""Capture-ID probe — does the context identify the capture a flow came from?

Inside each class, predict ``capture_id`` from the host context P and the
window summary S only (stratified K-fold over flows). Accuracy far above
``chance`` means the context acts as a capture fingerprint, the shortcut that
whole-capture host statistics (as in the original Net-JEPA features) provide."""
from __future__ import annotations

import numpy as np

from .common import fit_predict, flatten, labelled_flows, scores, write_report


def run(ctx, seed: int = 0) -> None:
    from sklearn.model_selection import StratifiedKFold
    data = labelled_flows(ctx, seed)
    kind = ctx.cfg['step8']['classifier']
    rows = []
    for cls in np.unique(data['capture_class']):
        m = data['capture_class'] == cls
        caps, counts = np.unique(data['capture_id'][m], return_counts=True)
        keep = np.isin(data['capture_id'], caps[counts >= 6]) & m
        target = data['capture_id'][keep]
        if len(np.unique(target)) < 2:
            continue
        sub = {k: v[keep] for k, v in data.items()}
        for groups in ('P', 'S', 'SP'):
            x = flatten(sub, groups)
            pred = np.empty(len(target), dtype=object)
            for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, target):
                pred[te] = fit_predict(x[tr], target[tr], x[te], kind, seed)
            _, c = np.unique(target, return_counts=True)
            rows.append({'capture_class': cls, 'features': groups, 'n_captures': len(c),
                         'chance': float(c.max() / c.sum()), **scores(target, pred)})
    write_report(ctx, 'capture_probe', rows)
