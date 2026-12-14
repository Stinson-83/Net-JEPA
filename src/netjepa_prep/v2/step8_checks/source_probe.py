"""Source probe — can the features tell which DATASET a flow came from?

A tabular classifier predicts ``source`` from the features, with whole captures
held out (so it cannot simply memorise a capture). It is run over all labelled
flows and inside every class that exists in >= 2 sources, for all feature
groups together and for each group alone. Balanced accuracy near 1.0 means the
features carry a source fingerprint (cf. Arp et al. 2022; Jacobs et al. 2022);
``chance`` is 1 / number of sources."""
from __future__ import annotations

import numpy as np

from .common import GROUPS, fit_predict, flatten, labelled_flows, scores, write_report


def probe(data: dict, target: np.ndarray, groups: str, kind: str, seed: int, n_splits: int = 3) -> dict:
    from sklearn.model_selection import StratifiedGroupKFold
    caps = data['capture_id']
    n_groups = min(n_splits, *(len(np.unique(caps[target == t])) for t in np.unique(target)))
    if len(np.unique(target)) < 2 or n_groups < 2:
        return {'n_test': 0}
    x = flatten(data, groups)
    pred = np.empty(len(target), dtype=object)
    for tr, te in StratifiedGroupKFold(n_groups, shuffle=True, random_state=seed).split(x, target, caps):
        pred[te] = fit_predict(x[tr], target[tr], x[te], kind, seed)
    return scores(target, pred)


def run(ctx, seed: int = 0) -> None:
    data = labelled_flows(ctx, seed)
    kind = ctx.cfg['step8']['classifier']
    scopes = [('ALL', np.ones(len(data['label']), bool))]
    for cls in np.unique(data['capture_class']):
        m = data['capture_class'] == cls
        if len(np.unique(data['source'][m])) >= 2:
            scopes.append((cls, m))
    rows = []
    for scope, m in scopes:
        sub = {k: v[m] for k, v in data.items()}
        for groups in [GROUPS] + list(GROUPS):
            res = probe(sub, sub['source'], groups, kind, seed)
            rows.append({'scope': scope, 'features': groups, 'n_sources': len(np.unique(sub['source'])),
                         'chance': 1.0 / max(len(np.unique(sub['source'])), 1), **res})
    write_report(ctx, 'source_probe', rows)
