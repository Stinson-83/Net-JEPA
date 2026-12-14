"""Mixed-capture test — two apps running at the same time on one network.

Test captures of DIFFERENT classes are paired, the second one is shifted in time
so both start together, and their packets are merged into one capture. Steps
3-6 are redone on the merged captures, so flows and the host context P now see
both apps at once. A large drop against the single-app test — especially one
that disappears when P is removed — means the context was a capture shortcut
(cf. TrafficScope's dynamic-context experiment).

The merge is done on the Step 2 packet tables, which for this pipeline is
equivalent to ``editcap -t <offset>`` + ``mergecap`` on the pcaps and keeps the
exact flow-to-original-capture mapping. Labels of the merged flows come from
Step 5's SNI / DNS / port rules only (the dominance fallback is off for mixed
captures)."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd

from ..cli import run_steps
from ..config import RunContext
from ..store import FeatureStore, load_pool
from .common import GROUPS, fit_predict, flatten, labels_for_features, scores, write_report


def merge_pair(ctx: RunContext, child: RunContext, a: dict, b: dict, new_id: str) -> dict:
    pa_, pb = (pd.read_parquet(ctx.resolve('packets', f"{c['capture_id']}.parquet")) for c in (a, b))
    ma, mb = (pd.read_parquet(ctx.resolve('handshake_meta', f"{c['capture_id']}.parquet")) for c in (a, b))
    offset = (pa_['ts'].min() - pb['ts'].min()) if len(pa_) and len(pb) else 0.0
    pb, mb = pb.assign(ts=pb['ts'] + offset), mb.assign(ts=mb['ts'] + offset)
    pk = pd.concat([pa_, pb], ignore_index=True).sort_values('ts', kind='stable').reset_index(drop=True)
    pk['capture_id'] = new_id
    pk['pkt_idx'] = np.arange(len(pk))
    pk.to_parquet(child.path('packets', f'{new_id}.parquet'), index=False)
    pd.concat([ma, mb], ignore_index=True).assign(capture_id=new_id) \
        .to_parquet(child.path('handshake_meta', f'{new_id}.parquet'), index=False)
    row = dict(a)
    row.update({'capture_id': new_id, 'path': '', 'sha256': new_id, 'capture_class': 'unknown',
                'mixed_apps': True, 'duplicate_of': '',
                'notes': f"merged {a['capture_id']} + {b['capture_id']}"})
    return row


def run(ctx, seed: int = 0) -> None:
    manifest = pd.read_parquet(ctx.resolve('manifest.parquet'))
    split = json.loads(ctx.resolve('splits.json').read_text())['seeds'][str(seed)]
    test = manifest[manifest['capture_id'].map(split) == 'test'].to_dict('records')
    rng = np.random.RandomState(seed)
    order = [test[i] for i in rng.permutation(len(test))]
    pairs, used = [], set()
    for i, a in enumerate(order):
        if i in used:
            continue
        for j in range(i + 1, len(order)):
            if j not in used and order[j]['capture_class'] != a['capture_class']:
                pairs.append((a, order[j]))
                used |= {i, j}
                break
    if not pairs:
        ctx.log.warning('mixed_capture: no two test captures of different classes — nothing to do')
        return

    cfg = copy.deepcopy(ctx.cfg)
    cfg['paths']['out'] = str(ctx.run_dir / 'derived')
    child = RunContext.create(cfg, run_id='mixed', derive_from=ctx.run_dir)
    rows = [merge_pair(ctx, child, a, b, f'mixed_{k:04d}') for k, (a, b) in enumerate(pairs)]
    pd.DataFrame(rows)[manifest.columns].to_parquet(child.path('manifest.parquet'), index=False)
    run_steps(child, [3, 4, 5, 6])

    kind = ctx.cfg['step8']['classifier']
    store = FeatureStore(ctx)
    tr = load_pool(ctx, seed, 'finetune', store)
    single = load_pool(ctx, seed, 'test', store)
    paired = {a['capture_id'] for a, _ in pairs} | {b['capture_id'] for _, b in pairs}
    keep = np.isin(single['capture_id'], list(paired))
    single = {k: v[keep] for k, v in single.items()}
    mixed = labels_for_features(child, FeatureStore(child).load(), ctx.cfg['step7']['eval_min_confidence'])

    out = []
    for groups in (GROUPS, GROUPS.replace('P', ''), 'P'):
        x_tr = flatten(tr, groups)
        for name, te in (('single_app', single), ('mixed', mixed)):
            pred = fit_predict(x_tr, tr['label'], flatten(te, groups), kind, seed)
            out.append({'features': groups, 'test_set': name, 'n_pairs': len(pairs), **scores(te['label'], pred)})
    write_report(ctx, 'mixed_capture', out)
