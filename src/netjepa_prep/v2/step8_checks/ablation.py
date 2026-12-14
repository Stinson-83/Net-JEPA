"""Feature-group ablation — drop X, B, H, S or P one at a time (and use each
alone). If removing one group (e.g. P) costs most of the accuracy, the model is
leaning on that group."""
from __future__ import annotations

from .common import GROUPS, classify, write_report


def run(ctx, seed: int = 0) -> None:
    rows = [{'features': GROUPS, 'variant': 'all', **classify(ctx, seed, GROUPS)}]
    for g in GROUPS:
        rows.append({'features': GROUPS.replace(g, ''), 'variant': f'without {g}',
                     **classify(ctx, seed, GROUPS.replace(g, ''))})
    for g in GROUPS:
        rows.append({'features': g, 'variant': f'only {g}', **classify(ctx, seed, g)})
    rows.append({'features': 'SHP', 'variant': 'baseline concat(S, H, P)', **classify(ctx, seed, 'SHP')})
    write_report(ctx, 'ablation', rows)
