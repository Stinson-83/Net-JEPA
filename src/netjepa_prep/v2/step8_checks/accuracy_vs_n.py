"""Accuracy vs N — how many packets does a decision need?

Re-extracts features with N = 8 ... 128 sequence packets (Steps 6-7 only) and
scores the tabular baseline. No gain beyond the handshake length, or a curve
that is flat well before 64, means N = 64 is not justified (cf. Bernaille et
al. 2006)."""
from __future__ import annotations

from .common import classify, derive, write_report


def run(ctx, seed: int = 0) -> None:
    rows = []
    for n in ctx.cfg['step8']['n_values']:
        child = ctx if n == ctx.cfg['step6']['n_packets'] else \
            derive(ctx, f'n{n}', [f'step6.n_packets={n}'], [6, 7])
        rows.append({'n_packets': n, **classify(child, seed)})
    write_report(ctx, 'accuracy_vs_n', rows)
