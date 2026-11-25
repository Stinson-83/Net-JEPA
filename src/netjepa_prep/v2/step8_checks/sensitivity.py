"""Setting sensitivity — do results swing with arbitrary thresholds?

Idle timeout changes the flows themselves (Steps 4-7 are redone); burst gap and
context window only change features (Steps 6-7)."""
from __future__ import annotations

from .common import classify, derive, write_report


def run(ctx, seed: int = 0) -> None:
    cfg, s8 = ctx.cfg, ctx.cfg['step8']
    sweeps = [
        ('step4.idle_timeout_s', s8['idle_timeouts_s'], cfg['step4']['idle_timeout_s'], [4, 5, 6, 7], 'idle'),
        ('step6.burst_gap_ms', s8['burst_gaps_ms'], cfg['step6']['burst_gap_ms'], [6, 7], 'gap'),
        ('step6.context_window_s', s8['context_windows_s'], cfg['step6']['context_window_s'], [6, 7], 'ctx'),
    ]
    rows = []
    for key, values, current, steps, tag in sweeps:
        for v in values:
            child = ctx if v == current else derive(ctx, f'{tag}{v}', [f'{key}={v}'], steps)
            rows.append({'setting': key, 'value': v, 'is_default': v == current, **classify(child, seed)})
    write_report(ctx, 'sensitivity', rows)
