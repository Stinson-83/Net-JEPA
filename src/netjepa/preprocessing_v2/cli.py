"""Command line for the preprocessing pipelines.

  # full v2 run (steps 1-7) into data/processed_v2/<run_id>/
  python -m netjepa.preprocessing_v2.cli run --config my.yaml --set paths.raw=/data/net_data

  # re-run only some steps in an existing run, or in a derived run that reuses
  # the upstream artifacts of a parent run
  python -m netjepa.preprocessing_v2.cli run --run-dir data/processed_v2/<id> --steps 5,7
  python -m netjepa.preprocessing_v2.cli run --derive-from data/processed_v2/<id> \
        --run-id idle30 --steps 4-7 --set step4.idle_timeout_s=30

  # SNI/DNS discovery report only (to build domains.yaml), audit scoring, checks
  python -m netjepa.preprocessing_v2.cli discover    --run-dir <run>
  python -m netjepa.preprocessing_v2.cli audit-score --run-dir <run> --csv audited.csv
  python -m netjepa.preprocessing_v2.cli check source_probe --run-dir <run>
  python -m netjepa.preprocessing_v2.cli crosscheck  --run-dir <run> --capture-id vlc_0003

  # v1, unchanged: everything after `--pipeline v1` goes to build_traffic_dataset
  python -m netjepa.preprocessing_v2.cli run --pipeline v1 --raw_dir ... --parquet_out ...
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time

from .config import RunContext, load_config, set_dotted, validate

STEPS = {1: 'step1_inventory', 2: 'step2_parse', 3: 'step3_clean', 4: 'step4_flows',
         5: 'step5_label', 6: 'step6_features', 7: 'step7_assemble'}
CHECKS = ['source_probe', 'capture_probe', 'ablation', 'accuracy_vs_n', 'sensitivity',
          'robustness', 'mixed_capture', 'v1_v2']


def parse_steps(spec: str) -> list[int]:
    out: set[int] = set()
    for part in spec.split(','):
        if '-' in part:
            a, b = part.split('-')
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    bad = out - set(STEPS)
    if bad:
        raise SystemExit(f'unknown step(s): {sorted(bad)}')
    return sorted(out)


def run_steps(ctx: RunContext, steps: list[int]) -> None:
    for s in steps:
        t0 = time.time()
        ctx.log.info('── step %d (%s) ──', s, STEPS[s])
        importlib.import_module(f'.{STEPS[s]}', __package__).run(ctx)
        ctx.log.info('step %d done in %.1fs', s, time.time() - t0)


def _context(args) -> RunContext:
    if getattr(args, 'run_dir', None):
        ctx = RunContext.open(args.run_dir)
        overrides = getattr(args, 'set', None) or []
        for o in overrides:
            set_dotted(ctx.cfg, o)
        if getattr(args, 'workers', None) is not None:
            ctx.cfg['workers'] = args.workers
        validate(ctx.cfg)
        if overrides or getattr(args, 'workers', None) is not None:
            # worker processes re-open the run from disk, so persist the change
            import yaml
            (ctx.run_dir / 'run_config.yaml').write_text(yaml.safe_dump(ctx.cfg, sort_keys=False))
            ctx.log.info('run_config.yaml updated with: %s', overrides)
        return ctx
    cfg = load_config(args.config, args.set or [])
    if args.derive_from and not args.config:
        cfg = RunContext.open(args.derive_from).cfg
        for o in args.set or []:
            set_dotted(cfg, o)
        validate(cfg)
    if args.workers is not None:
        cfg['workers'] = args.workers
    return RunContext.create(cfg, args.run_id, args.derive_from)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--pipeline' in argv and argv[argv.index('--pipeline') + 1] == 'v1':
        i = argv.index('--pipeline')
        rest = [a for a in argv[:i] + argv[i + 2:] if a != 'run']
        from netjepa.scripts import build_traffic_dataset
        sys.argv = ['build_traffic_dataset'] + rest
        build_traffic_dataset.main()
        return

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    r = sub.add_parser('run', help='run pipeline steps')
    r.add_argument('--pipeline', choices=['v1', 'v2'], default='v2')
    r.add_argument('--config', default=None)
    r.add_argument('--steps', default='1-7')
    r.add_argument('--run-id', default=None)
    r.add_argument('--run-dir', default=None, help='continue an existing run directory')
    r.add_argument('--derive-from', default=None, help='parent run whose artifacts are reused')
    r.add_argument('--set', action='append', metavar='KEY=VALUE')
    r.add_argument('--workers', type=int, default=None)

    for name in ('discover', 'audit-score', 'crosscheck'):
        p = sub.add_parser(name)
        p.add_argument('--run-dir', required=True)
        if name == 'audit-score':
            p.add_argument('--csv', required=True)
        if name == 'crosscheck':
            p.add_argument('--capture-id', required=True)

    c = sub.add_parser('check', help='Step 8 validation checks')
    c.add_argument('name', choices=CHECKS + ['all'])
    c.add_argument('--run-dir', required=True)
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--set', action='append', metavar='KEY=VALUE')
    c.add_argument('--v1-dir', default=None, help='v1_v2: where to write the v1-format export')

    args = ap.parse_args(argv)
    if args.cmd == 'run':
        ctx = _context(args)
        ctx.log.info('run directory: %s', ctx.run_dir)
        run_steps(ctx, parse_steps(args.steps))
    elif args.cmd == 'discover':
        ctx = RunContext.open(args.run_dir)
        run_steps(ctx, [5])
        ctx.log.info('review %s, then fill %s', ctx.report('step5_sni_dns_discovery.csv'),
                     ctx.cfg['step5']['domains'])
    elif args.cmd == 'audit-score':
        from .step5_label import audit_score
        print(audit_score(RunContext.open(args.run_dir), args.csv).to_string(index=False))
    elif args.cmd == 'crosscheck':
        from .crosscheck import crosscheck
        crosscheck(RunContext.open(args.run_dir), args.capture_id)
    elif args.cmd == 'check':
        ctx = _context(args)
        for name in (CHECKS if args.name == 'all' else [args.name]):
            ctx.log.info('── check: %s ──', name)
            mod = importlib.import_module(f'.step8_checks.{name}', __package__)
            kwargs = {'v1_dir': args.v1_dir} if name == 'v1_v2' else {}
            mod.run(ctx, seed=args.seed, **kwargs)


if __name__ == '__main__':
    main()
