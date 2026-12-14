"""Config loading, run directories and per-capture parallelism for v2."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'preprocessing_v2.yaml'
REPO_ROOT = Path(__file__).resolve().parents[3]


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, assignment: str) -> None:
    """Apply one ``a.b.c=value`` override (value parsed as YAML)."""
    key, _, raw = assignment.partition('=')
    if not _:
        raise ValueError(f'override must be key=value, got {assignment!r}')
    node = cfg
    parts = key.strip().split('.')
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(raw)


def validate(cfg: dict) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f'preprocessing_v2 config: {msg}')

    need(cfg['step2']['extractor'] in ('python', 'tshark'), 'step2.extractor must be python|tshark')
    need(cfg['step3']['offload_mode'] in ('split', 'cap', 'off'), 'step3.offload_mode must be split|cap|off')
    need(cfg['step5']['label_scope'] in ('main_only', 'app_all'),
         'step5.label_scope must be main_only|app_all')
    s4 = cfg['step4']
    need(s4['idle_timeout_s'] > 0 and s4['active_timeout_s'] > 0, 'step4 timeouts must be > 0')
    s6 = cfg['step6']
    need(s6['n_packets'] >= 1 and s6['n_bursts'] >= 1, 'step6.n_packets / n_bursts must be >= 1')
    need(len(s6['size_bins']) >= 2 and len(s6['iat_bins_ms']) >= 2, 'step6 bins need >= 2 edges')
    need(not s6['context_series'], 'step6.context_series is not implemented yet')
    sp = cfg['step7']['split']
    need(abs(sp['train'] + sp['val'] + sp['test'] - 1.0) < 1e-6, 'step7.split fractions must sum to 1')


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> dict:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    if path and Path(path).resolve() != DEFAULT_CONFIG:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for o in overrides:
        set_dotted(cfg, o)
    validate(cfg)
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]


class RunContext:
    """One versioned run directory. A run may *derive* from a parent run: files
    it has not produced itself are read from the parent (used by the Step 8
    sensitivity / robustness reruns so only the changed steps are recomputed)."""

    def __init__(self, cfg: dict, run_dir: Path, parent: 'RunContext | None' = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.parent = parent
        self.log = _logger(self.run_dir)

    @classmethod
    def create(cls, cfg: dict, run_id: str | None = None,
               derive_from: str | Path | None = None) -> 'RunContext':
        rid = run_id or cfg.get('run_id') or 'auto'
        if rid == 'auto':
            rid = f"{time.strftime('%Y%m%d_%H%M%S')}_{config_hash(cfg)}"
        run_dir = Path(cfg['paths']['out']) / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / 'run_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
        meta = {'run_id': rid, 'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
                'config_hash': config_hash(cfg),
                'parent': str(Path(derive_from).resolve()) if derive_from else None}
        (run_dir / 'run_meta.json').write_text(json.dumps(meta, indent=2))
        return cls(cfg, run_dir, cls.open(derive_from) if derive_from else None)

    @classmethod
    def open(cls, run_dir: str | Path) -> 'RunContext':
        run_dir = Path(run_dir)
        cfg = yaml.safe_load((run_dir / 'run_config.yaml').read_text())
        meta_path = run_dir / 'run_meta.json'
        parent = json.loads(meta_path.read_text()).get('parent') if meta_path.is_file() else None
        return cls(cfg, run_dir, cls.open(parent) if parent else None)

    def path(self, *parts: str) -> Path:
        """Path inside this run (for writing); parent directories are created."""
        p = self.run_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def resolve(self, *parts: str) -> Path:
        """Path for reading: this run if it exists, else the nearest ancestor's."""
        p = self.run_dir.joinpath(*parts)
        if p.exists() or self.parent is None:
            return p
        return self.parent.resolve(*parts)

    def report(self, name: str) -> Path:
        return self.path('reports', name)

    @property
    def workers(self) -> int:
        w = int(self.cfg.get('workers') or 0)
        return w if w > 0 else (os.cpu_count() or 1)


def _logger(run_dir: Path) -> logging.Logger:
    log = logging.getLogger('netjepa.v2')
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter('%(asctime)s | %(levelname)-7s | %(message)s', '%H:%M:%S')
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in log.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        log.addHandler(sh)
    target = str((run_dir / 'logs' / 'run.log').resolve())
    if not any(isinstance(h, logging.FileHandler) and h.baseFilename == target for h in log.handlers):
        (run_dir / 'logs').mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(target)
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def _call(packed: tuple) -> Any:
    func, run_dir, item = packed
    return func(RunContext.open(run_dir), item)


def run_per_capture(func: Callable, ctx: RunContext, items: list, workers: int | None = None) -> list:
    """Run ``func(ctx, item)`` for every item, one process per capture.
    ``func`` must be a module-level function. Results keep the input order."""
    workers = min(workers or ctx.workers, max(len(items), 1))
    if workers <= 1 or len(items) <= 1:
        return [func(ctx, it) for it in items]
    packed = [(func, str(ctx.run_dir), it) for it in items]
    with mp.get_context('spawn').Pool(workers) as pool:
        return pool.map(_call, packed, chunksize=1)
