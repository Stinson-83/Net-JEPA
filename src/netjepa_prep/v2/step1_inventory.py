"""Step 1 — source inventory -> manifest.parquet (one row per capture file).

Files that are flow/packet *exports* (CSV) are listed with
``pcap_available = False`` and are never parsed by v2: all v2 features must
come from one extractor run on raw packets."""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from .config import RunContext, run_per_capture
from .pcapio import capture_summary, detect_format

MANIFEST_COLUMNS = [
    'capture_id', 'source', 'path', 'sha256', 'capture_class', 'device', 'capture_point',
    'link_type', 'start_ts', 'end_ts', 'duration_s', 'n_packets', 'file_size',
    'pcap_available', 'mixed_apps', 'tunnelled', 'duplicate_of', 'notes', 'size_basis', 'eval_tag',
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def _class_for(rel: str, class_map: dict) -> str | None:
    rel = rel.lower()
    hits = [k for k in class_map if k.lower() in rel]
    return class_map[max(hits, key=len)] if hits else None


def _capinfos(path: Path) -> dict | None:
    """Capture metadata from Wireshark's capinfos (table output, matched by
    column header so the column order does not matter). ``None`` on any
    problem — the built-in reader is used instead."""
    try:
        out = subprocess.run(['capinfos', '-T', '-m', '-E', '-c', '-a', '-e', '-u', '-S', str(path)],
                             capture_output=True, text=True, timeout=3600, check=True).stdout
        header, values = (next(csv.reader([ln])) for ln in out.strip().splitlines()[:2])
        col = {h.strip().lower(): v for h, v in zip(header, values)}

        def get(*words: str) -> str:
            return next(v for h, v in col.items() if all(w in h for w in words))
        return {'link_type': get('encapsulation'), 'n_packets': int(get('number of packets')),
                'duration_s': float(get('duration')), 'start_ts': float(get('start')),
                'end_ts': float(get('end'))}
    except Exception:  # noqa: BLE001
        return None


def _inspect(ctx: RunContext, item: dict) -> dict:
    path = Path(item['path'])
    row = dict(item)
    row['file_size'] = path.stat().st_size
    row['sha256'] = _sha256(path)
    meta = {'link_type': '', 'n_packets': 0, 'start_ts': 0.0, 'end_ts': 0.0, 'duration_s': 0.0}
    if row['pcap_available']:
        if detect_format(path) == 'unknown':
            row['pcap_available'] = False
            row['notes'] = (row['notes'] + ' | not a pcap/pcapng file').strip(' |')
        else:
            mode = ctx.cfg['step1']['use_capinfos']
            use = (mode is True) or (mode == 'auto' and shutil.which('capinfos') is not None)
            meta = (_capinfos(path) if use else None) or capture_summary(path)
    row.update(meta)
    return row


def run(ctx: RunContext) -> pd.DataFrame:
    cfg, log = ctx.cfg, ctx.log
    raw = Path(cfg['paths']['raw'])
    pcap_ext = {e.lower() for e in cfg['step1']['pcap_extensions']}
    export_ext = {e.lower() for e in cfg['step1']['export_extensions']}

    items = []
    for source, sc in cfg['sources'].items():
        root = raw / sc['root']
        if not root.is_dir():
            log.warning('step1: source %s: %s not found — skipped', source, root)
            continue
        files = []
        for p in sorted(root.rglob('*')):
            rel = p.relative_to(root)
            if not p.is_file() or p.suffix.lower() not in pcap_ext | export_ext:
                continue
            if any(fnmatch.fnmatch(part, pat) for part in rel.parts for pat in sc.get('exclude', [])):
                continue
            files.append(p)
        for i, p in enumerate(files):
            rel = str(p.relative_to(root))
            cls = _class_for(rel, sc.get('class_map', {}))
            items.append({
                'capture_id': f'{source}_{i:04d}', 'source': source, 'path': str(p),
                'capture_class': cls or 'unknown',
                'device': sc.get('device', 'unknown'), 'capture_point': sc.get('capture_point', 'unknown'),
                'pcap_available': p.suffix.lower() in pcap_ext,
                'mixed_apps': bool(sc.get('mixed_apps', False)) or p.stem in sc.get('mixed_captures', []),
                # captures that really carry several apps at once: labelled per flow by their own
                # name only, and kept as a real-mixed test case
                'eval_tag': 'real_mixed' if p.stem in sc.get('mixed_captures', []) else '',
                'size_basis': 'ip_total_length',          # Step 6 sizes (see step6_features)
                'tunnelled': str(sc.get('tunnelled', 'unknown')),
                'duplicate_of': '', 'notes': sc.get('notes', '') + ('' if cls else ' | no class_map match'),
            })
    if not items:
        raise SystemExit(f'step1: no capture files found under {raw} — check paths.raw and sources.*.root')

    rows = run_per_capture(_inspect, ctx, items)
    df = pd.DataFrame(rows)

    first_by_hash: dict[str, str] = {}
    for i, r in df.iterrows():
        if r['sha256'] in first_by_hash:
            df.at[i, 'duplicate_of'] = first_by_hash[r['sha256']]
        else:
            first_by_hash[r['sha256']] = r['capture_id']

    df = df[MANIFEST_COLUMNS]
    df.to_parquet(ctx.path('manifest.parquet'), index=False)

    summary = {
        'n_files': int(len(df)),
        'by_source': {s: {'files': int(len(g)), 'pcap_available': int(g['pcap_available'].sum()),
                          'classes': sorted(g['capture_class'].unique().tolist())}
                      for s, g in df.groupby('source')},
        'duplicates': df.loc[df['duplicate_of'] != '', ['capture_id', 'duplicate_of']].values.tolist(),
        'sources_without_pcap': sorted(df.groupby('source')['pcap_available'].any()
                                       .loc[lambda s: ~s].index.tolist()),
        'unknown_class': df.loc[df['capture_class'] == 'unknown', 'path'].tolist(),
    }
    ctx.report('step1_inventory.json').write_text(json.dumps(summary, indent=2))
    for s in summary['sources_without_pcap']:
        log.warning('step1: source %s has NO raw pcaps (exports only) — excluded from v2', s)
    log.info('step1: %d files, %d with pcaps, %d duplicate(s)', len(df),
             int(df['pcap_available'].sum()), len(summary['duplicates']))
    return df


def usable_captures(ctx: RunContext) -> pd.DataFrame:
    """Manifest rows Steps 2+ process: real pcaps, first copy of each file."""
    m = pd.read_parquet(ctx.resolve('manifest.parquet'))
    m = m[m['pcap_available'] & (m['duplicate_of'] == '')]
    subset = ctx.cfg.get('capture_subset')          # set by Step 8 reruns that touch few captures
    if subset:
        m = m[m['capture_id'].isin(subset)]
    return m.reset_index(drop=True)
