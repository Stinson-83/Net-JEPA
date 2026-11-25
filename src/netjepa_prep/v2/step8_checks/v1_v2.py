"""v1 vs v2 — same captures, same capture-level split, same model.

This writes a v1-format dataset (pretrain / downstream_train / val / test
parquet + labels.json) for the pcaps and split of a v2 run, using v1's OWN
code path unchanged: scapy -> Wireshark-style CSV (convert_vlc_pcap) ->
parse_csv -> extract_flows -> RTT -> per-capture host stats -> 9 + 15 features,
with v1's capture-level labels. The v1 training scripts then run on it as
usual, and ``netjepa.scripts.train_v2 --label-mode capture`` trains the same
architecture on v2 features with the same label semantics. The commands are
written to reports/step8_v1_v2.md."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..config import RunContext, run_per_capture
from ..step1_inventory import usable_captures


def _v1_capture(ctx: RunContext, row: dict) -> str:
    from netjepa_prep.v1.features import compute_flow_context, compute_packet_sequence, compute_src_host_stats
    from netjepa_prep.v1.flow_builder import extract_flows
    from netjepa_prep.v1.parser import parse_csv
    from netjepa_prep.v1.rtt import extract_rtt
    from netjepa_prep.v1.convert_vlc_pcap import convert_one

    cid, cls = row['capture_id'], row['capture_class']
    csv = ctx.path('v1_export', 'csv', f'{cid}.csv')
    convert_one(Path(row['path']), csv)
    flows, _ = extract_flows(parse_csv(csv, cls, cls), cls, cls, cid)
    for fl in flows:
        fl['rtt'], fl['rtt_valid'] = extract_rtt(fl['packets'], fl['client_ip'])
    stats = compute_src_host_stats(flows)                # per capture, as v1 does
    recs = []
    for fl in flows:
        seq, mask = compute_packet_sequence(fl['packets'], fl['client_ip'], fl['rtt'], fl['rtt_valid'])
        ctxv = compute_flow_context(fl['packets'], fl['client_ip'], fl['rtt'], fl['rtt_valid'], stats)
        recs.append({'packet_sequence': seq.tolist(), 'padding_mask': mask.tolist(),
                     'flow_context': ctxv.tolist(), 'rtt_valid': bool(fl['rtt_valid']),
                     'source_file': cid, 'capture_class': cls})
    out = ctx.path('v1_export', 'flows', f'{cid}.parquet')
    pd.DataFrame(recs, columns=['packet_sequence', 'padding_mask', 'flow_context', 'rtt_valid',
                                'source_file', 'capture_class']).to_parquet(out, index=False)
    csv.unlink()
    return str(out)


def run(ctx, seed: int = 0, v1_dir: str | None = None) -> None:
    caps = usable_captures(ctx)
    caps = caps[caps['capture_class'] != 'unknown']
    split = json.loads(ctx.resolve('splits.json').read_text())['seeds'][str(seed)]
    files = run_per_capture(_v1_capture, ctx, caps.to_dict('records'))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    classes = sorted(caps['capture_class'].unique())
    df['category_label'] = df['capture_class'].map({c: i for i, c in enumerate(classes)})
    df['app_label'] = df['category_label']
    df['split'] = df['source_file'].map(split)
    out = Path(v1_dir) if v1_dir else ctx.path('v1_export', f'seed{seed}', 'x').parent
    out.mkdir(parents=True, exist_ok=True)
    cols = [c for c in df.columns if c not in ('split', 'capture_class')]
    train = df.loc[df['split'] == 'train', cols].reset_index(drop=True)
    train.to_parquet(out / 'pretrain.parquet')
    train.to_parquet(out / 'downstream_train.parquet')
    for s in ('val', 'test'):
        df.loc[df['split'] == s, cols].reset_index(drop=True).to_parquet(out / f'{s}.parquet')
    (out / 'labels.json').write_text(json.dumps(
        {'traffic_types': classes, 'type2id': {c: i for i, c in enumerate(classes)}}, indent=2))

    n = df['split'].value_counts().to_dict()
    md = f"""# v1 vs v2 on the same captures and split (seed {seed})

v1-format dataset: `{out}`  — flows per split: {n}; classes: {classes}

Both sides label every flow with its capture's class (v1 semantics), so the
only difference is the preprocessing.

## v1 features, v1 model code (unchanged)
Copy `src/netjepa/configs/traffic.yaml`, set `data.processed_dir: {out}` and
`downstream.num_categories: {len(classes)}`, then:

    python -m netjepa.scripts.train_phase1  --config <cfg> --ckpt_dir checkpoints/v1cmp/phase1 --device cuda
    python -m netjepa.scripts.train_phase2b --config <cfg> --init_ckpt checkpoints/v1cmp/phase1/final.pt --ckpt_dir checkpoints/v1cmp/phase2b --device cuda
    python -m netjepa.scripts.train_phase3  --config <cfg> --phase2_ckpt checkpoints/v1cmp/phase2b/final.pt --ckpt_dir checkpoints/v1cmp/phase3 --device cuda
    python -m netjepa.scripts.evaluate      --config <cfg> --checkpoint checkpoints/v1cmp/phase3/final.pt

## v2 features, same architecture
    python -m netjepa.scripts.train_v2 --run-dir {ctx.run_dir} --seed {seed} --label-mode capture \\
        --ckpt-dir checkpoints/v2cmp --device cuda

Also report v2 with its own per-flow labels (`--label-mode flow`): that is the
number v2 is designed for, but it is measured on a different set of flows.
"""
    ctx.report('step8_v1_v2.md').write_text(md)
    ctx.log.info('v1_v2: wrote v1-format dataset to %s (%s). Commands: %s', out, n, ctx.report('step8_v1_v2.md'))
