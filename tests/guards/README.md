# Guard tests — READ-ONLY

These tests encode the project rules in `CLAUDE.md`. Once committed they are **never edited to make
something pass**. If one fails, stop and report it. Changing a guard needs an explicit decision by
the project owner, recorded in the commit message.

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/guards -q`

## Interfaces the guards pin down

The fixed code must provide these (some do not exist yet; those guards fail until they do).

| Guard | Interface |
|---|---|
| `test_no_identifiers.py` | Steps 1–6 on synthetic pcaps (`tests/netjepa_prep/v2/v2_harness.py`); `netjepa_prep.v2.step6_features.feature_schema(cfg)`; `netjepa.datasets.v2.FlowDatasetV2` items |
| `test_split_disjoint.py` | `netjepa_prep.v2.folds.load_folds(path=DEFAULT_FOLDS)` reads `data/folds/folds.json`, checks it against `data/folds/folds.json.sha256` and raises `ValueError` on a mismatch. JSON keys: `captures` (list of capture IDs), `groups` ({capture_id: group_id}), `folds` (list of 3 × {`train`, `val`, `test`}: lists of capture IDs) |
| `test_mask_leak.py` | `netjepa.model.flow_jepa.FlowJEPA(n_features=15)` with `context_latents(x, x_mask, masks)` → `[B, Nv, D]` and `predict(x, x_mask, masks)` → `[B, Nt, D]` |
| `test_view_alignment.py` | `netjepa.datasets.augment_v2.degrade(x, mask, rng, **kw)` → `(x_deg, mask_deg)`; `FlowDatasetV2(..., 'pretrain', augment=True)` items with `X`, `X_mask`, `X_deg`, `X_deg_mask` |
| `test_mask_terminates.py` | `netjepa.training.masking.sample_masks(lengths, rng, max_len=64)` → object with `ctx_idx`, `ctx_valid`, `tgt_idx`, `tgt_valid` (torch tensors `[B, N]`; `*_valid` bool) |
| `test_worker_rng.py` | `FlowDatasetV2(..., 'pretrain', augment=True)` under a `DataLoader` with 2 workers |

Column 2 of `X` is the log inter-arrival time (the only column an augmentation may change).

Notes
- `test_worker_rng.py` builds its own `DataLoader` without a `worker_init_fn`, so the per-worker /
  per-epoch reseeding must live in the dataset itself (e.g. reseed from `torch.initial_seed()` when
  `get_worker_info()` changes), not in the training script.
- `test_no_identifiers.py::test_handshake_timing_never_reaches_features` changes only the SYN→SYN-ACK
  and SYN-ACK→ACK delays; every feature (gaps, durations, rates) must be unchanged.
- The guards were checked against throwaway reference implementations before being frozen: a
  correct sampler / encoder / augmentation / worker seeding passes; an encoder that attends over all
  packets before selecting the visible ones fails `test_mask_leak.py`.
