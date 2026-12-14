# Results log

Every reported number: value, command, commit, fold seeds / random seeds (CLAUDE.md rule 7).
`P=PYTHONPATH=src:scripts/stage0:docs/h2_validation/scripts`; interpreter `.venv/bin/python`.
Raw outputs: `docs/stage0/outputs/` (each starts with its command and commit).

## Stage 0 (2026-12-15, commit `dd766cbe`)

| Id | Quantity | Value | Command | Seeds / folds |
|---|---|---|---|---|
| S0a.1 | Source probe acc / bal-acc, v1 as derived, 4 shared classes | 0.990±0.016 / 0.968±0.049 | `$P python scripts/stage0/source_probe.py` | SGKF(3) by capture, seeds 0,1,2; GBDT random_state 0 |
| S0a.2 | Source probe acc / bal-acc after re-segmentation (**acceptance test: failed**) | 0.990±0.014 / 0.972±0.039 | same | same |
| S0a.3 | Same, sizes at L3 (exploratory) | 0.992±0.009 / 0.970±0.024 | same | same |
| S0a.4 | Same, L3 + header-only packets dropped (exploratory) | 0.986±0.019 / 0.972±0.021 | same | same |
| S0a.5 | Best single feature after re-seg (`s_min`) bal-acc | 0.880 | `$P python scripts/stage0/probe_features.py` | SGKF(3) seed 0 |
| S0b.1 | Raw VLC byte-identical repeat share, per capture (30 files) | 0.24–0.54 | `$P python scripts/stage0/vlc_doubling.py data/processed_v2/s0b_vlc_27f2e0ca` | none (deterministic) |
| S0b.2 | Rule "any zero gap → VLC", v1 VLC vs 5G, bal-acc | 0.950 | same | none |
| S0b.3 | Same, v2 VLC (exact duplicates removed) vs 5G, bal-acc | 0.667 | same | none |
| S0c.1 | Captures / groups (VLC, 5G, CG) | 129 / 103 (58, 66, 5) | `$P python scripts/stage0/recount.py` | none |
| S0d.1 | Named flows covered by draft rules, per app | web 0.34 … roblox 0.96 | `$P python scripts/stage0/draft_rule_counts.py data/processed_v2/s0b_vlc_27f2e0ca` | none |
| S0e.1 | Frozen folds sha256 | cfd7038351c905956638c4d8989e5e59d481a4d24728f4d04912a96d67ca97d1 | `PYTHONPATH=src:scripts/stage0 python scripts/stage0/make_folds.py` (commit `767618c6`) | fold seed 0, inner seeds 1,2,3 |
| S0f.1 | MDE, network-level, SD .10, Holm worst case | 5.5 pts | `PYTHONPATH=src python scripts/stage0/power.py` | analytic |
| S0f.2 | MDE, 5G, SD .10, Holm worst case | 6.4 pts | same | analytic |
| S0g.1 | CESNET-QUIC22 sample: max PPI size / first-exchange p50 | 1472 B / 6 ms | `PYTHONPATH=src python scripts/stage0/ingest_stubs.py` | none |
| S0g.2 | Purdue VCA sample: max frame / first-exchange p50 | 1490 B / 21 ms | same | none |
