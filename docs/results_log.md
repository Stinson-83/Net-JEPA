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

## Stage 0b round 2 (2026-12-15)

Final run at commit `8dcef268` (Step 3 quantum 1 µs). The quantum-off run is at `071ac76f`.
Outputs: `docs/stage0/round2/` and `docs/stage0/round2_before_quantum/`. Full VLC record (58 files).

| Id | Quantity | Value | Command | Seeds / folds |
|---|---|---|---|---|
| S0b2.1 | Source probe bal-acc, shared classes, before → after the link-layer fix | 0.998±0.001 → 0.994±0.005 | `$P python scripts/stage0/probe_round2.py data/processed_v2/s0r2_vlc_8dcef268` | SGKF(3) by capture, seeds 0,1,2; HGB random_state 0 |
| S0b2.2 | Min-size probe (`s_min`) bal-acc, before → after | 0.978±0.020 → 0.736±0.111 | same | same |
| S0b2.3 | Zero-gap rule bal-acc: before; at 1e-6 / 1e-5 / 1e-4 / 1e-3 / 1e-2 | 0.961; 0.592 / 0.619 / 0.563 / 0.298 / 0.307 | same | quantum phase seed 0 |
| S0b2.4 | Chosen ts quantum (rule v2; rule v1 would give 1e-4) | 1e-6 s | same | none |
| S0b2.5 | "Any zero gap → VLC", v2 VLC vs 5G, quantum off → 1 µs | 0.677 → 0.689 | `$P python scripts/stage0/vlc_doubling.py RUN` | none |
| S0b2.6 | Step 5 flows: background / uncertain / app | 16880 / 5707 / 2104 | `scripts/stage0/round2_all.sh` (pipeline) | seed 0 (audit sample) |
| S0b2.7 | Own-class byte share per app | netflix .572, prime .472, roblox .292, spotify .423, teams .775, web .179, youtube .751 | `$P python scripts/stage0/label_outcomes.py RUN` | none |
| S0b2.8 | Folds v2 sha256 (small units → LOGO; coverage holds) | 9f38a3490e14c360ec7cf892a1e63426a824e4be90eac9a0415ab7af2d021e14 | `PYTHONPATH=src python scripts/stage0/make_folds_v2.py` | fold seed 0 (first tried), inner seeds 1,2,3 |
| S0b2.9 | logo_small_units.json sha256 (8 units, 26 captures) | 0f949d764fcf9eaff721d505497f5dd1fd6ff1b0066c58613f88a2c655daedc6 | same | none |
| S0b2.10 | MDE, network level, SD .10, α .05 / Holm worst case | 4.8 / 5.5 pts (n_eff 34.7) | `PYTHONPATH=src python scripts/stage0/power.py` | analytic |
| S0b2.11 | MDE, 5G, SD .10, Holm worst case (split captures only) | 6.3 pts (n_eff 26.2) | same | analytic |
| S0b2.12 | Guards | 10 passed, 2 failed (masking code not written yet) | `PYTHONPATH=src python -m pytest tests/guards` | none |

