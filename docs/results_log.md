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


## Labels round 3 and Stage 1 (2026-12-15)

Pipeline run `data/processed_v2/s1_vlc_c94b4861` (Steps 1–7 at `c94b4861`/`0221da85`, frozen folds v2
sha `9f38a349…`). Stage 1 scripts at `b89b704d`. `$P` = `PYTHONPATH=src:scripts/stage0:scripts/stage1:docs/h2_validation/scripts .venv/bin/python`.
Outputs: `docs/stage1/labels_r3/` and `docs/stage1/outputs/`. Primary set = units with ≥30 labelled
training flows in every fold (conf ≥ medium, Background not a class); excluded: VLC|roblox, VLC|spotify.

| Id | Quantity | Value | Command | Seeds / folds |
|---|---|---|---|---|
| S1L.1 | Port-443 name coverage, flows / bytes: own SNI | 0.586 / 0.310 (unchanged by A5) | `$P python scripts/stage0/sni_coverage.py RUN` | none |
| S1L.2 | … SNI incl. same-connection, before → after | 0.586/0.310 → 0.728/0.421 | same | none |
| S1L.3 | … any name, before → after | 0.652/0.681 → 0.799/0.850 | same | none |
| S1L.4 | Step 5 flows: background / uncertain / app | 18438 / 4290 / 1963 | pipeline (`docs/stage1/labels_r3/pipeline.txt`) | seed 0 |
| S1L.5 | Labelled training flows per unit, folds 0/1/2 | netflix 921/434/954, prime 169/135/37, roblox 0/29/29, spotify 13/7/15, teams 46/60/55, web 88/127/59, youtube 57/33/39 | `$P python scripts/stage1/label_counts.py RUN` | frozen folds 0,1,2 |
| S1.1 | VLC network-level macro-F1 [95% CI], GBDT (S+H) | 0.783 [0.680, 0.872]; folds 0.710/0.752/0.870 | `$P python scripts/stage1/baselines.py RUN` | frozen folds 0,1,2; HGB random_state 0; bootstrap 2000, seed 0 |
| S1.2 | … kNN (L1, k 5, first 32 size/dir/gap) | 0.755 [0.630, 0.895]; folds 0.693/0.880/0.560 | same | same |
| S1.3 | Per-class F1 GBDT / kNN (VC, VoD, web) | 0.981/0.939/0.429; 0.931/0.910/0.424 | same | same |
| S1.4 | GBDT − kNN (descriptive) | +0.028 [−0.079, +0.152] | same | same |
| S1.5 | Fold SD of macro-F1 GBDT / kNN | 0.083 / 0.160 | same | same |
| S1.6 | Per-group score SD GBDT / kNN; per-group diff SD (n 37) | 0.242 / 0.228; 0.181 | same | same |
| S1.7 | Capture probe (chance .182) stats / raw; OS probe stats / raw | 0.464 / 0.381; 0.808 / 0.647 | same | same |
| S1.8 | MDE with real diff SD 0.181 (n_eff 34.7 from S0b2.10), α .05 / Holm worst case | 8.7 / 10.0 pts | analytic from `scripts/stage0/power.py` formula | none |
| S1.9 | CG table (supplementary, v1 format) macro-F1 GBDT / kNN | 0.905 [0.672, 0.937] / 0.734 [0.568, 0.800] | `$P python scripts/stage1/v1format.py RUN` | frozen folds; seed 0 |
| S1.10 | 5G table (EXPLORATORY) macro-F1 GBDT / kNN | 0.944 [0.902, 0.967] / 0.883 [0.809, 0.925] | same | same |
| S1.11 | Source probe VLC vs 5G, shared classes, stats / raw | 0.978 / 0.932 | same | SGKF(3), seeds 0,1,2 |
| S1.12 | VLC macro-F1 [95% CI], Net-JEPA v1 via v2 adapter | 0.845 [0.784, 0.893]; folds 0.787/0.880/0.873; seed SD 0.006 | `PYTHONPATH=src:scripts/stage1 .venv/bin/python scripts/stage1/baselines.py RUN` at `b3509c6a`; training `scripts/stage1/run_netjepa_v1_gpu.sh` (A40) | frozen folds 0,1,2; model seeds 0,1,2; bootstrap 2000, seed 0 |
| S1.13 | Per-class F1 v1 (VC, VoD, web) | 0.989 / 0.950 / 0.595 | same | same |
| S1.14 | GBDT − v1; kNN − v1 (descriptive) | −0.062 [−0.129, +0.002]; −0.089 [−0.196, +0.014] | same | same |
| S1.15 | Probes on v1 embedding: capture (chance .182) / OS | 0.402 / 0.493 | same | same |
| S1.16 | Per-group SD v1; per-group diff SD GBDT−v1 / kNN−v1 | 0.175; 0.148 / 0.182 | same | same |
| S1.17 | MDE with real diff SDs 0.148–0.182 (n_eff 34.7), α .05 / Holm worst case | 7.1–8.7 / 8.1–10.0 pts | analytic, `scripts/stage0/power.py` formula | none |

## Stage 2 pre-work round (2026-12-16 – 18)

Run `data/processed_v2/s2_vlc_e7bafeb6` (Steps 5–7 at `e7bafeb6`). Scripts at `9020a5e7`+.
Outputs `docs/stage2/`. Folds v2 sha `9f38a349…`, fold ids 0–2.

| Id | Quantity | Value | Command | Seeds / folds |
|---|---|---|---|---|
| S2.1 | Step 5 flows background / uncertain / app | 18438 / 4259 / 1994 | `cli run --derive-from s1_vlc_c94b4861 --steps 5-7 …` | seed 0 |
| S2.2 | Labelled training flows web, folds 0/1/2 | 88 / 158 / 59 (others unchanged) | `scripts/stage1/label_counts.py RUN` | frozen |
| S2.3 | SNI-named port-443 flows before → after reassembly, TCP / UDP | 5312 → 5312 / 1142 → 1142 | `scripts/stage0/sni_coverage.py RUN s0r2_vlc_8dcef268` | none |
| S2.4 | VLC macro-F1 GBDT / GBDT+P / kNN | 0.825 [0.704, 0.932] / 0.769 [0.659, 0.903] / 0.756 [0.623, 0.880] | `scripts/stage1/baselines.py RUN` | frozen; HGB seed 0–2 (deterministic); bootstrap 2000 seed 0 |
| S2.5 | Group-weighted macro-F1 GBDT / GBDT+P / kNN | 0.850 / 0.798 / 0.772 | same | same |
| S2.6 | GBDT − GBDT+P | +0.056 [+0.015, +0.098] | same | same |
| S2.7 | Capture probe stats / stats+P / raw (chance .167) | 0.454 / 0.537 / 0.356 | same | same |
| S2.8 | C1 mixtures macro-F1 no context / GBDT+P / stacked / oracle | 0.825 / 0.831 / 0.835 / 0.895 | `scripts/stage2/c1_mixtures.py RUN` | mixture seeds 1000k+r; HGB 0 |
| S2.9 | C1 gate: oracle − no context | +7.0 pts [+1.3, +14.5] → C1 kept | same | same |
| S2.10 | Purdue captures converted / skipped | 2455 / 64 | `scripts/stage2/purdue_to_pcap.py ZIP data/raw/purdue` | none |
| S2.11 | Purdue source probe vs VLC (VC), stats / raw | 0.887 ± 0.020 / 0.815 ± 0.009 | `scripts/stage2/purdue_report.py purdue_9020a5e7 RUN` | SGKF(3), seeds 0–2 |
| S2.12 | VLC macro-F1 Net-JEPA v1 / v1 without P | 0.853 [0.782, 0.923] / 0.870 [0.805, 0.933] | `scripts/stage1/baselines.py RUN` at `eefe9acc`; training `run_netjepa_v1_gpu.sh RUN both` at `91691b89` (A40) | frozen 0–2; model seeds 0–2; bootstrap 2000 seed 0 |
| S2.13 | Group-weighted v1 / v1 without P | 0.853 / 0.866 | same | same |
| S2.14 | v1 − v1 without P; GBDT − v1 without P | −0.017 [−0.036, −0.002]; −0.045 [−0.103, +0.007] | same | same |
| S2.15 | Probes v1 / v1 without P: capture (chance .167), OS | 0.377 / 0.361; 0.474 / 0.444 | same | same |
| S2.16 | Per-group diff SD GBDT − v1 without P; v1 − v1 without P | 0.139; 0.061 | same | same |

## Stage 3 round (2026-12-18)

Run `data/processed_v2/s2_vlc_e7bafeb6`. Models: `scripts/stage3/run_stage3_gpu.sh RUN 6` at
`1a3bb761` on the A40 server (CUDA, GPU 3), 5 methods × frozen folds 0–2 × model seeds 0–2.
Tables: `scripts/stage1/baselines.py RUN --table stage3` and `scripts/stage3/prereg_tests.py RUN`
at `63f1a0f5`. Outputs `docs/stage3/`. Folds v2 sha `9f38a349…`.

| Id | Quantity | Value | Command | Seeds / folds |
|---|---|---|---|---|
| S3.1 | C1 gate variants (exploratory): oracle gain, any-class partners / 1 partner | +7.5 [+1.9, +15.4] / +11.4 [+2.5, +21.2] (pre-registered +7.0 reproduced) | `scripts/stage2/c1_mixtures.py RUN --partners any` / `--n-partners 1` at `02d0e883` | mixture seeds 1000k+r |
| S3.2 | Macro-F1 Net-JEPA (fixed) kNN / fine-tune | 0.772 [0.634, 0.894] / 0.854 [0.701, 0.922] | `baselines.py RUN --table stage3` | frozen 0–2; seeds 0–2; bootstrap 2000 seed 0 |
| S3.3 | Macro-F1 MAE kNN / ft; contrastive kNN / ft; random kNN / ft; VICReg-JEPA kNN / ft | 0.790 / 0.894; 0.814 / 0.885; 0.811 / 0.826; 0.786 / 0.876 | same | same |
| S3.4 | Group-weighted Net-JEPA kNN / ft; GBDT; v1 without P | 0.782 / 0.754; 0.850; 0.866 | same | same |
| S3.5 | Capture probe (chance .167) / OS probe, Net-JEPA kNN z | 0.398 / 0.519 | same | same |
| S3.6 | P2 netjepa_knn − gbdt | −0.053 [−0.203, +0.016], p 0.336, Holm p 0.672 → inconclusive | `scripts/stage3/prereg_tests.py RUN` | 10 000 group resamples seed 0 |
| S3.7 | P3 netjepa_ft − random_ft | +0.028 [+0.000, +0.051], 90% CI [+0.005, +0.047], p 0.049, Holm p 0.148 → equivalent within ±5 pts (TOST) | same | same |
| S3.8 | Per-group diff SD vs GBDT: Net-JEPA kNN / ft | 0.225 / 0.354 | `baselines.py RUN --table stage3` | same as S3.2 |

## Stage 4 exploratory grid — PRE-DECLARED 2026-12-18, before any of these runs (validation folds only)

All EXPLORATORY. Every run evaluates on the **validation pool** of frozen VLC folds 0–2
(`--eval-pool val`; the test pool is never read; the trainer refuses cross-eval in these runs).
Model seed 0. Commands: `scripts/stage4/run_explore_gpu.sh` (→ `src/netjepa/scripts/train_flow.py`).
No configuration is selected for, or carried to, the test pool from this grid.

- **3a Read-out parity.** Encoders: Net-JEPA (SIGReg 0.05), MAE, contrastive, random init,
  Net-JEPA-VICReg, each pretrained as in Stage 3 (3000 steps). Read-outs: (i) Stage 3 standard
  (cosine kNN on z; CE fine-tune 30 epochs) and (ii) the v1 read-out (`--readout supcon`: embedding
  head + SupCon τ 0.05, 120 epochs = v1 phase 2b, batch 128 class-balanced, AdamW 3e-4 / 1e-3,
  wd 1e-4, cosine LR; centering α 0.65; cosine kNN k 5). Reference: Net-JEPA v1 without P,
  seed 0, its own `val_predictions.npz`.
- **3b Training length and regulariser.** Steps arm: Net-JEPA (λ 0.05) and MAE at 3 000 / 10 000 /
  30 000 steps (EMA 0.996 → 1 cosine over the run length; LR warm-up 5% + cosine over the run
  length). Regulariser arm at 10 000 steps: λ_SIGReg 0.02 / 0.05 / 0.1 and VICReg (weight 1).
  Read-outs: standard.
- **3c Scale.** Net-JEPA and MAE, 10 000 steps, pretrain source ∈ {VLC fold pretrain pool (same
  masked features), Purdue (all flows with ≥ 8 packets), Purdue + CESNET-QUIC22 XS (first-30-packet
  sequences, unlabelled, random 200 000 flows, seed 0)}; feature availability `no_flags_payload` in
  all three (the external sources have no TCP flags / payload fields); fine-tune and kNN on VLC
  finetune → VLC val. CESNET sizes are converted to IP total length as payload + 28 bytes (IPv4 +
  UDP header; QUIC is UDP) — an approximation, noted with the result.
- Metric: macro-F1 over the primary classes (label floor), pooled over the 3 validation pools,
  with a group bootstrap; group-weighted macro-F1 alongside.

## Stage 4 round (2026-12-18 – 19)

Report `docs/stage4/README.md`; outputs `docs/stage4/{robustness,purdue_tables,explore}.txt`.

- **S4.1 Robustness check (pre-registered)**: `PYTHONPATH=src:scripts/stage1 .venv/bin/python scripts/stage4/robust_nb.py`, commit `7153a887` (runs: split seed 0 = Stage 3 at `1a3bb761`; split seeds 1–4 `scripts/stage4/run_robust_gpu.sh` at `9633f874`); folds `data/processed_v2/robust_folds/folds_seed{0..4}.json` (sha 4a4a5acea499, fb764057230e, 488cbc3e3474, b5d904896004, 8fbc09a598a2), model seed 0. P2 −0.033 [−0.286, +0.221], p 0.786; P3 +0.012 [−0.081, +0.105], p 0.779.
- **S4.2 Purdue within (exploratory)**: `PYTHONPATH=src:scripts/stage1 .venv/bin/python -W ignore scripts/stage4/purdue_tables.py`, commit `bf44f83a` (runs `scripts/stage4/run_purdue_gpu.sh` at `ccc049d1`), run `purdue4_s4`, Purdue folds sha e545c5a3, seeds 0–2, availability no_flags_payload. GBDT 0.997, kNN 0.967, Net-JEPA kNN 0.962 / ft 0.983, MAE 0.973 / 0.989, contrastive 0.977 / 0.991, random 0.969 / 0.980, VICReg 0.959 / 0.986.
- **S4.3 Purdue power**: per-group difference SD vs GBDT 0.026–0.071, 2443 test groups, MDE (80%, α 0.05) 0.001–0.004.
- **S4.4 Purdue probes**: capture 0.106–0.196 (chance 0.033), scenario 0.411–0.508.
- **S4.5 Cross-source Teams**: Purdue→VLC / VLC→Purdue recall: GBDT 0.903 / 0.787; Net-JEPA kNN 0.751 / 0.900; ft 0.709 / 0.866; v1 without P 0.913 / 0.911. Source probe: stats 0.907, raw 0.785, Net-JEPA z 0.867, v1 without P z 0.843.
- **S4.6 Purdue context check**: background scenarios no context 0.997, stacked 0.998, oracle 1.000 (trivial).
- **S4.10 Purdue paired differences vs GBDT** (same command / commit / seeds as S4.2; group bootstrap): learned − GBDT from −0.006 [−0.007, −0.005] (contrastive ft) to −0.038 [−0.041, −0.034] (Net-JEPA-VICReg kNN); Net-JEPA kNN −0.035 [−0.039, −0.032], ft −0.014 [−0.017, −0.012]; kNN (raw) −0.030 [−0.034, −0.027]. Every CI excludes 0.
- **S4.7 EXPLORATORY 3a (validation only)**: `PYTHONPATH=src:scripts/stage1 .venv/bin/python -W ignore scripts/stage4/explore_tables.py`, commit `6840ad58` (runs `scripts/stage4/run_explore_gpu.sh` at `ccc049d1`), frozen folds 0–2 validation pools (619 flows, 14 groups), model seed 0. v1 read-out 0.774–0.802; plain kNN 0.779–0.808; standard ft 0.804–0.892; v1 without P 0.831.
- **S4.8 EXPLORATORY 3b (validation only)**: Net-JEPA kNN 3k/10k/30k 0.804/0.759/0.764, ft 0.866/0.825/0.850; MAE kNN 0.779/0.784/0.817, ft 0.804/0.787/0.831; 10k regulariser SIGReg 0.02/0.05/0.1/VICReg kNN 0.764/0.759/0.765/0.746, ft 0.842/0.825/0.858/0.842.
- **S4.9 EXPLORATORY 3c (validation only)**: pretrain VLC / Purdue / Purdue+CESNET-QUIC22 XS (10k steps, masked): Net-JEPA kNN 0.771/0.787/0.808, ft 0.819/0.793/0.805; MAE kNN 0.804/0.749/0.803, ft 0.771/0.856/0.820. All CIs about [0.36, 0.96].

## Stage 5 cross-source transfer — PRE-DECLARED 2026-12-19, before any of these runs (exploratory)

- **Task:** video_conferencing (VC) vs other, so false positives count. Positive class VC.
  - VLC: VC = the VC app flows (Teams); other = the video_on_demand and web_browsing app flows; audio / metaverse flows are left out.
  - Purdue: VC = every VCA app flow (Webex / Meet / Teams / Zoom); other = the non-VCA (Step 5 `Background`) flows of the TCPBackground / UDPBackground captures; other Purdue background flows are left out.
- **Runs:** derived runs with these binary labels (`scripts/stage5/make_vcbin_runs.py`, Step 7 re-run with the frozen folds unchanged): VLC frozen v2 folds, Purdue folds sha e545c5a3. Training on the source's fold-0 pools (pretrain pool for pretraining, finetune pool for the read-outs, scalers of fold 0). Target = every labelled flow (VC + other) of the target's finetune / val / test pools, i.e. all target captures (the target is never trained on). Feature availability `no_flags_payload` for every model and both sources.
- **Directions:** VLC → Purdue and Purdue → VLC.
- **Methods (model seeds 0, 1, 2):** GBDT (S+H), kNN (L1, raw first 32 size / dir / IAT); Net-JEPA, MAE, contrastive, random init with the Stage 3 recipe (3000 steps, kNN and fine-tune read-outs); Net-JEPA v1 without P (its own recipe: 150 + 120 epochs, SupCon, centering, cosine kNN).
- **Mechanism arms (same budget, 3000 steps):** Net-JEPA and MAE with v1's degradation (`augment_v2.degrade`, v1 config: inter-arrival rescale ×U[0.5, 1.5] with p 0.8, one loss burst of up to 20% of the packets with p 0.5) on the CONTEXT view only. Packets keep their positions; dropped packets are only invisible; targets come from the clean sequence at the same positions. v1 has no separate RTT-shift or per-packet jitter term, so none is added.
- **Metrics:** precision, recall and F1 of VC on the target, and the confusion matrix (counts summed over the 3 seeds). Mean over seeds; 95% CI by bootstrap over target captures (2000 resamples, seed 0, the 3 seeds' predictions pooled). The source's own fold-0 test pool is reported as an in-source reference.
- **Mechanism criterion (fixed now):** "degradation supports transfer" if, in BOTH directions, the degraded arm recovers at least half of the F1 gap between the plain arm and v1 without P (kNN read-out for both), and the bootstrap CI of (degraded − plain) F1 excludes 0. Anything else is reported as not supported.
- Everything here is exploratory; P1–P3 and the frozen folds are not touched.

## Stage 5 cross-source transfer — results (2026-12-19, exploratory)

Command `PYTHONPATH=src:scripts/stage1 .venv/bin/python -W ignore scripts/stage5/transfer_tables.py` (tables at commit `daf0692d`; models trained on the server at `9acb7547` with `scripts/stage5/run_transfer_gpu.sh`); runs `s5_vlc_vcbin`, `s5_purdue_vcbin`; fold 0; model seeds 0–2. Output `docs/stage5/transfer.txt`. Table values are means over seeds; confusion counts are summed over the 3 seeds; CIs by target-capture bootstrap with seeds pooled.

- **S5.1 Base rates**: VC share of the target: Purdue 0.938 (27,078 VC / 1,791 other, 2,447 captures); VLC 0.069 (134 VC / 1,798 other, 45 captures). An all-VC classifier would score F1 0.968 on Purdue and 0.129 on VLC (2b/(1+b), derived from these base rates).
- **S5.2 VLC → Purdue** (F1 [CI]; FPR): GBDT 0.788 [0.783, 0.795], FPR 0.718; kNN 0.807, 0.949; Net-JEPA kNN 0.928 [0.925, 0.931], 0.821; Net-JEPA ft 0.948, 0.734; MAE kNN 0.879, 0.986; MAE ft 0.967, 0.703; contrastive kNN 0.949, 0.617; contrastive ft 0.967, 0.620; random kNN 0.889, 0.669; random ft 0.955, 0.620; v1 without P 0.958 [0.956, 0.961], 0.771. No method has FPR below 0.617; no F1 is clearly above the all-VC 0.968 (best: MAE-degraded ft 0.970 [0.967, 0.972]).
- **S5.3 Purdue → VLC** (F1; FPR): every method 0.123–0.129 with FPR 0.985–1.000 (GBDT 0.129, 1.000; v1 without P 0.129, 1.000; Net-JEPA kNN 0.128, 0.999), except MAE ft 0.170, 0.741; MAE-degraded kNN 0.153, 0.848; MAE-degraded ft 0.304 [0.048, 0.462], 0.435, F1 SD over seeds 0.178. Precision 0.066–0.190 against a base rate of 0.069. In-source F1 0.998–1.000 for every method.
- **S5.4 Stage 4 Teams recall re-read**: the S4.5 recall (v1 without P 0.913 / 0.911) came with FPR 1.000 (Purdue → VLC) and 0.771 (VLC → Purdue) on the same models' binary counterparts; recall alone did not measure transfer.
- **S5.5 Mechanism criterion (pre-declared)**: NOT SUPPORTED for Net-JEPA or MAE. Net-JEPA: degraded − plain −0.004 [−0.005, −0.004] (VLC → Purdue), −0.000 [−0.000, +0.000] (Purdue → VLC). MAE: +0.003 [+0.001, +0.004], recovering 0.03 of the gap to v1 (VLC → Purdue, fails); +0.018 [+0.003, +0.031] (Purdue → VLC, meets, but the plain → v1 gap there is +0.000). Seeds pooled here, so F1 differs slightly from the seed-mean table (MAE-degraded kNN 0.147 pooled vs 0.153 mean).
- **S5.6 Source probes**: Purdue → VLC direction (Purdue VC vs VLC VC, balanced accuracy): GBDT stats 0.873, kNN raw 0.727, learned 0.738–0.809 (v1 without P 0.809). The VLC → Purdue probe values (0.512–0.590) are NOT informative: they compare 55 VLC test flows with thousands of Purdue flows using an unweighted classifier, so they reflect the class imbalance. Found after the run; the probe was not changed.
