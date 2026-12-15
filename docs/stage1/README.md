# Stage 1 — honest baselines (2026-12-16)

Run `data/processed_v2/s1_vlc_c94b4861` (Steps 1–7 at `c94b4861`/`0221da85`), frozen folds v2
(sha `9f38a349…`, fold ids 0, 1, 2). Table script at `b3509c6a`. Full output:
`outputs/baselines.txt`; CG / 5G: `outputs/v1format_cg_5g.txt`; per-run v1 results:
`outputs/netjepa_v1/`. Every number is in `docs/results_log.md` (ids S1.*).

Primary set: units with ≥ 30 labelled training flows (conf ≥ medium) in every fold. Excluded by
the floor: VLC|roblox (0/29/29) and VLC|spotify (13/7/15). Primary classes: video_conferencing,
video_on_demand, web_browsing; 1901 test flows in 37 test groups. Background is not a class.

## Network-level table (VLC only, v2 pipeline)

| Method | Macro-F1 [95% CI] | Fold 0 / 1 / 2 | Fold SD | Seed SD | Capture probe (chance .182) | OS probe | Source probe |
|---|---|---|---|---|---|---|---|
| GBDT (S+H, no context) | 0.783 [0.680, 0.872] | 0.710 / 0.752 / 0.870 | 0.083 | 0 (deterministic) | 0.464 | 0.808 | n/a (one source) |
| kNN (L1, first 32 size/dir/gap) | 0.755 [0.630, 0.895] | 0.693 / 0.880 / 0.560 | 0.160 | 0 (deterministic) | 0.381 | 0.647 | n/a |
| Net-JEPA v1 via v2 adapter | 0.845 [0.784, 0.893] | 0.787 / 0.880 / 0.873 | 0.052 | 0.006 | 0.402 | 0.493 | n/a |

Per-class F1 (mean over seeds):

| Method | video_conferencing | video_on_demand | web_browsing |
|---|---|---|---|
| GBDT | 0.981 | 0.939 | 0.429 |
| kNN | 0.931 | 0.910 | 0.424 |
| Net-JEPA v1 | 0.989 | 0.950 | 0.595 |

Paired differences (bootstrap over test groups; descriptive, not the pre-registered tests):
GBDT − kNN +0.028 [−0.079, +0.152]; GBDT − v1 −0.062 [−0.129, +0.002]; kNN − v1 −0.089 [−0.196, +0.014].

Excluded units (exploratory): audio_streaming F1 GBDT .870 / kNN .545 / v1 .802; metaverse .304 / .222 / .293.

## Spread and power

Per-group score = accuracy of the group's flows (n 37 groups).

| | SD |
|---|---|
| per-group score GBDT / kNN / v1 | 0.242 / 0.228 / 0.175 |
| per-group difference GBDT − kNN | 0.181 |
| per-group difference GBDT − v1 | 0.148 |
| per-group difference kNN − v1 | 0.182 |

The power analysis assumed SD 0.10. With the real SDs (0.15–0.18) and S0b2.10's n_eff 34.7, the
minimum detectable effect (80% power) becomes 7.1–8.7 points at α .05 and 8.1–10.0 points at the
Holm worst case, against 4.8 / 5.5 assumed. Nulls at this size will mostly be inconclusive.

## Supplementary tables (v1 CSV format, not the v2 pipeline)

CG and 5G exist only as v1 rows (CG is account-gated; 5G from DataPort), so they cannot go through
the v2 pipeline. Net-JEPA v1 was not run on them.

| Table | GBDT | kNN | Probes |
|---|---|---|---|
| CG + VLC (supplementary) | 0.905 [0.672, 0.937] | 0.734 [0.568, 0.800] | capture .480 / .426 (chance .222) |
| 5G, EXPLORATORY (rule 5) | 0.944 [0.902, 0.967] | 0.883 [0.809, 0.925] | capture .656 / .592 (chance .325); source VLC vs 5G .978 / .932 |

## Notes and deviations

- The v1 model takes host context P (5 features, `P_valid` removed) in its context encoder; GBDT
  and kNN are no-context. The v1 − GBDT gap therefore mixes model and context effects.
- v1 trained on an NVIDIA A40 (torch 2.14.1, CUDA 13.0) with 2 DataLoader workers, because CPU on
  the Mac ran at ~9 min/epoch. Same config (150 + 120 epochs), folds and seeds as the CPU script.
  Results are not bit-identical to a CPU run.
- GBDT and kNN are deterministic, so their seed SD is 0; only the v1 row has seed variance.
- Same-connection name inheritance (Step 5 `inherit_same_connection`) is my labelling choice, not
  one of A1–A9.
- Evaluation set: conf ≥ medium; Background removed from finetune / val / test.
- No guard failed in this stage beyond the two pre-existing masking guards (masking code not
  written yet).
