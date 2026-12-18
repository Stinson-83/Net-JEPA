# Stage 3 — fixed flow-level Net-JEPA (2026-12-18)

Run `data/processed_v2/s2_vlc_e7bafeb6`, frozen v2 folds 0–2, model seeds 0–2, packets only (X; no
S / H / P / B anywhere). Models trained at `1a3bb761` on the A40 server; tables at `63f1a0f5`.
Full output: `table.txt`, `prereg_tests.txt`. Numbers logged as S3.1–S3.8 in `docs/results_log.md`.

## Setup
- **Masks:** `netjepa.training.masking.sample_masks`: n_t = clip(round(U[.25, .40]·L), 1, L−4),
  1 / 2 / 3 spans for L < 12 / < 32 / ≥ 32, placed without rejection. Both masking guards pass
  (all 12 guards pass; `tests/guards/` untouched).
- **Net-JEPA (`netjepa.model.flow_jepa.FlowJEPA`):** context encoder on the gathered visible
  packets only; EMA target encoder (0.996 → 1, cosine) on the full sequence; targets = LayerNorm of
  target-encoder outputs at the original indices; predictor 64-d, 2 layers; one attention pool →
  z; L_pkt (L1) + L_flow (1 − cos) + 0.05·SIGReg (512 slices). Ablation: VICReg (variance +
  covariance, weight 1) in place of SIGReg.
- **Same-encoder baselines:** MAE (reconstruct standardised target-packet features, MSE),
  contrastive (two independent visible subsets, NT-Xent, τ 0.2), random init (no pretraining).
- **Equal compute:** 3000 AdamW steps, batch 256, lr 3e-4 (5% warm-up, cosine), wd 0.05, on each
  fold's pretrain pool, exact-duplicate sequences removed. All hyperparameters fixed in advance,
  none tuned.
- **Read-outs, the same for every method:** cosine kNN (k 5) on z (finetune → test pool), and
  fine-tune (encoder + pool + linear head, cross-entropy, class-balanced sampling, 30 epochs).
- **Net-JEPA v1 without P** is the Stage 2 run (its own 150 + 120 epoch recipe, SupCon phase 2b):
  not equal compute with the Stage 3 rows.

## Main table (primary classes: video conferencing, video on demand, web; label floor applied)

| Method | Read-out | Macro-F1 [95% CI] | Group-weighted | Web F1 | Capture probe (chance .167) | OS probe |
|---|---|---|---|---|---|---|
| GBDT (S+H) | — | 0.825 [0.704, 0.932] | 0.850 | 0.550 | 0.454 | 0.786 |
| kNN (raw) | — | 0.756 [0.623, 0.880] | 0.772 | 0.438 | 0.356 | 0.600 |
| Net-JEPA v1 without P | kNN | 0.870 [0.805, 0.933] | 0.866 | 0.671 | 0.361 | 0.444 |
| **Net-JEPA (fixed)** | kNN | 0.772 [0.634, 0.894] | 0.782 | 0.484 | 0.398 | 0.519 |
| **Net-JEPA (fixed)** | fine-tune | 0.854 [0.701, 0.922] | 0.754 | 0.720 | 0.409 | 0.455 |
| MAE | kNN | 0.790 [0.670, 0.898] | 0.797 | 0.520 | 0.383 | 0.507 |
| MAE | fine-tune | 0.894 [0.801, 0.929] | 0.817 | 0.776 | 0.368 | 0.469 |
| Contrastive | kNN | 0.814 [0.690, 0.910] | 0.824 | 0.567 | 0.387 | 0.497 |
| Contrastive | fine-tune | 0.885 [0.810, 0.921] | 0.821 | 0.732 | 0.393 | 0.445 |
| Random init | kNN | 0.811 [0.701, 0.899] | 0.796 | 0.555 | 0.411 | 0.514 |
| Random init | fine-tune | 0.826 [0.670, 0.897] | 0.712 | 0.720 | 0.379 | 0.469 |
| Net-JEPA, VICReg (ablation) | kNN | 0.786 [0.662, 0.884] | 0.787 | 0.496 | 0.372 | 0.493 |
| Net-JEPA, VICReg (ablation) | fine-tune | 0.876 [0.795, 0.916] | 0.813 | 0.720 | 0.381 | 0.445 |

Source probe: n/a (one source in this table). Per-class, per-app, fold columns and all paired
differences are in `table.txt`.

## Pre-registered tests (P2, P3)
Paired bootstrap over the 38 test groups (10 000 resamples), Holm across P1–P3 with P1 not yet run
(conservative order: P1 assumed largest p), TOST ±5 points.

| Test | Difference [95% CI] | p | Holm p | Result |
|---|---|---|---|---|
| P2: Net-JEPA kNN − GBDT | −0.053 [−0.203, +0.016] | 0.336 | 0.672 | **inconclusive** |
| P3: Net-JEPA fine-tune − from scratch | +0.028 [+0.000, +0.051] (90% [+0.005, +0.047]) | 0.049 | 0.148 | **equivalent within ±5 points** |

- **P2:** the point estimate favours GBDT by 5 points; neither a difference nor equivalence can be
  shown.
- **P3:** pretraining adds about 3 points over training from scratch; that is not significant
  after Holm, and the 90% interval lies inside ±5 points, so the effect is smaller than 5 points.
- **Not yet run:** the pre-registered robustness check (5 split seeds, Nadeau–Bengio). It needs
  pools for 5 new splits and retraining Net-JEPA and random init on each (about 30 GPU runs).

## What the table says (descriptive)
- **The fixed Net-JEPA is not the best self-supervised method here.** On kNN it is below MAE
  (−1.8), contrastive (−4.1) and even random init (−3.9); on fine-tune it is below MAE (−4.0) and
  contrastive (−3.1). SIGReg and VICReg give about the same kNN result; VICReg is better on
  fine-tune (+2.2; group-weighted +6.0 [+0.8, +11.6]).
- **Random-init kNN is a strong row (0.811).** A transformer that was never trained, read out by
  kNN, nearly matches GBDT, so the pretraining objectives add little to the packet encoding itself
  under this budget.
- **v1 without P remains the best row** (0.870; group-weighted 0.866). It used a longer, supervised
  phase 2b (SupCon), so it is not an equal-compute comparison.
- **Fine-tuning helps web, hurts small groups.** Every fine-tuned row raises web F1 (0.72–0.78 vs
  0.48–0.57 for kNN) but loses on Prime and YouTube recall, which is why the group-weighted score
  falls below the pooled one (Net-JEPA ft 0.854 vs 0.754). Fold 2 is the weak fold for every
  self-supervised row.
- **Probes:** every learned representation has a lower capture probe than GBDT statistics (0.37–0.41
  vs 0.45) and a much lower OS probe (0.44–0.52 vs 0.79), but all stay well above chance (0.167).
- **Spread for power:** per-group difference SD vs GBDT is 0.225 (Net-JEPA kNN) and 0.354
  (fine-tune), larger than the 0.139–0.18 used so far; the MDE for P2 on this design is therefore
  about 11–12 points.

## Choices I made myself (please check)
- 3000 steps per method (≈ 17 GPU-minutes each), λ_SIGReg 0.05, VICReg weight 1, contrastive τ 0.2,
  fine-tune 30 epochs with class-balanced sampling; none tuned.
- z for MAE and random init = mean over packets of the encoder output (they have no trained pool);
  their fine-tune starts from a fresh attention pool.
- Contrastive views are two independent visible subsets from the same mask sampler; no other
  augmentation.
