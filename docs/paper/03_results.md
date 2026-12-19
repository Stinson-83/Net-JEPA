# 3. Results: GBDT vs self-supervised encoders (draft)

**Primary table (VLC, network level, frozen folds, 3 model seeds).** Macro-F1 over the three
primary classes [S2.4], [S2.12], [S3.2], [S3.3]:

| Method | kNN read-out | Fine-tune |
|---|---|---|
| GBDT (per-flow statistics) | 0.825 | – |
| kNN (raw first 32 packets) | 0.756 | – |
| Net-JEPA (fixed) | 0.772 | 0.854 |
| MAE | 0.790 | 0.894 |
| Contrastive | 0.814 | 0.885 |
| Random init | 0.811 | 0.826 |
| Net-JEPA v1 without P (longer recipe, supervised phase) | 0.870 | – |

v1 without P is not an equal-compute row. Confidence intervals are wide: GBDT [0.704, 0.932],
Net-JEPA kNN [0.634, 0.894] [S2.4], [S3.2].

**Pre-registered outcomes.**
- **P1 (learned context vs none): not run.** After the C1 gate (§4) the oracle ceiling of 7 points
  fell below the MDE, Host-JEPA moved to secondary, and P1 was expected inconclusive (change log
  2026-12-18). In the Holm family it was treated as having the largest p-value.
- **P2 (Net-JEPA kNN − GBDT): inconclusive.** −0.053 [−0.203, +0.016], Holm p 0.672 [S3.6].
  Robustness check: −0.033 [−0.286, +0.221], p 0.786 [S4.1].
- **P3 (pretrain + fine-tune − from scratch): equivalent within ±5 points on the frozen folds**,
  +0.028 [+0.000, +0.051], 90% CI [+0.005, +0.047], Holm p 0.148 [S3.7]. **Not supported by the
  robustness check:** +0.012 [−0.081, +0.105], p 0.779 [S4.1], whose CI exceeds the margin.

**Second source (Purdue VCA, exploratory, 4 apps).** GBDT 0.997, kNN 0.967, learned methods
0.959–0.991 [S4.2], every one below GBDT by 0.6–3.8 points with bootstrap CIs excluding 0 [S4.10]. The per-group difference SD is small
(MDE under half a point) [S4.3], but the task is at ceiling, so it cannot separate methods by much.

**Exploratory arms (validation pools only, 619 flows in 14 groups; CIs span about 0.36–0.96).**
Giving every encoder v1's read-out does not lift any of them [S4.7]; Net-JEPA does not improve from
3k to 30k steps and the regulariser weight is flat [S4.8]; pretraining on Purdue or Purdue +
CESNET-QUIC22 gives no consistent gain [S4.9]. None of these differences is distinguishable from
noise.

**Reading.** On this data a GBDT on per-flow statistics is not beaten by any self-supervised encoder
of the same architecture, and pretraining is not shown to help. The comparisons are underpowered;
the honest statement is "no detectable advantage", not "no advantage".
