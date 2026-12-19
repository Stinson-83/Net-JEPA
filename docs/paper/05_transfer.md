# 5. (e) Cross-source transfer (draft)

**Question.** In Stage 4, models trained on one source labelled most of the other source's Teams
flows as video conferencing (v1 without P: 0.913 Purdue → VLC, 0.911 VLC → Purdue) [S4.5]. That
measured recall only. Here we ask whether a model trained on one source can tell video
conferencing (VC) from other traffic on the other source, so false positives count. The design,
including the mechanism criterion, was fixed in the results log before any run (Stage 5
pre-declaration). Everything in this section is exploratory.

**Setup.** Binary task, VC vs other. VLC: VC = Teams app flows; other = video-on-demand and web
flows. Purdue: VC = every VCA app flow; other = the non-VCA flows of the TCPBackground and
UDPBackground captures. Models train on the source's fold-0 pools and are tested on every labelled
flow of the other source. Feature availability is the same for both sources (no TCP flags, no
payload). Three model seeds per method.

**Base rates decide what F1 means here.** VC is 0.938 of the Purdue target and 0.069 of the VLC
target, so a classifier that calls everything VC scores F1 0.968 on Purdue and 0.129 on VLC
[S5.1]. Every F1 below must be read against those two numbers, and against the false-positive rate
(FPR).

| Method | VLC → Purdue F1 | FPR | Purdue → VLC F1 | FPR |
|---|---|---|---|---|
| All-VC (derived) | 0.968 | 1.000 | 0.129 | 1.000 |
| GBDT | 0.788 | 0.718 | 0.129 | 1.000 |
| kNN | 0.807 | 0.949 | 0.123 | 1.000 |
| Net-JEPA, kNN | 0.928 | 0.821 | 0.128 | 0.999 |
| Net-JEPA, fine-tune | 0.948 | 0.734 | 0.128 | 0.991 |
| MAE, fine-tune | 0.967 | 0.703 | 0.170 | 0.741 |
| Contrastive, fine-tune | 0.967 | 0.620 | 0.129 | 0.997 |
| Random init, fine-tune | 0.955 | 0.620 | 0.128 | 0.985 |
| v1 without P | 0.958 | 0.771 | 0.129 | 1.000 |

Values from [S5.2] and [S5.3]; the full table, with precision, recall, CIs, confusion matrices and
the kNN read-outs of every method, is in `docs/stage5/transfer.txt`.

**Findings.**
1. **No method transfers once false positives are counted.** Purdue → VLC, almost every method
   calls nearly every VLC flow VC (FPR 0.985–1.000) and its F1 equals the all-VC 0.129 [S5.3].
   VLC → Purdue, no method has an FPR below 0.617, and no F1 is clearly above the all-VC 0.968
   [S5.2]. In-source F1 is 0.998–1.000 for every method trained on Purdue [S5.3], so the failure
   is a transfer failure, not a training failure.
2. **The Stage 4 cross-source recall did not measure transfer.** v1 without P, the best Stage 4
   row, has FPR 1.000 Purdue → VLC and 0.771 VLC → Purdue on this task [S5.4]. It is not better
   than the other methods here [S5.2, S5.3].
3. **Pretraining is not what separates the rows.** A randomly initialised encoder, fine-tuned,
   is as good as any pretrained one VLC → Purdue (FPR 0.620, the lowest among the fine-tuned
   rows, shared with contrastive) [S5.2].
4. **The one partial exception is unstable.** MAE with v1's degradation, fine-tuned, reaches
   F1 0.304 [0.048, 0.462] Purdue → VLC with FPR 0.435, but its F1 varies with an SD of 0.178
   over three seeds [S5.3].

**Mechanism test: not supported.** Pre-declared criterion: degradation on the context view must
recover at least half of the F1 gap to v1 without P in both directions, with a CI excluding zero.
For Net-JEPA it changes F1 by −0.004 and −0.000; for MAE by +0.003 (recovering 0.03 of the gap)
and +0.018 [S5.5]. Neither meets the criterion in both directions. Since v1 without P itself does
not transfer [S5.4], there was little gap to explain.

**Source probes.** Purdue VC and VLC VC remain easy to tell apart on every representation: 0.873
on GBDT statistics, 0.727 on raw sequences, 0.738–0.809 on the learned embeddings [S5.6]. The
probe values for the other direction are not informative, because of a class-imbalance flaw in
the probe found after the run [S5.6].

**Reading.** Between these two sources, per-flow metadata separates the classes within a source
but not across them. The negatives differ in kind (VLC video-on-demand and web flows vs Purdue
background flows), so a Purdue-trained model never saw anything like VLC's other traffic. We cannot
tell from these data whether the failure comes from that mismatch in negatives, from the source
differences the probes detect, or from both.
