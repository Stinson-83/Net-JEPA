# Stage 4 round (2026-12-18 – 19)

Branch `H2-JEPA`. Pre-registered P1–P3 and the frozen folds unchanged. Raw outputs: `robustness.txt`,
`purdue_tables.txt`, `explore.txt` in this folder; every number is logged in `docs/results_log.md` (S4.1–S4.9).

## 1. Robustness check (pre-registered): repeated grouped 3-fold CV, 5 split seeds, Nadeau–Bengio

- Folds: `scripts/stage4/make_robust_folds.py` (same `make_folds` as the frozen folds; split seed 0 reproduces
  the frozen folds exactly, asserted). Split seeds 1–4: `scripts/stage4/run_robust_gpu.sh` at `9633f874`
  (Net-JEPA and random init, model seed 0; A40). Split seed 0 reuses the Stage 3 runs (seed 0). GBDT local.
- Test: `scripts/stage4/robust_nb.py`, corrected variance (1/15 + n_test/n_train)·s², df 14; mean n_test/n_train 0.694.

| Test | Frozen-fold bootstrap (Stage 3) | Nadeau–Bengio, 5 split seeds |
|---|---|---|
| P2: Net-JEPA kNN − GBDT | −0.053 [−0.203, +0.016], Holm p 0.672 | −0.033 [−0.286, +0.221], p 0.786 |
| P3: Net-JEPA fine-tune − random fine-tune | +0.028 [+0.000, +0.051], equivalent within ±5 | +0.012 [−0.081, +0.105], p 0.779 |

Both agree in sign with the frozen-fold results. With training-set variance counted the intervals are about 3×
wider; P3's equivalence (±5 points) is **not** supported by the robustness check (its CI exceeds ±5). The
frozen-fold bootstrap ignores training-set variance, as recorded in the preregistration.

## 2. D — Purdue VCA (exploratory, not pooled)

Run `data/processed_v2/purdue4_s4` (4 classes Webex / Meet / Teams / Zoom, labels from each VCA's own address
list, other-VCA matches → uncertain); folds `scripts/stage4/make_purdue_folds.py` (capture-grouped SGKF(3),
stratified app × scenario, sha e545c5a3); availability `no_flags_payload` for every model and both sources
(TCP flags masked; TLS/QUIC merged into TCP/UDP because Purdue has no payload). Runs:
`scripts/stage4/run_purdue_gpu.sh` at `ccc049d1`, seeds 0–2. Tables: `scripts/stage4/purdue_tables.py`.

- **Within-Purdue:** GBDT 0.997, kNN 0.967; learned methods 0.959–0.991 (best contrastive fine-tune 0.991,
  Net-JEPA kNN 0.962 / fine-tune 0.983). Every learned row is significantly below GBDT (−0.6 to −3.8 points).
- **Power:** per-group difference SD vs GBDT 0.026–0.071 over 2443 test captures → MDE < 0.5 points. Purdue has
  the power VLC lacks, but it is at ceiling, so it cannot separate methods by much either.
- **Probes:** capture probe 0.11–0.20 (chance 0.033; GBDT stats highest); scenario probe 0.41–0.51.
- **Cross-source Teams (recall of Teams on the other source's Teams flows, seed 0, mean of 3 folds):**

  | Method | Purdue → VLC | VLC → Purdue |
  |---|---|---|
  | GBDT | 0.903 | 0.787 |
  | Net-JEPA kNN | 0.751 | 0.900 |
  | Net-JEPA fine-tune | 0.709 | 0.866 |
  | Net-JEPA v1 without P | 0.913 | 0.911 |

  Source probe VLC Teams vs Purdue Teams (chance 0.5): stats 0.907, raw 0.785, Net-JEPA z 0.867, v1 without P z 0.843.
- **Context check (TCPBackground / UDPBackground):** no context 0.997, stacked GBDT 0.998 (+0.001), oracle 1.000.
  Uninformative: every Purdue capture holds a single VCA, so the oracle is trivial.

## 3. Exploratory, validation pools only (test never read)

Grid pre-declared in `docs/results_log.md` before any run. Runs: `scripts/stage4/run_explore_gpu.sh` at
`ccc049d1` (model seed 0; one run, `scale_jepa_self` fold 2, ran out of GPU memory on the shared card and was
rerun alone with the same command). Tables: `scripts/stage4/explore_tables.py`. No run wrote a test-pool file
(checked: 0 `test_predictions.npz` under `stage4/explore`).

**Caveat first:** the validation pools hold 619 flows in 14 groups, so every 95% CI spans about 0.4–0.95.
None of the differences below is distinguishable from noise; they are descriptive only.

- **3a read-out parity:** the v1 read-out (SupCon fine-tune + α-centering + cosine kNN, v1 phase-2b epochs) does
  not lift the Stage 3 encoders: 0.774–0.802 vs 0.779–0.808 for plain kNN and 0.804–0.892 for the standard
  fine-tune; v1 without P scores 0.831 on the same pools. No sign that v1's lead comes from its read-out; but
  the pools cannot settle it.
- **3b training length:** Net-JEPA kNN 0.804 / 0.759 / 0.764 at 3k / 10k / 30k steps; fine-tune 0.866 / 0.825 /
  0.850. MAE kNN 0.779 / 0.784 / 0.817; fine-tune 0.804 / 0.787 / 0.831. No sign that Net-JEPA is under-trained;
  MAE trends up with steps.
- **3b regulariser at 10k steps:** SIGReg 0.02 / 0.05 / 0.1 / VICReg: kNN 0.764 / 0.759 / 0.765 / 0.746;
  fine-tune 0.842 / 0.825 / 0.858 / 0.842. Flat.
- **3c pretraining source (10k steps, masked features, fine-tuned and evaluated on VLC validation):** Net-JEPA
  kNN 0.771 (VLC) / 0.787 (Purdue) / 0.808 (Purdue + CESNET-QUIC22); fine-tune 0.819 / 0.793 / 0.805. MAE kNN
  0.804 / 0.749 / 0.803; fine-tune 0.771 / 0.856 / 0.820. More unlabelled data gives no consistent gain.
  CESNET: XS, 195,153 train-period flows with ≥ 8 packets, unlabelled; sizes are payload sizes + 28 B as an
  approximation of IP length (`scripts/stage4/cesnet_to_npz.py`).

## Overall

Nothing in this round changes the Stage 3 conclusion: on VLC, Net-JEPA does not beat GBDT and pretraining is
not shown to help; the robustness check widens every interval. Purdue is well powered but at ceiling, and its
context check is trivial. The exploratory arms give no lead worth a confirmatory test on the current data.
