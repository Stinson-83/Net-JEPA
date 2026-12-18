# Pre-registered primary comparisons (CLAUDE.md rule 6)

Registered 2026-12-15, before any Stage 1 model is trained, as revised by the reviewer after
Stage 0. Any change after this date must be recorded below with its date and reason.

## Common protocol (all three)
- **Table:** network-level sources only (VLC + CG). 5G (PCAPdroid VPN mode) is exploratory and kept
  in separate tables until the source probe passes on raw pcaps (rule 5).
- **Folds:** the frozen v2 folds `data/folds/folds.json` (hash in `docs/results_log.md`).
- **Small units:** app units with fewer than 3 groups are not in primary macro-F1; they are
  reported only in the leave-one-group-out table.
- **Metric:** macro-F1 over the classes present, computed per test group.
- **Test:** paired bootstrap over test groups (10 000 resamples), two-sided, with Holm correction
  across P1–P3 (family α = .05).
- **Null results:** a TOST equivalence test with a ±5-point margin.
- **Power, stated up front:** the minimum detectable effect is about 5.5 points (80% power, Holm
  worst case, assumed per-group SD 0.10; see `docs/stage0/`). Most null results will therefore be
  **inconclusive**: neither a difference nor equivalence within ±5 points can be shown. They will be
  reported as inconclusive, not as "no effect".
- **Every table** also reports GBDT and kNN baselines on the same folds, and a source probe and
  capture probe on the evaluated representation (rule 3).

## P1 (claim C1): cheap context helps
The best cheap context model vs the same model with no context, on same-source mixtures.
- **Candidate context models:**
  - stacked GBDT;
  - supervised set encoder.
- **Selection:** the best candidate is chosen on the validation folds only.
- **Label-set oracle ceiling:** reported separately and not part of the test. **If the oracle
  ceiling gains < 3 points over no context, C1 is dropped as a method claim** and P1 is reported as
  exploratory.

## P2 (claim C3): Net-JEPA representation vs the honest baseline
Net-JEPA embedding with a kNN read-out vs GBDT on per-flow statistics, without host features.

## P3 (claim C3): pretraining helps
Net-JEPA pretrain + fine-tune vs the same architecture trained from scratch on the same labels.

## Secondary (not primary, not in the Holm family)
Host-JEPA vs mean-of-past-z / nearest-past-z / context kNN vote.

## Exploratory
Everything else, including all 5G tables, label-efficiency curves, transfer and real-mixed
captures.

## Robustness check (added 2026-12-15, see change log)
Next to the frozen-fold bootstrap, every primary comparison is also run with repeated grouped
3-fold cross-validation over 5 split seeds (StratifiedGroupKFold on the same groups and strata,
seeds 0–4) and tested with the Nadeau–Bengio corrected resampled t-test (k = 3, r = 5,
df = 14). **The frozen-fold bootstrap resamples test groups only, so it ignores the variance
that comes from which captures were in the training set**. The corrected test includes it. Both
are reported. The frozen-fold bootstrap with Holm stays the primary test.

## Label floor (added 2026-12-15, see change log)
An app unit with fewer than **30 labelled flows** (label_group app, confidence ≥ medium) in the
training part of some frozen fold is reported, but excluded from primary macro-F1. On the
round-3 labels (`docs/stage1/labels_r3/label_counts.txt`) this excludes **VLC|roblox** (0 / 29 /
29) and **VLC|spotify** (13 / 7 / 15), so metaverse and audio streaming are not in the primary
network-level table.

## Change log
- 2026-12-15: registered.
- 2026-12-15 (round 3, before any model was trained): **label floor** added. Reason: label scarcity
  found in the per-fold labelled-flow counts.
- 2026-12-15 (round 3, before any model was trained): **robustness check** added (repeated grouped
  3-fold CV over 5 split seeds, Nadeau–Bengio corrected test). Reason: the frozen-fold bootstrap
  ignores training-set variance.
- 2026-12-15 (round 3, before any model was trained):
  - **CG / 5G data:** CG (Kaggle, account needed) and 5G (DataPort) exist here only as v1 per-flow
    rows (first-N sizes, gaps, directions), with no pcaps. So the network-level table is **VLC
    through the v2 pipeline**.
  - **CG is reported in an added table:** GBDT and kNN only, on v1-format features for VLC and CG
    alike. It is not primary, because cloud gaming comes from CG alone, so a source fingerprint
    is enough to score it.
  - **Evaluation set:** flows with label_group app and confidence ≥ medium. Medium is the
    address-range labels; without it Teams and Roblox have no labelled flows. Background flows are
    not a class in the primary table.

- 2026-12-18 (after Stage 1 and the Stage 2 pre-work, before any Stage 3 model was trained):
  - **Host statistics P are dropped as a model input** for every primary model (Net-JEPA and the
    baselines run without P). Reason: in the disentangling table (`docs/stage2/README.md`) P cost
    GBDT 5.6 points and Net-JEPA v1 1.7 points and raised the capture probe.
  - **P1's "context" means learned context only** (e.g. a set encoder over past flow
    embeddings), never the hand-crafted P statistics.
  - **C1 / P1 status:** the pre-registered gate passed on its point estimate (oracle +7.0 points,
    95% CI [+1.3, +14.5]; the lower bound is below 3). The oracle ceiling (7 points) is below the
    MDE (8–10 points), so P1 cannot be conclusive on VLC alone. P1 stays registered and is expected
    to be inconclusive; Host-JEPA moves to secondary / exploratory.
