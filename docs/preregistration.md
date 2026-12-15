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

## Change log
- 2026-12-15: registered.
