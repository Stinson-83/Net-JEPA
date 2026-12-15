# Net-JEPA — working rules

Project: metadata-only encrypted-traffic app classification with host context ("Net-JEPA"; the
model is called Net-JEPA everywhere, not by the plan's old name). Plan: `docs/NET_JEPA_PLAN.md`. Validation: `docs/h2_validation/`
(`README.md` + reports 01–07, scripts in `scripts/`). **Where the validation and the plan
disagree, the validation wins.** Work follows the validation's "Revised order of work", one
stage at a time, stopping for review at the end of each stage.

## Rules (apply to every change)

1. **Model inputs never include** IPs, ports, SNI, DNS names, payload bytes, TTL,
   retransmission or handshake timing, `P_valid`, time since capture start, or any
   capture / source ID. Labels may use SNI / DNS; features may not.
2. **Splits are by capture only:** 3 folds, groups = capture / web site / game, stratified by
   app × source. No capture appears in more than one split. Folds are generated once in
   Stage 0, saved under `data/folds/` with a hash, then frozen.
3. **Every results table** includes GBDT and kNN baselines on the same folds, plus a source
   probe and a capture probe on the representation being evaluated.
4. **Never edit the evaluation harness, the frozen folds or `tests/guards/`** to make something
   pass. `tests/guards/` is read-only after it is written. If a guard test fails, stop and
   report it.
5. **Keep 5G (PCAPdroid VPN-mode) captures in separate tables** from network-level sources
   until the fidelity fix passes its acceptance test (Stage 0a).
6. **At most 3 pre-registered primary comparisons**, Holm-corrected; equivalence tests for null
   results. Everything else is labelled exploratory.
7. **Every reported number** states the command, commit hash and fold seeds that produced it,
   and is logged in `docs/results_log.md`.
8. **Commit small**, with clear messages, on branch `H2-JEPA` only. Never merge into or push
   to `main`.

## Working practice

- Plan briefly before each sub-step; prefer small, tested changes.
- If the plan or validation looks wrong once real data is seen, say so with evidence instead of
  working around it silently.
- If a step is blocked (missing files, account-gated download, ambiguous label), note it and
  move on rather than guessing.
- Raw captures live in `data/raw/` and run outputs in `data/processed_v2/` (both git-ignored).
  Never commit raw data.

## Known rule-1 violations in the inherited v2 code (to be removed, not relied on)

- Step 6 `X` has `is_retx` and `is_ooo` (retransmission / reordering) and its first gap is the
  handshake gap; `S` has a retransmission share and, with `handshake_rtt: true`, a handshake RTT.
- Step 6 `P_valid` encodes time since capture start; the adapter feeds it to the model.
- The adapter feeds raw S / H / B / P into the online view (leak into pretraining).

## Code boundaries

- The validation scripts under `docs/h2_validation/scripts/` (and Stage scripts under `scripts/`)
  are analysis tools: nothing in `src/` may import them.
