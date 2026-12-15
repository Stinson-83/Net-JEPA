# Net-JEPA plan: validation summary

Validated 2026-12-14 by seven independent review agents against `docs/NET_JEPA_PLAN.md`.
Full reports: `01_citations.md` … `07_red_team.md`. The scripts and raw outputs they cite are in commit d7da8abd (`docs/h2_validation/scripts/`).

## Verdict: go with changes — but not in the plan's order

The flow-level JEPA is sound once fixed. The host-level JEPA, the evaluation protocol and the
timeline do not work as written, and two data problems must be solved before any model result
means anything. Lead the paper with the anti-shortcut measurement (C1), treat host-JEPA as one
arm of that comparison, and plan for 18–24 weeks rather than 10.

## Findings that change the plan (verified)

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| 1 | **The 5G captures were recorded in PCAPdroid VPN mode.** 53 of 71 non-VLC captures contain packets > 1,600 B, up to 10,022 B (tunnel MTU 10,000); VLC never exceeds 1,506 B. The 18 captures without them are the 5G live-streaming / VoD / conferencing / Roblox ones | checked on `main`'s derived CSVs | downstream sizes are phone-made; packet size alone fingerprints source. Re-segment TCP to one MSS across sources, drop TTL / retransmission / handshake timing; new captures at the Wi-Fi AP |
| 2 | **Source confound is near-total.** Source probe 0.99 accuracy, even on shared classes and without timing features; leave-one-source-out at or below chance | `06_empirical.md` | E2 cannot give a meaningful number until #1 is fixed; state as headline limitation |
| 3 | **The fusion module ignores packets** (`model/fusion.py:22`): attention over a single context key gives the same vector at every position. Same code on `main` | read and confirmed | v1's JEPA prediction loss never trained the packet encoder; the +5 pts came from the alignment (BYOL-style) term. Correct the v1 paper/README wording |
| 4 | **Host stats are a capture fingerprint and hurt under capture splits.** 1-NN on host stats identifies the capture among 110 at 0.998; adding them to GBDT costs 6 pts in grouped CV | `06_empirical.md` | contradicts v1's host-stat ablation; recheck it. v1's 0.807 is not a no-context baseline |
| 5 | **Simple baselines are near v1.** GBDT on per-flow stats: 0.801 acc / 0.738 macro-F1 in grouped 3-fold CV (fold std ≈ 0.10) | `06_empirical.md` | GBDT and kNN in every table; rerun v1 on the same folds |
| 6 | **VLC packet-doubling artefact.** 27 % of VLC flows have every packet twice with zero gap; "any zero gap" identifies VLC at 96.5 % | `06_empirical.md` | probable converter bug; check against raw pcapng |
| 7 | **No labels yet.** `domains.yaml` is empty, so eval pools hold only Background; app names are dropped in Step 1 | `04_code_feasibility.md` | labels and 5G raw pcaps are the critical path |
| 8 | **Masking rule never terminates** for L = 5–7, 9–11 (and L = 64 with 4 spans); flows can have 1–4 packets | `mask_sim.py`, `mask_feasibility.py` | draw n_t = clip(round(U[.25,.40]·L), 1, L−4), split into spans, no rejection |
| 9 | **5 folds × 3 leaves 20 of 22 app units missing from some test fold** | `fold_sim.py` | 3 folds, groups = capture / site / game, stratify app × source; 6 small units in a LOGO table |
| 10 | **Underpowered.** Minimum detectable gain ≈ 3.0–4.6 pts at α = .05, 4.2–6.3 after correcting for 20 comparisons | `power.py` | pre-register ≤ 3 primary comparisons (Holm); equivalence test for nulls |

## Design changes (from `03_ml_design.md`)

- SIGReg on z only (on [z; c] it forces z ⟂ c, which fights the host loss).
- No gradient-reversal head in the SSL phases: capture and source are class-determining here.
- Same-source mixtures only; cross-source mixtures add a new shortcut.
- Freeze the flow encoder during host training; context only from flows with t_obs_j ≤ t_obs_i, features over the observation window.
- Drop τ ("world model") and the H/S/B feature tokens; cross-capture positives only in SupCon.
- c is a learned prior E[z | past]: it must beat mean-of-past-z, nearest-past-z and a context kNN vote to support C2.

## Prior art and citations (from `01_citations.md`, `02_novelty.md`)

- Missing prior art: **NetFlow-JEPA** (NeurIPS 2026, multi-flow JEPA), **GraphIDS** (already two-level masked flow-embedding reconstruction), **NetTTT** (IEEE IoT-J 2026, test-time training for traffic). Claim (iv) is already done; (i)–(ii) are novel only in combination; (iii) is the strongest contribution. Consider renaming (H-JEPA exists).
- Wrong or fabricated: ITC-Net-MingledApp "SSL keys" (not provided; labels come from PCAPdroid IP:port matching, one pcap per app, background removed); Graph-JEPA "86 % identity" (inverted); I-JEPA "over 24 %" (not in paper; use Table 6); the "team presentation" quotes (not in the repo); the SoK does not discuss host context; netFound and Lens rows.

## Revised order of work

1. **Week 0 gates:** re-segmentation fix for 5G; VLC doubling bug; full VLC record + 5G recount → regenerate folds; write `domains.yaml`; ITC go/no-go on one archive per scenario; power analysis.
2. Honest baselines on grouped 3-fold CV: no-context GBDT / kNN, v1 rerun.
3. C1 with cheap context models on same-source mixtures (oracle label-set ceiling, stacked GBDT, supervised set encoder). **No-go for C1 as a method claim if the oracle ceiling gains < 3 pts.**
4. Fixed flow-level JEPA (all bugs incl. fusion, predictor, EMA) vs MAE / contrastive / random init / GBDT.
5. Host-JEPA only after step 3 says go; compare against the non-parametric context baselines.
6. Defer: open set by held-out category, quantification, hierarchical SupCon, adaptation (C4), SIGReg study, nDPI, early decision.
