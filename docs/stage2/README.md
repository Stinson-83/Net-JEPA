# Stage 2 pre-work round (2026-12-16 – 18)

Run `data/processed_v2/s2_vlc_e7bafeb6` (labels round 4; Steps 5–7 at `e7bafeb6`, derived from
`s1_vlc_c94b4861`), frozen folds v2 (sha `9f38a349…`, fold ids 0–2). Every number is in
`docs/results_log.md` (ids S2.*). Full table output: `baselines.txt`.

## 1. Disentangling host context (four rows + kNN; same folds, v1 model seeds 0–2)

| Method | Macro-F1 [95% CI] | Group-weighted [95% CI] | VC | VoD | web | Capture probe (chance .167) | OS probe |
|---|---|---|---|---|---|---|---|
| GBDT (S+H, no context) | 0.825 [0.704, 0.932] | 0.850 [0.753, 0.910] | 0.981 | 0.944 | 0.550 | 0.454 | 0.786 |
| GBDT + P | 0.769 [0.659, 0.903] | 0.798 [0.702, 0.880] | 0.985 | 0.931 | 0.391 | 0.537 | 0.746 |
| Net-JEPA v1 (S, H, P) | 0.853 [0.782, 0.923] | 0.853 [0.772, 0.903] | 0.987 | 0.946 | 0.626 | 0.377 | 0.474 |
| Net-JEPA v1 without P | 0.870 [0.805, 0.933] | 0.866 [0.787, 0.910] | 0.989 | 0.951 | 0.671 | 0.361 | 0.444 |
| kNN (raw first 32) | 0.756 [0.623, 0.880] | 0.772 [0.668, 0.837] | 0.928 | 0.903 | 0.438 | 0.356 | 0.600 |

Source probe n/a (one source). Paired differences (descriptive, bootstrap over test groups):
- v1 − v1 without P: −0.017 [−0.036, −0.002] (group-weighted −0.014 [−0.041, +0.009]).
- GBDT − GBDT+P: +0.056 [+0.015, +0.098].
- GBDT − v1 without P: −0.045 [−0.103, +0.007] (group-weighted −0.016 [−0.059, +0.027]).
- GBDT − v1: −0.028 [−0.081, +0.026] (group-weighted −0.003 [−0.049, +0.045]).

**Reading:** host features P do not help either model: they cost GBDT 5.6 points and v1 1.7
points, and raise the capture probe on GBDT. The Stage 1 v1 lead is therefore not a context
effect. Without P, v1 is ahead of GBDT by 4.5 points flow-weighted and 1.6 points group-weighted,
both with intervals that include 0, and the gain sits in web (F1 0.55 → 0.67) and audio
(excluded unit). Per-group difference SD: GBDT − v1 without P 0.139; v1 − v1 without P 0.061.

## Interpretation (decided in review, 2026-12-18)
- **P is dropped** as a model input for all primary models: it costs 1.7–5.6 points and raises the
  capture probe. Primary Net-JEPA and the baselines run without P; P1's "context" means learned
  context only (`docs/preregistration.md` change log).
- **C1:** the gate passed on its point estimate (+7.0 points), but the CI lower bound (1.3) is
  below 3 and cheap context recovers about 1 point. The oracle ceiling (7) is below the MDE
  (8–10), so P1 cannot be conclusive on VLC alone. Host-JEPA moves to secondary / exploratory;
  P1 stays registered and is expected to be inconclusive.

## 2. Labels (round 4)
- `domains.draft.yaml`: under web, `www.amazon.es`, `completion.amazon.es`,
  `images-{eu,na}.ssl-images-amazon.com`, `{m,c}.media-amazon.com`. Ads uncertain:
  `*.amazon-adsystem.com`, `aax-*.amazon.es`, `aan.amazon.es`. `m.media-amazon.com` left the
  uncertain list (it moved to web); inside Prime captures it stays uncertain through
  `prior_mismatch` (checked: all 33 such flows uncertain).
- Amazon captures: 0 → 14 (Linux, 40.3 MB) and 0 → 17 (Windows, 2.1 MB) labelled flows.
- Wikipedia rechecked: the site's own names are `*.wikimedia.org`, already matched; the large
  flows (185.15.58.240 / .224) carry no name in the capture; nothing to add.
- Steps 5–7 re-run: app 1963 → 1994 flows. Labelled training flows per fold changed only for
  web fold 1 (127 → 158). The floor result is unchanged (roblox, spotify excluded).
  `labels_r4/label_counts.txt`.
- `sni_coverage.py` fixed (bool casts, no FutureWarning) with a before → after block
  (`labels_r4/sni_coverage.txt`, before = round-2 run `s0r2_vlc_8dcef268`): SNI-named port-443 flows
  TCP 5312 → 5312, UDP 1142 → 1142; share of visible handshakes with SNI 0.985 / 0.9991 both
  times. **The reassembly fix named no extra flow.**

## 3. Per-app counts, group-weighted macro-F1
Full output `baselines.txt` (v1 recall per app: Teams 0.980 / 0.983, Netflix 0.998 / 0.999,
Prime 0.935 / 0.939, YouTube 0.853 / 0.837, web 0.490 / 0.546; with P / without P).

| Method | Macro-F1 [95% CI] | Group-weighted [95% CI] | Capture probe (chance .167) | OS probe |
|---|---|---|---|---|
| GBDT (S+H) | 0.825 [0.704, 0.932] | 0.850 [0.753, 0.910] | 0.454 | 0.786 |
| GBDT + P | 0.769 [0.659, 0.903] | 0.798 [0.702, 0.880] | 0.537 | 0.746 |
| kNN | 0.756 [0.623, 0.880] | 0.772 [0.668, 0.837] | 0.356 | 0.600 |

Per app (test flows, groups, share of class, recall GBDT / GBDT+P / kNN):
video_conferencing = Teams only (134 flows, 6 groups); video_on_demand = Netflix 1245 (82%),
Prime 185 (12%), YouTube 86 (6%); web = 281 web flows (+1 YouTube flow labelled web). Prime recall
under kNN is 0.36 (GBDT 0.97). Adding P lowers web F1 (0.55 → 0.39) and raises the capture probe.

## 4. C1 gate (same-source VLC mixtures). Full output `c1_gate.txt`
Design in `scripts/stage2/c1_mixtures.py` (fixed before results): anchor capture + 1–3 partners of
other classes, same source / OS / split part; one host (client address rewrite); partners start at
a random point of the anchor's span; context = app + uncertain flows, no DNS / Background; P
recomputed with the shared `host_context`; 5 test repetitions, 3 train repetitions; only anchor
flows scored. Max 5-tuple collisions in any mixture: 2.

| Method (mixtures) | Macro-F1 [95% CI] | VC | VoD | web |
|---|---|---|---|---|
| no context | 0.825 [0.704, 0.932] | 0.981 | 0.944 | 0.550 |
| GBDT + P | 0.831 [0.743, 0.898] | 0.965 | 0.946 | 0.582 |
| stacked GBDT (context mean of level-1 probs) | 0.835 [0.741, 0.914] | 0.970 | 0.947 | 0.588 |
| label-set oracle | 0.895 [0.846, 0.945] | 0.985 | 0.965 | 0.735 |

By context purity (macro-F1): no context 0.902/0.758/0.760/0.898 (68 rows); <0.5 0.805/0.813/0.808/0.861;
0.5–0.75 0.839/0.851/0.848/0.901; 0.75–1 0.803/0.812/0.825/0.894; pure 0.752/0.734/0.761/0.830
(order: no context / GBDT+P / stacked / oracle).

**Gate: oracle − no context = +7.0 points (95% CI [+1.3, +14.5]) ≥ 3 → C1 stays a method claim.**
The cheap context models recover about 1 point of it (stacked − no context +1.0 [−3.0, +4.1]).

### Gate robustness (exploratory, same script, 2026-12-18)
`c1_gate_variant_any_1to3.txt`, `c1_gate_variant_other_1.txt`. The default run reproduces the
gate exactly (+7.0). The variant files print the gate line, but only the default is the gate.

| Variant | No context | GBDT+P | Stacked | Oracle | Oracle gain [95% CI] |
|---|---|---|---|---|---|
| pre-registered: other classes, 1–3 partners | 0.825 | 0.831 | 0.835 | 0.895 | +7.0 [+1.3, +14.5] |
| partners of any class (own class allowed), 1–3 | 0.825 | 0.821 | 0.825 | 0.900 | +7.5 [+1.9, +15.4] |
| other classes, 1 partner only | 0.825 | 0.838 | 0.824 | 0.940 | +11.4 [+2.5, +21.2] |

The oracle gain grows when the label set is smaller (one partner: 2 classes), and stays near 7
points when partners may share the anchor's class. The cheap context models stay within ±1.3
points of no context in every variant.

## 5. Purdue VCA (PAM 2026). Full output `purdue/report.txt`. Not pooled into any table.
- Public zip (2.59 GB). 2519 experiments; **2455 converted**, 64 skipped (no client-side receive
  file). Packet CSVs → pcap by `scripts/stage2/purdue_to_pcap.py`: client-side view (uplink before
  the emulator buffer, downlink after it); headers only; **no TCP flags in the source** (ACK only
  written), no payload, so no SNI / DNS (Step 2: 0 SNI, 0 DNS events).
- Captures per VCA: Webex 603, Meet 659, Teams 585, Zoom 608 (scenarios ChangeBandwidth 316,
  ConstantBandwidth 1018, TCPBackground 420, UDPBackground 701). Link type 101 (raw IP) for all.
- Sizes: max IP length 65521 B in one packet of 108,373,043 (source CSV); share > 1500 B is
  9e-9. Otherwise ≤ MTU.
- Labels: from the dataset's `ip_company_map.csv` (company of each anonymised address), UDP with
  payload only. Labelled byte share: Webex 0.74, Meet 0.82, Teams 0.84, Zoom 0.83. Flows on another
  VCA's address list: 82 of 27,160 (byte share ≈ 0).
- **Source probe VLC vs Purdue, video_conferencing** (VLC Teams 6 captures / 134 flows vs 60 random
  Purdue captures, SGKF(3) by capture, seeds 0–2): stats 0.887 ± 0.020, raw 0.815 ± 0.009; Teams
  only: 0.880 ± 0.027 / 0.804 ± 0.010. **Purdue is clearly separable from VLC**, so it is a
  separate-source evaluation set, not poolable as is.
