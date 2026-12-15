# 06: Empirical sanity checks of Net-JEPA plan premises (2026-12-14)

**Data.** I used v1's derived per-flow CSVs: `main-wt/data/traffic_csvs/*.csv`, with 28,892 flows, 111 captures (`source_file`), 8 classes and 3 sources. The source is inferred from the path: `VLC_*` is VLC, `CG_Xbox` is CG, and everything else is 5G.

**Splits.** Every split is grouped by capture:
- **(a) Fixed split.** The given `split` column (`pretrain` = train, 73 captures; `test` = 38 captures).
- **(b) Repeated grouped CV.** `StratifiedGroupKFold`, 3 folds × 3 seeds, grouped by `source_file` and stratified by class. Results are mean ± std over the 9 folds.

**Environment.** The venv at `h2_validation/empirical/.venv` uses system Python 3.9. Python 3.15's venv had no ensurepip, so I didn't use it. pip did have network access. LightGBM installed but cannot load because `libomp` is missing, so all GBDT results use **sklearn `HistGradientBoostingClassifier`** (300 iterations, default settings, untuned).

**Scripts.** All are in `docs/h2_validation/scripts/`:
`load.py`, `feats.py`, `check_pairs.py`, `exp1_dups.py`, `exp23_models.py`, `exp457.py`, `exp5b_global_capid.py`.
To run one, `cd` into that folder and run `.venv/bin/python <script>`. Raw outputs are saved in `exp23_out.txt`, `exp457_out.txt`, `exp1_results.csv` and `exp23_results.json`.

**Fixed-split composition (this matters):**
- All 1,055 5G VoD flows (one Netflix capture) are in **test**; train has 1 flow of 5G VoD.
- Metaverse-VLC has 1 training capture and 2 test captures.
- Video conferencing (VC)-VLC has only 1 test capture.

So the fixed test set partly measures cross-source transfer, and it is harder than an average grouped fold.

---

## 0. Unplanned finding: a packet-doubling / zero-IAT artifact in VLC (`check_pairs.py`)

| source | flows where every packet appears twice (same size and direction, IAT = 0) | mean fraction of IATs == 0 |
|---|---|---|
| 5G (Kaggle Wireshark CSV) | 0.000 | **0.000** |
| CG (Xbox pcap) | 0.000 | 0.056 |
| VLC (pcapng via scapy converter) | **0.270** (VC 0.55, web 0.41) | **0.467** |

In the VLC data, packets often appear in identical back-to-back pairs with IAT = 0.0. Likely causes are capturing on two interfaces or "any", or a bug in `convert_vlc_pcap.py`. 5G flows never have a zero IAT.

Effects:
- A one-line rule, "any IAT == 0 → VLC", separates 5G from VLC with **96.5% accuracy (balanced 0.95; 1.00 on video conferencing)**.
- The artifact also doubles VLC packet counts and halves the effective 30-packet window.

**Check this against the raw pcapng and fix it before any new number is reported.** It belongs next to the plan's "bugs 1–4" and PCAPdroid fidelity items.

## 1. Duplicate-sequence rate (`exp1_dups.py`)

The key is the exact (sizes, directions[, IATs quantised]) sequence, taken over the first 30 packets or all packets (≤64). Results were almost identical for first-30 and all packets; first-30 is shown.

| key | distinct sequences / flows | flows with a twin in the same capture | **fixed: test flows with a twin in train** | of which the same label is in train | of which a conflicting label is in train | **grouped CV: test with a twin in train** | flow-level random 70/30 (v1's old leaky protocol) |
|---|---|---|---|---|---|---|---|
| sizes + dirs (no IAT) | 0.464 | 0.514 | **0.409** | 0.376 | 0.164 | 0.479 ± 0.074 | 0.574 |
| + IAT @1 ms | 0.945 | 0.052 | **0.064** | 0.046 | 0.027 | 0.049 ± 0.016 | 0.059 |
| + IAT @10 µs | 0.999 | 0.002 | 0.000 | 0 | 0 | 0.000 | 0.001 |

Per class, fixed split, with the IAT @1 ms key: audio 0.30, VC 0.28, web 0.10, VoD 0.09, metaverse 0.01, cloud gaming / live / online gaming 0.00. Duplication is **almost entirely in VLC**, the same flows affected by the doubling artifact. The most common sequence appears 98 times, across VoD and audio, so it is a generic handshake-like pattern.

**Within- vs cross-capture duplicates:**
- Under capture-grouped splits, every train–test duplicate is cross-capture by construction.
- Within-capture redundancy is 5.2% of flows with the IAT key and 51% without it.
- Without IAT, about 40% of the "duplicates" have a conflicting label in train. These are short, generic size/direction patterns, not leaked samples.

**Does duplication inflate accuracy?** No. On the fixed split, kNN k=1 scores 0.661 on duplicated test flows and 0.686 on non-duplicated ones; GBDT scores 0.669 vs 0.710. Duplicated flows are *harder*, because they are generic sequences shared across classes.

## 2. kNN baseline (Jerabek/Luxemburk-style, L1 on first-30 sizes/1500, log1p(IAT ms), direction) and 3. GBDT (`exp23_models.py`, `exp457.py`)

Flow stats are 35 per-flow features: size, IAT and direction summaries, the first 10 signed sizes, protocol, RTT and flag counts. Host stats are `n_dst_ips`, `n_dst_ports`, `n_src_ports` and `conn_per_sec`.

| model | fixed acc | fixed macro-F1 | CV acc | CV macro-F1 |
|---|---|---|---|---|
| **v1 (aligned JEPA + SupCon, reported)** | **0.807** | **0.729** | n/a | n/a |
| kNN k=1 (S, logIAT, D) | 0.684 | 0.626 | 0.756 ± 0.110 | 0.669 ± 0.077 |
| kNN k=5 (S, logIAT, D) | 0.670 | 0.600 | 0.730 ± 0.114 | 0.633 ± 0.078 |
| kNN k=1 signed sizes only | 0.637 | 0.601 | 0.694 ± 0.125 | 0.606 ± 0.085 |
| kNN k=5 signed sizes only | 0.641 | 0.599 | 0.683 ± 0.127 | 0.593 ± 0.087 |
| **GBDT flow stats, no host** | 0.707 | **0.668** | **0.801 ± 0.098** | **0.738 ± 0.082** |
| GBDT flow stats, no host, regularised* | **0.729** | 0.668 | 0.801 ± 0.097 | 0.736 ± 0.082 |
| GBDT flow stats + host | 0.527 | 0.486 | 0.735 ± 0.088 | 0.686 ± 0.077 |
| GBDT flow stats + host, regularised* | 0.691 | 0.601 | 0.744 ± 0.096 | 0.694 ± 0.093 |
| GBDT host stats only | 0.539 | 0.462 | 0.735 ± 0.094 | 0.628 ± 0.074 |

\* Regularised means `min_samples_leaf=300`, `max_depth=4`, `l2=1`. Using log-transformed host stats gives the same result.

**Host-context effect (experiment 3).** Adding host stats *lowers* accuracy:
- Fixed split, default GBDT: −0.18 accuracy and −0.18 macro-F1.
- Fixed split, regularised GBDT: −0.04 accuracy and −0.07 macro-F1.
- Grouped CV: −0.06 accuracy and −0.05 macro-F1.

## 6. Per-class F1, shared vs single-source classes

| class (source) | v1 fixed | kNN k=1 fixed | GBDT no-host fixed | GBDT no-host CV | GBDT +host CV |
|---|---|---|---|---|---|
| audio_streaming (VLC only) | | 0.70 | 0.64 | 0.80 ± 0.12 | 0.51 ± 0.31 |
| live_streaming (5G only) | | 0.80 | 0.62 | 0.83 ± 0.18 | 0.88 ± 0.15 |
| online_gaming (5G only) | 0.974 | 0.87 | 0.95 | 0.92 ± 0.04 | 0.80 ± 0.19 |
| web_browsing (VLC only) | | 0.65 | 0.85 | 0.71 ± 0.06 | 0.77 ± 0.16 |
| cloud_gaming (5G + CG) | | 0.64 | 0.88 | 0.87 ± 0.03 | 0.80 ± 0.16 |
| metaverse (5G + VLC) | | 0.81 | 0.73 | 0.80 ± 0.24 | 0.77 ± 0.12 |
| video_conferencing (5G + VLC) | **0.195** | 0.37 | 0.41 | 0.47 ± 0.13 | 0.42 ± 0.21 |
| video_on_demand (5G + VLC) | **0.284** | 0.18 | 0.25 | 0.49 ± 0.21 | 0.58 ± 0.27 |
| **mean, shared classes** | | 0.50 | 0.57 | **0.66** | 0.64 |
| **mean, single-source classes** | | 0.75 | 0.77 | **0.82** | 0.74 |

(Only the v1 per-class numbers quoted in the brief and plan are shown.)

- Shared classes score 0.15–0.25 F1 lower than single-source classes for every model.
- VoD and VC are the hard classes for every method, not just v1.
- Both simple baselines beat v1 on VC (0.37–0.47 vs 0.195).

## 4. Source probe: predict 5G / VLC / CG from per-flow features (capture-grouped 3×3 CV, stratified by source)

| features | all 8 classes: acc / balanced acc | 4 shared classes: acc / balanced acc |
|---|---|---|
| (majority baseline) | 0.644 | 0.682 |
| flow stats, no host | **0.995 / 0.946** | **0.990 / 0.968** |
| flow stats without any IAT/RTT features | 0.991 / 0.943 | 0.969 / 0.955 |
| first-30 sequence matrix | 0.992 / 0.902 | 0.980 / 0.948 |
| flow stats + host | 0.992 / 0.884 | 0.835 / 0.852 |
| host only | 0.804 / 0.668 | 0.723 / 0.714 |
| rule "any IAT == 0 → VLC" (5G vs VLC only) | 0.965 / 0.950 | n/a |

Within each shared class, from flow stats (balanced accuracy):

| class | sources compared | balanced acc |
|---|---|---|
| metaverse | 5G vs VLC | 0.999 |
| cloud_gaming | 5G vs CG | 0.984 |
| video_conferencing | 5G vs VLC | 0.995 (0.84 without IAT features) |
| video_on_demand | 5G vs VLC | 0.86 ± 0.20 |

## 5. Is host context a capture fingerprint?

| class | captures | distinct host tuples | tuples found in only 1 capture | flows whose tuple identifies their capture | capture-ID probe, host only† | capture-ID probe, flow stats† | majority |
|---|---|---|---|---|---|---|---|
| audio | 6 | 9 | 9/9 | 1.000 | 1.000 | 0.473 | 0.241 |
| cloud_gaming | 24 | 61 | 61/61 | 0.999 | 0.951 | 0.284 | 0.170 |
| live | 10 | 12 | 12/12 | 1.000 | 1.000 | 0.601 | 0.251 |
| metaverse | 14 | 23 | 23/23 | 1.000 | 0.999 | 0.126 | 0.191 |
| online_gaming | 18 | 31 | 30/31 | 0.999 | 0.997 | 0.205 | 0.129 |
| VC | 12 | 18 | 18/18 | 1.000 | 0.989 | 0.547 | 0.280 |
| VoD | 13 | 17 | 17/17 | 1.000 | 0.999 | 0.679 | 0.321 |
| web | 14 | 23 | 23/23 | 1.000 | 0.999 | 0.552 | 0.259 |

† Flow-level 50/50 split within each class, so the probe has seen every capture during training.

Across the whole dataset there are 191 distinct host tuples for 111 captures, and only 4 tuples occur in more than one capture.
- **Global capture-ID test (all captures together):** 1-NN on log host stats identifies the capture among 110 captures with **0.998** accuracy (majority 0.069). An HGB probe got only 0.103 here; I attribute that to the 110-class HGB failing to train, so I don't use it.
- **Class signal at the capture level:** leave-one-capture-out 1-NN on each capture's median host stats predicts the *class* of an unseen capture **0.739** of the time (majority 0.216). By class: web 0.36, VC 0.58, VoD 0.69, metaverse 0.93.

## 7. Leave-one-source-out on shared classes

Chance is about 0.33 for 3 classes and 0.25 for 4.

| setting | kNN k=1 acc / macro-F1 | GBDT no host | GBDT no host, no IAT/RTT | GBDT + host |
|---|---|---|---|---|
| 3 classes (metaverse/VC/VoD), train VLC → test 5G | 0.320 / 0.282 | 0.326 / 0.228 | 0.232 / 0.183 | 0.992 / 0.700‡ |
| 3 classes, train 5G → test VLC | 0.301 / 0.233 | 0.462 / 0.343 | 0.336 / 0.248 | 0.357 / 0.179 |
| 4 classes, train VLC+CG → test 5G | 0.122 / 0.160 | 0.046 / 0.035 | 0.061 / 0.148 | 0.039 / 0.019 |
| 4 classes, train 5G → test VLC+CG | 0.276 / 0.187 | 0.316 / 0.189 | 0.298 / 0.191 | 0.374 / 0.258 |
| reference: same 3 classes, pooled sources, grouped CV | | 0.856 ± 0.087 / 0.693 ± 0.109 | | |

‡ Fluke: the 5G test set is 89% one metaverse app (Zepeto). Its host stats happen to fall in the region of the 3 VLC metaverse training captures, and VC F1 is 0.14. The reverse direction, 5G → VLC, gets 0.357 / 0.179. This is not evidence of host transfer.

VC F1 is about 0.00–0.15 in every LOSO run.

---

## What this implies for the plan's premises

**(a) Are simple baselines already near or above v1?**
- **On the fixed split, no.** v1 (0.807 / 0.729) beats the best simple baseline (GBDT on per-flow stats: 0.707–0.729 / 0.668) by about 8–10 accuracy points and +0.06 macro-F1. It also beats kNN (0.684 / 0.626) by more. kNN on raw sizes/IATs/directions is the weakest baseline here. Unlike in Jerabek et al., it is not on par with learned models, partly because duplication is low once IAT is included (see b).
- **Caveat 1: the fixed split is unusually hard.** Under grouped CV the same GBDT reaches 0.801 ± 0.098 / 0.738 ± 0.082, about the level of v1's fixed-split figure. v1 has never been run under grouped CV.
- **Caveat 2: fold-to-fold spread is large.** The std is about 0.10 accuracy, so a single split cannot rank models.
- **Caveat 3: baselines beat v1 on some classes.** Baselines beat v1 on video conferencing (0.37–0.47 vs 0.195) and roughly match it on VoD.
- **Recommendation:** v1 and Net-JEPA must be re-run on the same repeated grouped folds, with GBDT-on-flow-stats as the bar to beat. That GBDT is a stronger bar than kNN here. The plan's "kNN in every table" is necessary but not sufficient: add GBDT.

**(b) Is duplication inflating results?**
- **Barely, under capture-grouped splits.**
- With IAT in the key, only about 5–6% of test flows have an exact twin in train. That is almost all VLC, largely caused by the packet-doubling artifact.
- Duplicated test flows are classified *worse*, not better.
- Without IAT, about 40–48% of test flows share a size/direction sequence with train, but about 40% of those have conflicting labels. These are generic short patterns, not leakage.
- The "over 50% redundant" warning from the literature does not carry over to this dataset under grouped splits. Still report the duplicate rate as the plan says.
- The bigger hygiene issue is the **VLC zero-IAT / packet-doubling artifact (section 0)**. Add it to the week-0 bug list.

**(c) Does host context help at the capture level, and is it a capture fingerprint?**
- **It is a near-perfect capture fingerprint.** 187 of 191 host tuples are unique to one capture, and 1-NN identifies the capture from host stats with 0.998 accuracy among 110 captures. Host stats are capture constants, so the effective sample size for "context" is the number of captures (about 77 in a training fold), not 29k flows.
- **It still carries real class information.** An unseen capture's class is predicted 0.74 of the time from its host stats alone (majority 0.22), and a host-only GBDT reaches 0.735 CV accuracy.
- **But adding it to per-flow features hurts every time.** The drops are −0.06 accuracy in CV, −0.18 on the fixed split, and −0.04 even with heavy regularisation. GBDT latches onto the per-capture constants, memorises the training captures and generalises worse.
- **This is direct evidence for the plan's core worry.** Host context as currently computed (whole-capture aggregates, including the flow itself and future flows) acts as a shortcut, not a complementary signal.
- **This conflicts with v1's own ablation.** v1 reported per-capture host stats beating global host stats (0.807 vs 0.709). In that model host stats enter a learned embedding, not a GBDT. Re-check that ablation under grouped CV before treating "host context helps" (C1) as a premise.
- **What C1 needs.** C1 can only be supported with the controls the plan already lists: past-only windows, synthetic mixtures with purity bins, and a shuffled-context control. Today, under capture-level splits, the data say host context does not help. Be ready for a negative C1, which the Caveats already allow for.

**(d) How strong is the source confound?**
- **Overwhelming.** The source is predictable from a single flow's statistics with 0.99 accuracy (balanced 0.95). Restricted to the 4 shared classes it is 0.99 / 0.97, and within individual shared classes it is 0.98–1.00, except VoD at 0.86.
- **It is not just the IAT artifact.** With all IAT/RTT features removed, the probe still scores 0.97 / 0.955.
- **Cross-source transfer is essentially absent.** Leave-one-source-out on shared classes falls to chance or below: 0.05–0.46 accuracy and 0.02–0.34 macro-F1, against 0.86 in-source. Video conferencing does not transfer at all.
- **Consequences:**
  - Within-dataset "shared-class" results are mostly within-source results.
  - Experiment E2 (leave-one-source-out) will almost certainly show near-chance numbers for any metadata-only model, including Net-JEPA, unless the pipeline differences are fixed.
  - Pipeline differences to fix: 5G Wireshark-CSV export (no zero IATs, unknown link type / PCAPdroid) vs scapy-converted pcapng with doubled packets.
- **Consequences for the paper:**
  - The confound must be stated up front as a limitation.
  - Single-source per-class F1 (online gaming 0.92–0.97) should be treated as an upper bound, as the plan already says.
  - The "label-free adaptation" (C3/C4) story has a concrete and very hard target here: VLC↔5G.

## Limitations
- **Inputs:** these are v1-derived features: at most 64 packets per flow, at least 5 packets, plus v1's flow assembly. Any v1 parsing bug, including the doubling, is inherited.
- **5G source:** it comes from Kaggle Wireshark CSV exports, not pcaps. Timestamp resolution and capture mode are unknown, and its IAT/size semantics may differ from the pcap-derived VLC/CG data. That alone could cause part of the source separability.
- **Grouping:** CV groups by *capture*, not by *app*. The same app, for example Zepeto with 10 captures, appears in train and test, so these results are optimistic relative to unseen-app generalisation.
- **Small classes:** some sub-populations are tiny. 5G VoD is one Netflix capture plus one 1-flow YouTube capture, and 5G VC has 69 flows. Per-class numbers for them are noisy.
- **Folds and statistics:** I used 3×3 folds, not the plan's 5×3, and report std rather than capture-bootstrap CIs or Nadeau–Bengio tests.
- **Models:** GBDT is sklearn HistGB with untuned defaults (LightGBM could not load). kNN uses one fixed feature scaling.
- **No v1 re-run:** I did not re-run v1 on the grouped folds, so the CV rows cannot be compared head-to-head with v1.
- **Host-stat semantics:** host stats here are whole-capture aggregates. The plan's host-context JEPA uses past-60 s windows, which may behave differently, but are equally capture-specific on single-app captures.
