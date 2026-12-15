# 05 — Evaluation protocol and data feasibility review of NET_JEPA_PLAN.md

Reviewer role: methodologist. Date: 2026-12-14. Scope: plan sections "Evaluation protocol", "Ablation table", "Baselines", "Recommendations", "Caveats"; proposal §4.1 (F18, F26, F27, F28/F39), §4.5 (F19, F30, F36), §4.11; PREPROCESSING_V2.md; v1 results on `main`.

Supporting files (all in `docs/h2_validation/`):
- `fold_sim.py` and `fold_sim_out.txt`: a pure-Python StratifiedGroupKFold simulation (the sklearn greedy algorithm, sample-weighted), 100 random repeats per setting, on the F26 counts.
- `power.py` and `power_out.txt`: minimum detectable effects (MDE) for paired capture-level tests and Nadeau–Bengio tests.
- `web/`: fetched metadata. Mendeley API file lists for ITC-Net-MingledApp, zdtun.c, PCAPdroid CaptureService.java and the TrafficScope dataset_gen.py.

Units used throughout. A *group* is the split unit: a capture, a web site (14 files form 6 sites) or a cloud-gaming game (5 xbox files form 3 games). That gives 102 groups from 111 captures. An *app unit* is app × source: 22 units, for example netflix-VLC and Netflix-5G.

**Verdict.** As written, the evaluation is not valid for its headline claims:
- The fold protocol is wrong for the counts.
- The GRL is mis-specified and removes class information.
- The comparisons are underpowered for the effect sizes C1/C2 will produce.
- Two external dependencies are unverified: PCAPdroid fidelity and ITC-Net-MingledApp usability.

All of these can be fixed. The data supports a smaller paper: grouped 3-fold CV, a hygiene table, same-source synthetic mixtures, and ITC only if it passes a go/no-go gate.

---

## BLOCKERS

### B1. The plan's 5 × 3 StratifiedGroupKFold "by capture" contradicts F36, leaks web sites, and loses most apps from some test folds

**Evidence**
- The plan says "repeated StratifiedGroupKFold by capture (5 folds × 3 repeats)".
- The proposal (F36) chose 3 folds × repeats, with groups being sites for web and games for cloud gaming. It also limits JEPA retraining to 3 × 1.
- The plan reverts on three points:
  - **Fold count:** back to 5.
  - **Grouping:** by file rather than site, so the same web site (wikipedia, bbc, …, 2–3 files each) lands in train and test.
  - **Repeats:** "5-fold × 3-seed" in the compute estimate conflates seeds with split repeats.

Simulation (`fold_sim_out.txt`, 100 repeats each; "units absent" = app units missing from at least one test fold):

| Setting | Test captures per fold | Units absent from some test fold | Notes |
|---|---|---|---|
| k=5, stratified on category (the plan) | 22 (17–28) | **20 of 22** | Even KT_GameBox (10 groups) is missing in 7% of folds. Zoom, xbox and youtube-VLC are missing in about 50%. |
| k=5, stratified on app unit | 22 | **13 of 22** | Confirms F36's 13/22. One fold had **zero VoD** test groups, so per-fold macro-F1 is undefined. |
| k=3, stratified on category | 37 (31–44) | 20 of 22 | Category stratification does not protect apps. |
| k=3, stratified on app unit | 37 (31–45) | **6 of 22** | Only the structurally impossible units remain: MS_Teams-5G and AfreecaTV (2 groups each), and the 1-group Netflix-5G, YouTube-5G, Roblox-5G and Google_Meet-5G. |

Which units break, and why:
- The 6 units with 1–2 groups break under any k.
- With k=5, add netflix-VLC (4), prime (4), Naver_NOW (4), roblox-VLC (3), youtube-VLC (3), Zoom (3) and xbox (3 games).
- In the k=3, app-stratified setting, the 1-group units are also absent from *training* in 39–43% of folds, after one validation group per category is taken. That holds every time their only capture is in the test fold.

**Fix**
- Use 3 folds.
- Groups are captures, web sites and cloud-gaming games.
- Stratify on the **app × source unit**, not the category. sklearn cannot do this together with category-level reporting, so write a small allocator that round-robins each unit's groups over folds after shuffling. `fold_sim.py` contains the greedy version.
- Run R ≥ 5 repeats for cheap models and R ≥ 3 for anything that retrains JEPA. Never use R = 1 (see B3).
- Put the 6 units with 1–2 groups in a separate leave-one-group-out table, never averaged into macro-F1.
- Rerun the allocator after F38 (18 missing VLC files) and after the raw-pcap 5G recount, since both change the counts.
- Remove "by capture" from the plan text.

### B2. GRL on capture and source identity is unconditional, so it removes class information

**Evidence.** Phase 2 uses `0.1·L_GRL(source, capture | c)`.
- **Capture identity:** on single-app captures it determines the class. An adversary that predicts capture ID from c also predicts class, so reversing its gradient pushes class information out of c.
- **Source:** for 4 of 8 categories source = class (F18). For cloud gaming at stage 2, app = source.
- The same applies during the label-free host pretraining, which is where the GRL is placed.

Grouped CV does not help: capture IDs in test folds are new, so the GRL is only a training-set regulariser. Its strength λ = 0.1 would be tuned on 8 validation captures (see M6).

**Fix**
- Make the adversary class-conditional: either a per-class head that predicts capture among same-class captures (CDAN-style conditioning on the label), or a source adversary applied only to flows of the three shared categories (VoD, VC, metaverse).
- In label-free Phase 2, where labels are unavailable, drop the capture GRL entirely and rely on synthetic mixtures. On mixtures, capture identity is no longer nested in the label.
- Split ablation A7 into A7a (no GRL) and A7b (no context dropout).
- If the conditional GRL is not ready by week 6, remove it from paper 1. Probes (measurement) are worth more than GRL (mitigation) here.

### B3. Statistics: comparisons at realistic effect sizes are underpowered, and the multiple-comparison family is unbounded

**Evidence** (`power_out.txt`)
- **Pooled out-of-fold, paired capture-cluster bootstrap.**
  - With 102 groups under macro weighting, the effective n is 84.6. On the shared categories only it is 57.7.
  - With a per-group paired-difference SD of 0.10–0.15 (plausible; v1 per-class F1 ranged 0.20–0.97 and per-capture accuracy varies far more):
    - At α = 0.05 the 80%-power MDE is **3.0–4.6 points** overall and 3.7–5.5 points on the shared classes.
    - With Bonferroni over 20 comparisons it is **4.2–6.3 points** (overall) and 5.1–7.6 points (shared).
  - A +2-point context gain is undetectable, and +5 is borderline.
- **Nadeau–Bengio corrected t-test.** Variance factor is (1/J + n_test/n_train), with n_test/n_train = 1/(k−1).
  - JEPA at 3 × 1 (F36's compute budget) has J = 3 and df = 2, giving an MDE of about **10–25 points** for a fold-level SD of 0.02–0.05. The test is useless.
  - 3 × 5 gives 4.5–11 points. 5 × 3 gives 3.4–8.5 points.
- **Comparison count.** There are 13 ablation rows plus 7 baselines, so 19 contrasts against A0. Across E1/E2/E3 (×3 purity bins)/E4/E5/E6 (×3 budgets) and stage-1/stage-2 metrics, that is well over 100 tests.
- **v1 evidence of noise.** With a fixed split, the random-init baseline varied by 0.713–0.788 across three seeds. Training variance alone (seed SD 0.038) is about the size of the effect being sought.
- **Bootstrap scope.** A bootstrap over captures conditions on the trained models. It ignores training variance unless repeats with re-pretraining are pooled.

**Fix**
- **Primary family.** Pre-register at most 3 primary contrasts, with Holm correction:
  - H1: A0 vs the same model without context, on same-source synthetic mixtures with low purity.
  - H2: host-JEPA context vs hand-crafted P / supervised context (A5 / A8) on the same mixtures.
  - H3: A0 vs kNN-L1 on E1, shared categories.
- **Everything else** is descriptive: effect plus 95% CI, no p-values.
- **Main test.** Use a paired, class-stratified cluster bootstrap over groups on pooled out-of-fold predictions. Average each group's predictions over R ≥ 3 repeats, with JEPA retrained per repeat, so that training variance enters.
- **Nadeau–Bengio.** Report it only as a secondary check, and never with J < 10.
- **Paper framing.** State the MDE in the paper. Pre-commit to a smallest effect of interest (e.g. 3 points) and use an equivalence test (TOST) for a "no gain" finding. The plan already allows a negative C1; this makes it a defensible negative.

### B4. The PCAPdroid fidelity checks in the plan would give the wrong answer, and the plan has no decision rule

**Evidence (from the source code, not only the docs)**
- **VPN address and MTU.** CaptureService.java sets `VPN_IP_ADDRESS = "10.215.173.1"`, `VPN_IP6_ADDRESS = "fd00:2:fd00:1:fd00:1:fd00:1"`, virtual DNS `10.215.173.2`, and `VPN_MTU = 10000`. The FAQ confirms "all the connections have this source address".
- **zdtun reply construction (zdtun.c).**
  - The SYN-ACK is sent **only after the real `connect()` completes** (`tcp_socket_syn` → `send_syn_ack`). So **SYN→SYN-ACK time ≈ the real RTT, not about 0**. The plan's "handshake RTT distributions" check and F28's "SYN → SYN-ACK time vs a real network RTT" would wrongly suggest wire-level fidelity.
  - Every reply has `ttl = 64` (or `hop_limit = 64`).
  - Every connection's server ISN is the constant `0x77EB77EB`.
  - The advertised MSS is `mtu − 40` (9960 for IPv4), or the client's MSS if smaller.
  - Downstream segments are cut by `recv` of up to min(window, MSS), so they can be about 9960 bytes. They are synthesized in order, so there are no downstream retransmissions or out-of-order packets.
- **Link type does not discriminate.** pcap_dump.c writes `LINKTYPE_RAW` for pcapng "even with root". In pcap format with extensions, it writes fake Ethernet plus a trailer with magic `0x01072021`. Link type identifies PCAPdroid, not the mode.
- **What survives VPN mode.** UDP datagram sizes survive (zdtun re-sends datagrams over sockets), but TTL and timing are local. TCP classes (VoD, web, VC signalling) are distorted more than UDP gaming and QUIC traffic. That is itself a class-correlated fidelity difference.

**Decisive checks** (any one of the first three is conclusive):

| # | Check | VPN mode | Root / wire |
|---|---|---|---|
| 1 | Client IP | 10.215.173.1 / fd00:2:fd00:1:fd00:1:fd00:1; DNS to 10.215.173.2 | Carrier or CGNAT address |
| 2 | Server SYN-ACK sequence number | 0x77EB77EB on every TCP flow | Random |
| 3 | TTL / hop limit of all server→client packets | Exactly 64 | Varied (e.g. 40–60, 110–128) |
| 4 | MSS option in client SYN and in SYN-ACK | 9960 (IPv4) or 9940 (IPv6) | About 1340–1460 on cellular |
| 5 | Share of server→client TCP packets > 1500 B | Large | Near 0 on wire, unless GRO on the capture interface; combine with checks 1–4 |
| 6 | Downstream retransmission / OOO / dup-ACK rate | 0 | Typically 0.1–2% on cellular |

Checks 1, 4 and 5 may already be answerable from the **local 5G CSV tree** (v1 parsed `src_ip` and `length` columns), with no 432 GB download. Checks 2, 3 and 6 need the pcaps. Use a ranged download of single members from `raw_pcap.zip` (remote-zip / HTTP range) instead of the whole archive.

**Plan B if VPN mode**
1. Declare the A′ profile (F39) and canonicalise both sources:
   - re-segment all TCP payload sequences to a fixed virtual MSS (v2's `offload_mode: split` with one MSS for every source; this also neutralises desktop TSO/GRO in VLC);
   - drop TTL, retransmission and out-of-order flags, and handshake timing;
   - quantise intra-burst inter-arrival times.
2. Rerun the source probe with and without canonicalisation (hygiene row). If the source probe on the shared classes stays above about 0.9 balanced accuracy, restrict every cross-source statement to "descriptive, confounded".
3. Make same-source analyses primary: 5G-internal and VLC-internal E1 and E3.
4. New data (R0): capture on the Wi-Fi AP or laptop hotspot with tcpdump, and use PCAPdroid only for labels, joined by 5-tuple and time.

---

## MAJOR

### M1. E4 ITC-Net-MingledApp: public, but its usability for C1 is unverified, its category overlap is probably small, and "label-free pretraining allowed" is transductive

**Verified** (Mendeley pages and public API, 2026-12-14):
- **Licence and access:** CC BY 4.0, public, University of Tehran, v1 published 7 Oct 2024.
- **Repositories:** a supplementary repository (`10.17632/23v73hh7r5.1`, holding `DetailedDescription.pdf` and `Traffic_Cleaning.py`) plus four data repositories, **174 RAR archives, about 27.7 GB**:

  | Scenario | Repository | Archives | Size |
  |---|---|---|---|
  | Iraq-Baghdad (23 apps) | zsffy3j9y6 | 46 | 6.4 GB |
  | Tehran #1 | 9frgkybxhn | 50 | 8.8 GB |
  | Tehran #2 | 4b9xpz4gd3 | 25 | 4.0 GB |
  | Qom | 96jwzrp7fd | 53 | 8.5 GB |

- **Format:** "Each capture is stored in a compressed file containing the relevant PCAP files of the associated applications", named `{TimeStamp}_{Application Name}{Download-Upload Speed}.pcap`.
- **Labels:** per-app PCAP files, so per-flow labels follow from file membership. The plan's claim that ITC "provides SSL keys for labelling" was not found on any of these pages. Treat it as unverified.

**Not verifiable** (the DetailedDescription PDF is behind a Cloudflare challenge):
- the 36-app list;
- the capture method (the sister dataset ITC-Net-Blend-60 was non-root, combining Wireshark with PCAPdroid IP/port matching and filtering background traffic);
- whether multiple phones in one archive can be separated.

**Consequences**
- **Host context must be rebuilt.** It has to be reconstructed by re-merging the per-app files of one archive and grouping by client address. Background/OS traffic has been filtered, so context is cleaner than real traffic.
- **Category overlap.**
  - An Iran/Iraq Android app set almost certainly has **no cloud gaming and no metaverse**. GeForce Now and Xbox Cloud are sanctioned in Iran, and Roblox and Zepeto are unlikely.
  - Online gaming and video conferencing are uncertain.
  - Messaging and social apps, probably the majority, fit none of the 8 categories.
  - So E4 tests at most about 3–5 categories, and many flows must go to "unknown/other".
- **Transductive leakage.** "Label-free pretraining allowed" on the test pcaps means:
  - the host-JEPA learns the co-occurrence statistics of exactly the hosts being scored;
  - the packet-JEPA can learn the test capture identities;
  - this is C4-style adaptation (which the plan defers) mixed into a C1 test.

**Fix**
1. **Week-0 go/no-go.** Download one archive per scenario (about 0.1–0.4 GB each) and check:
   - the app list;
   - whether the per-app files of one archive share timestamps and client addresses (can a mixed host be rebuilt?);
   - the link type and fidelity checks from B4;
   - category coverage.
2. **Pre-register** the app→category map before looking at any model output. Unmapped apps are scored as open-set.
3. **Primary E4 is inductive:** no ITC data in any training stage.
4. **Transductive variant** as a separate, labelled row: pretrain on the unlabelled Tehran archives and test on Qom and Baghdad (scenario split). Never pretrain on the evaluated captures.
5. **If fewer than 3 of the 8 categories map, or hosts cannot be rebuilt:** drop E4 from paper 1 and say so. C1 then rests on synthetic mixtures plus R0 captures.

### M2. E2 leave-one-source-out on shared classes is not quantitatively estimable

**Evidence** (group counts on the held-out side):

| Category | Hold out 5G: test captures | Hold out VLC: test captures |
|---|---|---|
| VoD | **2** (Netflix 1, YouTube 1) | 11 (netflix 4, prime 4, youtube 3; prime has no 5G training data) |
| VC | 6 (MS_Teams 2, Zoom 3, Google_Meet 1; 2 of the 3 apps never seen in VLC) | 6 (teams) |
| Metaverse | 11 (Zepeto 10, an unseen app, + Roblox 1) | 3 (roblox) |

- **Training side:** holding out 5G leaves 20 VLC captures for a 3-class problem, all desktop. Holding out VLC trains on Android and tests on desktop.
- **Confounds:** each cross-source contrast changes device, OS (VLC YouTube is Linux-only and Roblox Windows-only, F27), app client (browser vs Android app), network (Korean 5G vs a campus LAN) and capture tool (B4) together. 5G metaverse is 91% an app never seen in training.
- **Uncertainty:** a recall estimated from 2 VoD captures has a cluster CI spanning roughly 0–1.

**What can be concluded.** Only qualitative statements of the form "category signal does or does not survive a joint device / app / network / tool change", on a per-capture basis. Nothing about context. Nothing about which factor matters.

**Fix**
- Report E2 as a per-capture table restricted to **app-matched pairs** (netflix, youtube, teams, roblox), plus a 3-way confusion matrix. No macro-F1 and no significance test.
- State that the held-out source is excluded from pretraining. F29 requires this; the plan omits it.
- Add a within-source cross-app control (e.g. trained on Zoom + Meet, tested on MS_Teams within 5G) to separate the app shift from the source shift.
- A real estimate needs the R0 factorial collection (apps × device × network).

### M3. E3 synthetic mixtures: cross-source mixtures leak per-flow source, purity is measured by the wrong variable, and CIs count mixtures instead of captures

**Evidence**
- **Source leak:** merging a PCAPdroid capture with a desktop capture leaves each flow's source readable (MSS 9960, TTL 64, about 10 kB segments, desktop TSO). The context encoder can split the context set by source and recover the target capture's own flows, so effective purity is higher than nominal.
- **Purity variable:** "purity = fraction of context flows sharing the target's label" does not measure the shortcut. The shortcut is *same-capture* context. For same-category mixtures the two differ.
- **Splicing artefacts:**
  - The onset of an inserted capture (DNS plus a burst of handshakes) is a splice signature.
  - Web captures last 2–5 min against 10–33 min for the rest, so a mixture's composition varies over time by class.
- **Clusters:** about 37 test captures per fold generate many mixtures, but the independent units are still the base captures.

**Fix**
- **Primary E3 is same-source mixtures:**
  - 5G-internal: live, online gaming, cloud gaming, metaverse and VC are well populated; VoD has only 2 captures.
  - VLC-internal: web, audio, VC, VoD, metaverse.
- Cross-source mixtures are secondary and require canonicalisation (B4, plan B).
- Bin by **same-capture share** of the context. Include same-category / different-capture mixtures, so that "mixed" is not a label.
- Randomise the insertion offsets and trim both captures to a common active window.
- Compute CIs with a cluster bootstrap over base captures.
- Report the number of distinct base captures per bin.

### M4. E5 open set by leave-one-category-out partly measures source novelty

**Evidence**
- **Cloud gaming:** holding it out removes the CG source (xbox) entirely, so its unknowns are also an unseen source. KT_GameBox and GeForce_Now also lose their only same-category neighbours.
- **Single-source categories:** live and online gaming (5G-only) and audio and web (VLC-only) are each the only category of their kind in one source. kNN distance to the training set then mixes "new category" with "region of the source manifold that has no labelled neighbours".
- **Granularity:** with 8 folds of one unknown category each, AUROC is dominated by which category is held out. With 6–22 groups, the per-run CIs are wide.

**Fix**
- **Primary open set:** an unseen *app* within a known category, **within one source**. This controls for source. Candidates:
  - GeForce_Now vs KT_GameBox (5G cloud gaming);
  - Battleground vs Teamfight_Tactics (5G online gaming);
  - Naver_NOW vs YouTube_Live (5G live).
- **Calibration control:** an AUROC for "known category from an unseen source" (e.g. 5G VoD scored by a VLC-only model). If it matches the leave-one-category-out AUROC, the detector is a source detector.
- Report leave-one-category-out per held-out category with cluster CIs, flagged by source structure.

### M5. E6 "1/5/10% labelled captures" is infeasible

**Evidence.** With 3 folds, about 68 training groups remain after validation.
- 1% = 0.7 captures.
- 5% = 3.4 captures, fewer than the 8 categories.
- 10% = 6.8 captures.

Classes would be missing from most draws. Web and audio have only 3 training groups each after validation (6 groups, 3 folds).

**Fix**
- Use per-category budgets k ∈ {1, 2, 3} labelled groups (3 is the maximum for web and audio), with "all" as a reference.
- Draw at least 5 random subsets per fold, because which capture is chosen dominates the variance.
- Pretraining still uses all unlabelled training groups of the fold.
- Stage 2 (apps) at k = 1 only for units with 3 or more groups.
- This matches F19/F36, which the plan regressed.

### M6. Validation and tuning: one validation group per category per fold

**Evidence.** With 3 folds and app-stratified groups, the training groups per category are web 4, audio 4, VC ≈ 8, VoD ≈ 9, metaverse ≈ 9, cloud gaming ≈ 15, live ≈ 7 and online gaming 12. Taking one validation group per category gives **8 validation captures per fold**. These 8 would drive:
- Phase-3 early stopping;
- λ_s (3 values) and the GRL weight;
- the kNN k;
- open-set thresholds (FPR@95);
- the ACC confusion matrix.

Per-category thresholds need 2 or more validation groups and are impossible everywhere. Stage-2 per-app validation does not exist for most apps. In the 3-fold simulation, web and audio had no validation group in 2–4% of folds.

**Fix**
- Fix all hyperparameters on a designated **dev repeat** (repeat 0) and never report it. Report repeats 1..R.
- Alternatively, use fixed epoch budgets with no early stopping.
- Use stage-level pooled thresholds (F36).
- Estimate the ACC/EMQ confusion matrix from cross-fitted out-of-fold predictions on the training groups (inner 2-fold), not from 8 captures.

### M7. The hygiene table is incomplete, and two of its probes are mis-specified

The plan has: (a) duplicate rate; (b) linear source and capture probes on z and c; (c) label-shuffled context; (d) PCAPdroid fidelity. What is wrong or missing:

1. **The capture probe must be within-class.**
   - Capture ID is nested in class, so an unconditional probe measures class.
   - Implementation: train on the first half (in time) of each capture, test on the second half, per class. Report balanced accuracy against chance (1/n_captures in the class).
   - Add a kNN or MLP probe alongside the linear one. A linear probe misses nonlinearly encoded identity (the "When Graph-JEPA Learns the Wrong Thing" lesson the plan itself cites).
2. **The source probe is restricted to the 3 shared categories**, per category, with and without A′ canonicalisation. On the single-source categories no probe can separate source from class: say so and mark them source-confounded (F18).
3. **OS probe (F27)** on VLC VoD and metaverse. VLC YouTube is Linux-only and VLC Roblox is Windows-only.
4. **Capture-position probe:** predict minutes since capture start, and P_valid, from z, c and the context-set size K.
   - Context size grows with capture age.
   - Capture length differs by class (web 2–5 min vs 10–33 min).
   - Deleting the P_valid feature (plan, fix 6) does not remove the information from c.
5. **Context-swap controls, two of them:**
   - context from another capture of the *same* class;
   - context from a *different* class.
   - A random-host shuffle alone only shows that context matters, not that it is not a capture shortcut.
   - Add a same-capture attribution probe: can c tell which context flows come from the target's own capture in a mixture?
6. **Duplicate policy, not just a rate:**
   - Define the duplicate key: direction plus size sequence plus quantised inter-arrival times, first N packets.
   - Remove test flows whose key occurs in training (Jerabek et al.). Report results with and without removal.
   - Also dedupe within a capture for the flow-weighted metric.
   - Do the same for identical context sets.
7. **Weighting and labels:**
   - Report capture-weighted metrics next to flow-weighted ones. v1 capped classes at 2,000 flows, and large captures dominate.
   - Report the label-noise audit rate (Step 5) per class.
8. **Fidelity fingerprint probe:** predict source from the handshake/MSS/TTL/segment-size features alone. This quantifies B4.

### M8. Baselines: availability and feasibility of metadata-only input

| Baseline | Code / weights | Metadata-only? | Verdict |
|---|---|---|---|
| TrafficScope | GitHub `Secbrain/TrafficScope` = Zenodo 10.5281/zenodo.14699123 (MIT). Needs `SplitCap.exe` (Windows / mono). | **No.** The temporal input is **raw bytes of the first 64 packets × 64 bytes from offset 14**: IP and TCP headers, including addresses and ports, plus payload. The context is a **pcap-wide** aggregated `frame.len` series in a window **centred on the session start, so it includes the future**. It is not host-scoped. | Only a *re-implementation* ("TrafficScope-style") is possible: replace the temporal input with size/IAT/direction, and make the context host-scoped and past-only. Optionally also run the original non-causal context as a demonstration of the shortcut. Label it clearly as not the official model. About 1 week. |
| CESNET universal embedding | `30pktTCNET_256` in `CESNET/cesnet-models` (BSD-3), with transfer code in `CESNET/tc-transfer` (BSD-3). TNSM 2026. | Yes: first 30 packets, sizes, directions and IPT. | Feasible. Map to CESNET's packet conventions (which sizes are counted, and whether zero-payload packets are included; verify in cesnet-datazoo) and use N = 30. Pretrained on QUIC SNI, so its domain is distant. Run frozen kNN plus a linear probe. |
| YaTC | `NSSL-SJTU/YaTC` (GitHub API shows no licence; last push Apr 2024) | No (bytes) | Byte models conflict with the no-payload constraint by design. Defer to paper 2, or include one model (ET-BERT, MIT) only as a demonstration of the shortcut gap. |
| ET-BERT | `linwhitehat/ET-BERT` (MIT) | No (bytes) | Same as YaTC. |
| kNN-L1, LightGBM, supervised Transformer, random-init + kNN | Local | Yes | Keep all four. These are the bar C3 must clear. |

### M9. The timeline (10 weeks) is not realistic for the full protocol

Prerequisites the plan places in "week 0–1" or omits:
- **Data acquisition:** the 432 GB DataPort raw pcaps (login required), the full VLC Zenodo record (F38) and ITC (27.7 GB of RARs).
- **Pipeline:** the first real-data run of v2 Steps 1–8, which so far are synthetic-tested only; `domains.yaml`, the label audit and the dedupe implementation.
- **Mixtures:** the mixture generator with F34 provenance, which reruns Steps 3–6 per mixture and needs a precomputed mixture bank per fold.
- **Experiment grid:** 13 ablation rows × 7 baselines × (3 folds × R repeats), plus E1–E7, plus re-implemented TrafficScope and the byte models.
- **R0 collection:** not scheduled at all, yet E2 and the C1 evidence depend on it.

A realistic estimate:

| Item | Weeks |
|---|---|
| Data and checks | 2–3 |
| Bug fixes and honest v2 baseline | 2 |
| Phase 1 plus 3 pretext ablations | 2 |
| Mixtures plus host-JEPA | 3 |
| Grid, statistics and write-up | 2–3 |
| **Total for the minimal protocol below** | **11–13** |

That total excludes R0, TrafficScope, the byte models, E5 leave-one-category-out, E6 and E7.

### M10. The ablation table is too large and partly confounded for the available power

**Evidence**
- A4 bundles two changes.
- A7 bundles GRL and context dropout.
- A1 and A12 demonstrate bugs; they are not design ablations.
- Each row costs 3 × R full pretraining runs, yet under B3 only effects above about 5 points are detectable.

**Fix.** Paper 1 keeps:
- A0;
- A5 (no host JEPA, P context);
- no-context;
- A6 (no mixtures);
- A9 / A10 / A11 (pretext comparison at equal compute; C3, descriptive).

Move A1 and A12 to an appendix, run on one repeat and labelled as sanity checks. Defer A2, A3, A4, A7 and A8.

### M11. E7 app-share error on single-app pcaps is trivial, and ACC/EMQ needs a stable confusion matrix

**Evidence.** On single-app test pcaps the true share is 100% one app. There is nothing to quantify beyond accuracy. ACC with 22 apps, estimated from 8 validation captures, is unstable (near-singular confusion matrix).

**Fix.** Run E7 only on the mixtures (E3) and on ITC (E4). Report total variation distance per mixture with a cluster CI. Use the cross-fitted confusion matrix (M6). Run it at stage 1 (8 categories) before stage 2.

---

## MINOR

- **m1. Bootstrap details.**
  - Stratify the bootstrap by category so that no resample drops a class, which would leave macro-F1 undefined.
  - Resample web sites, not files.
  - Average each group's predictions over repeats before resampling.
  - Report the number of groups behind every CI.
  - For categories with 6 groups (web, audio), the percentile intervals under-cover; say so, or use BCa intervals.
- **m2. Counts are provisional.**
  - F38: 18 of 58 VLC files are missing locally.
  - The 5G counts come from the CSV tree, not the raw pcaps.
  - Prime Video is absent from 5G.
  - Fix: make the fold allocator, the label budgets and the protocol table generated artefacts (rerun `fold_sim.py`-style on the recount), not hard-coded text.
- **m3. Context cannot be tested on E1.** On single-app captures, context equals the label, so any context gain on E1 is shortcut-prone by construction (the plan's own caveat). Do not report an E1 context gain as evidence for C1. Put E1 context results in the hygiene section.
- **m4. Pretraining scope per fold.** State explicitly that packet-JEPA and host-JEPA pretraining exclude each fold's test and validation groups, and that pretraining is not shared across folds (F29 / F36). The plan's compute estimate implies this but never states it.
- **m5. Per-capture result tables** (F15) should be an appendix artefact, so that odd captures (Zepeto idling for 15 h, Roblox driven by an auto-clicker) are visible.
- **m6. The v1 numbers are not a baseline for v2.** v1's 38-capture test (0.807 accuracy, 0.729 macro-F1) used a different pipeline, flow caps and a single split. Re-establish the baseline under the new protocol, as the plan's week 1–2 step says, before quoting any delta.

---

## Answers to the 11 questions (pointers)

1. **Folds:** B1. Use 3 folds, groups = capture/site/game, stratified on the app × source unit. Six units with 1–2 groups go to a leave-one-group-out table. Under the plan's 5 × 3 with category stratification, 20 of 22 units go missing from some test folds.
2. **E2:** M2. Descriptive only, app-matched, per capture. No quantitative claim is possible.
3. **E3 and E4:** M3 and M1. ITC is public (CC BY 4.0, 174 RAR archives, 27.7 GB, per-app PCAP files). The app list and capture method are unverified. Cloud gaming and metaverse are very likely absent. Pretraining on the test captures is transductive.
4. **E5:** M4. Partly source detection, especially for cloud gaming. Use a within-source unseen-app test plus a source-novelty control.
5. **E6:** M5. Infeasible as percentages. Use k = 1, 2, 3 groups per category with 5 or more draws.
6. **Hygiene:** M7. Eight additions or corrections.
7. **GRL and validation:** B2 and M6. One validation group per category per fold (8 per fold).
8. **Statistics:** B3. MDE is about 3–6 points before multiplicity and 4–8 points after it. Nadeau–Bengio with J = 3 is useless.
9. **Baselines:** M8.
10. **Timeline:** M9. Minimal protocol below.
11. **PCAPdroid:** B4. The decisive checks are the client IP, the ISN 0x77EB77EB, TTL 64 and MSS 9960. The handshake RTT is *not* diagnostic. The plan B is canonicalisation plus same-source primacy plus AP capture.

---

## Recommended revised evaluation protocol (feasible with the current counts)

**Week 0 gates** (before any model number)

| Gate | What it involves | Outcome that changes the plan |
|---|---|---|
| G1 fidelity | Checks 1–6 from B4 on the 5G CSV tree (IP, MSS, sizes) and ranged-download pcaps | VPN mode → A′ canonicalisation, same-source analyses primary |
| G2 counts | Full VLC Zenodo record (F38); 5G recount on raw pcaps; regenerate the group table and fold allocator | Changes the units with 1–2 groups and the label budgets |
| G3 ITC | One archive per scenario: app list, host reconstruction, category map (pre-registered) | Fewer than 3 categories map, or no host reconstruction → drop E4 |
| G4 dedupe | Cross-group duplicate-sequence rate under the defined key | Rate above about 10% → primary results on the deduplicated test set |

**Core protocol (paper 1)**

1. **Splits.**
   - 3 folds; groups = capture, web site or cloud-gaming game; stratified on the app × source unit.
   - R = 5 repeats for non-JEPA models and R = 3 for JEPA models, retrained per repeat.
   - Repeat 0 is a dev repeat, used for all tuning and not reported.
   - The 6 units with 1–2 groups go to a separate leave-one-group-out table.
2. **Metrics.**
   - Stage-1 macro-F1 for all 8 categories, with the 4 single-source categories flagged as source-confounded. **Primary:** the 3 shared categories plus cloud gaming.
   - Capture-weighted and flow-weighted versions.
   - Stage 2 only for units with 3 or more groups.
3. **Uncertainty.**
   - Class-stratified cluster bootstrap over groups, on out-of-fold predictions averaged over repeats.
   - At most 3 pre-registered primary contrasts (H1–H3 in B3), Holm-corrected.
   - MDE stated; TOST for null results; all else descriptive.
4. **Hygiene table first:** the M7 items 1–8 plus G1 and G4.
5. **E3 mixtures (main C1/C2 evidence).**
   - Same-source mixtures (5G-internal, VLC-internal) are primary; cross-source mixtures (after canonicalisation) are secondary.
   - Purity is the same-capture share of the context, in 3 bins.
   - Include same-category mixtures.
   - Cluster CIs over base captures.
   - Models: no-context vs P-context vs supervised context vs host-JEPA context.
6. **E4 ITC (if G3 passes).** Inductive primary. Transductive scenario-split variant reported separately as a C4 preview. Unmapped apps are scored as open-set.
7. **Open set.** Unseen app within a known category within one source (GeForce_Now/KT_GameBox, Battleground/TFT, Naver/YouTube_Live), plus the source-novelty control. Stage-level pooled thresholds come from the dev repeat.
8. **Low-label.** k = 1, 2, 3 labelled groups per category, 5 draws per fold, all unlabelled training groups used for pretraining.
9. **E2.** A per-capture descriptive cross-source table on app-matched pairs, with the held-out source excluded from pretraining.
10. **Baselines.** kNN-L1 (N = 30 and 64), LightGBM, supervised Transformer, random-init + kNN, and CESNET 30pktTCNET_256 frozen. A TrafficScope-style re-implementation only if time permits, labelled as such.
11. **Ablations.** A0, no-context, A5, A6, A9/A10/A11. A1 and A12 as appendix sanity checks.

**Deferred:** E5 leave-one-category-out, the E7 single-app version, the byte models, the official TrafficScope comparison, nDPI, early decision, CESNET-TLS-Year22 drift and C4.

**Minimal publishable unit**, if time or G3 fails: hygiene table + E1 (3 × R, baselines, pretext comparison) + same-source E3 with purity bins. Frame it as "context without shortcuts: a measurement of when host context helps", with an honest MDE and a pre-registered primary family. A clean negative on C1 is still publishable under this design.

---

## Sources

- ITC-Net-MingledApp supplementary materials: https://data.mendeley.com/datasets/23v73hh7r5/1
- Iraq-Baghdad scenario: https://data.mendeley.com/datasets/zsffy3j9y6
- Tehran scenario, part 1: https://data.mendeley.com/datasets/9frgkybxhn
- Tehran scenario, part 2: https://data.mendeley.com/datasets/4b9xpz4gd3
- Qom scenario: https://data.mendeley.com/datasets/96jwzrp7fd (file lists from the Mendeley public API)
- ITC-Net-Blend-60, the sister dataset (method by analogy only): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11179189/
- PCAPdroid FAQ: https://emanuele-f.github.io/PCAPdroid/faq
- PCAPdroid advanced features: https://emanuele-f.github.io/PCAPdroid/advanced_features
- PCAPdroid CaptureService.java: https://github.com/emanuele-f/PCAPdroid
- zdtun source (zdtun.c): https://github.com/emanuele-f/zdtun
- TrafficScope code: https://github.com/Secbrain/TrafficScope
- TrafficScope Zenodo archive: https://doi.org/10.5281/zenodo.14699123
- CESNET universal embedding paper: https://arxiv.org/abs/2502.12930
- CESNET models: https://github.com/CESNET/cesnet-models
- CESNET transfer code: https://github.com/CESNET/tc-transfer
- YaTC: https://github.com/NSSL-SJTU/YaTC
- ET-BERT: https://github.com/linwhitehat/ET-BERT
