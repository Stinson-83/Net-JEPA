# 07 — Red-team review of the Net-JEPA plan (PC-reviewer / devil's-advocate view)

Reviewed: `docs/NET_JEPA_PLAN.md` (branch `H2-JEPA`, all 274 lines), `docs/ARCHITECTURE_PROPOSAL.md`
§0, §4.1 (F18/F26/F27/F28 tables), §4.11, §4.12, §7, §9; v1 `docs/results.md`, `docs/experiments.md`
and `paper.tex` on `main`. Date of review: 2026-12-14. Citations in the plan are marked by the plan
itself as "being validated"; this review does not re-verify them and treats them as unverified.

Short version: **GO WITH CHANGES.** The research question (C1) is good and timely. The plan as
written is a model-engineering plan that pushes the deciding experiment to week 4–6. It drops
the proposal's own "C1 without JEPA" step (R4), and it has no real mixed-traffic data that has
been confirmed usable. A PC would most likely reject the result as "a complex model whose gain
is within the noise, evaluated on synthetic mixtures of confounded sources". Reorder the plan,
add one cheap ceiling experiment and one strong simple baseline, cut the scope, and write
explicit kill criteria.

---

## 0. Facts from the repo that drive this review

| Fact | Where | Why it matters |
|---|---|---|
| v1 honest number is **one 70/30 capture split** (73/38 captures), 3 seeds on a *fixed* split | results.md | No grouped-CV variance yet. Random-init std is already ±0.038 across seeds on one split. |
| v1 **still uses per-capture host stats** (`n_dst_ips`, `n_dst_ports`, `n_src_ports`, `conn_per_sec`, computed over the *whole* `source_file`, future included). "Per-capture beats global by 4.4 pts." | results.md ablation; experiments.md §9–10; paper.tex conclusion | The 0.807 is **not a no-context number**. It already contains a label-pure, future-leaking context shortcut. The plan's "v1 honest 0.807" baseline is contaminated for exactly the claim C1 is about. |
| No kNN-L1 / GBDT baseline exists under capture splits | results.md, experiments.md | The bar for C3 (and for "do we need deep context at all") is unknown. |
| Hard classes: VoD F1 0.28 (P 0.84 / R 0.17), VC 0.20; web P 0.62 / R 0.95 | results.md | From supports and P/R, web has about 990 false positives and VoD about 1,350 missed flows. **Inference:** most VoD (and VC) errors land in *web_browsing*. All three come from the same VLC desktop-browser harness. |
| Shared (multi-source) classes have 11–14 captures each; the 5G side of every cross-source app is 1–2 captures (netflix 1, youtube 1, roblox 1, meet 1, teams 2) | proposal §4.1 F26 | Statistical power on the shared classes is very low. "Cross-source" mixtures rest on single 5G captures. |
| 4/8 categories single-source; cloud gaming app = source; VLC OS = class for YouTube/Roblox | F18, F27 | Source, OS and capture tool can stand in for the label. |
| 5G data used so far is **Wireshark-CSV-derived** (level B). Raw pcaps are 432 GB and not yet downloaded. PCAPdroid VPN vs root mode is unknown. | F1, F28, F39 | Timing and size fidelity differ by source. This is the main mixture artefact (§3 below). |
| Durations: web 2–5 min, others 10–33 min; Zepeto about 15 h idle; Roblox auto-clicker | F15, F26 | Mixture overlap, flow rate and purity are set by duration, not behaviour. |
| ITC-Net-MingledApp is known only from its abstract: format, labels and category overlap are unverified | proposal §4.11 item 5 | The plan's E4 ("external C1 test") is the only real mixed data in the 10-week plan, and it is unconfirmed. |
| Proposal F36: real counts break 5-fold; 3-fold × repeats, LOGO for 1–2-group apps. Cloud gaming grouped by game = 3 groups. | §4.12, §10 item 19 | The plan's "5 folds × 3 repeats" (Evaluation protocol) **contradicts F36** and cannot run for several classes. |

---

## 1. Ranked reviewer objections

Severity reflects how likely each objection is to sink the paper on its own.

### O1 (fatal if unanswered). "Your context gain comes from synthetic mixtures whose composition you chose. There is no evidence it transfers to real hosts."
- **What a reviewer will say.** "All context results come from overlaying single-app captures from different devices, OSes, countries and capture tools. The 'host' is physically impossible: Android background traffic, Windows background traffic and two CDN regions behind one rewritten IP. Purity is set by your mixing recipe. Nothing tells me the gain exists on a real phone or desktop."
- **How the plan answers it.** Partly. E3 uses purity bins, E4 uses ITC-Net-MingledApp, and §Caveats admits that "on real mixed traffic, context purity is unknown". But ITC is unverified (proposal §4.11). The plan's 10-week schedule has **no own real mixed captures**: the proposal's R0 factorial collection (F40) disappeared from the Net-JEPA timeline. ITC is Android-only, from different networks (Iran/Iraq scenarios), and possibly lacks metaverse and cloud gaming. So E4 mixes cross-dataset transfer with context, and a model that cannot transfer single-app flows across sources (E2) will fail E4 for reasons unrelated to context.
- **What would defuse it.**
  1. A small real mixed set with per-socket ground truth that you collect yourself: PCAPdroid app attribution in pcapng, or AP capture plus PCAPdroid labels, on the 3 shared classes plus web. About 10–20 sessions of 15 min, two devices. This is the single most valuable data in the project.
  2. Verify ITC in week 0 (format, per-flow labels, category overlap). Report it as *transfer + context* with a no-context control on the same data, so the context delta is still measured.
  3. A **realism discriminator**: train a probe to tell synthetic-mixture windows from real multi-app windows. Report its AUC, and redesign the mixer until it drops.
  4. Calibrate mixture purity to the purity measured on the real set.

### O2 (fatal if unanswered). "The baseline is not a no-context model, and the deep context model is not compared to a simple context model."
- **What a reviewer will say.** "v1 already uses capture-level host statistics. Your C1 delta is measured against what? And would a two-pass collective classifier (classify flows, then add a histogram of the host's past-window predictions as features to a GBDT, trained on mixtures) not give the same gain with no SSL?"
- **How the plan answers it.** A5 (hand-crafted P stats) and A8 (supervised TrafficScope-style fusion) exist. None of the following does:
  - a **true no-context** baseline (P, per-capture stats and absolute time removed);
  - a **supervised set encoder on mixtures**, which was the proposal's R4 C1 test (§0: "C1 does not depend on JEPA"; F35). The Net-JEPA plan quietly drops it.
  - a **collective-classification / stacking baseline**;
  - the proposal's A-H1 **masked-flow reconstruction** comparison (GraphIDS-style). It is in proposal §4.12 but missing from the plan's A0–A12.
- **What would defuse it.** Make the comparison set for C1/C2 explicit. Rows: {no-context, P stats, collective GBDT (OOF first-pass probabilities → past-window histogram), supervised set encoder, host-JEPA-pretrained set encoder, masked-flow reconstruction}. Columns: {single-app-trained, mixture-trained} × {test: single-app, same-source mixture, cross-source mixture, real mixed} × purity bins. Same folds and the same flow encoder throughout.

### O3 (serious). "The context gain is a label-provenance artefact on the hard classes."
- **What a reviewer will say.** "Your hard classes are browser VoD/VC captures whose flows are labelled by capture. A Netflix-in-browser capture genuinely contains web-browsing flows (UI, images, ads, telemetry). Your no-context model calls them web, and your context model 'fixes' this by inheriting the capture's label from the host. That is the shortcut C1 says it removes."
- **Evidence it is likely.** Web has about 990 FPs and VoD about 1,350 misses (inferred from results.md P/R/support). VoD recall is 0.17 with precision 0.84.
- **How the plan answers it.** It does not. The proposal's F24 `label_scope: main_only` / `app_all` scoring is not carried into the Net-JEPA evaluation protocol.
- **What would defuse it.** Use Step 5 per-flow labels (SNI/DNS-named main flows vs helper/Background), and report C1 on **main flows only**, on all flows with a Background class, and on `app_all`, as in the proposal's A-C2. Publish the confusion matrix. If the context gain lives only in the helper flows, say so: it is a labelling result, not a context result.

### O4 (serious). "Synthetic mixtures leak source and OS through the context, so 'mixture-trained' does not mean 'shortcut-free'."
- **What a reviewer will say.** "In a cross-source mixture each context flow still carries its source (CSV-derived vs pcap timing, PCAPdroid segmentation, Korean vs European RTT, Android vs Windows background). Source determines category for 4 of 8 classes. The context encoder can learn 'an Android 5G capture is present → candidate set {live, online gaming, …}'. GRL on capture identity is ill-defined when c_i pools flows from 2–4 captures."
- **How the plan answers it.** It has probes on c, a GRL head, and "different sources where possible". It does **not** say which stratum is primary. Its mixing default ("different categories and, where possible, different sources") *maximises* this leak.
- **What would defuse it.**
  - Make **same-source mixtures primary**: VLC-only, and ideally same-OS VLC-only, because the hard classes live there. Report cross-source as secondary.
  - Run a per-context-flow source probe *inside* mixed windows.
  - Report C1 on the 3–4 shared categories with the label space restricted (F18), not on all 8.
  - Use a multi-label GRL target (set of capture IDs) or drop GRL and rely on probes.

### O5 (serious). "The effect sizes you need are below what 111 captures can detect."
- **What a reviewer will say.** "The shared classes have about 12 captures each, several apps have 1 capture per source, and the seed std is already 4 points. A 2–3 point C2 gain (host-JEPA vs supervised set encoder) cannot be separated from noise. 13 ablations × 7 protocols on this data is a garden of forking paths."
- **How the plan answers it.** It uses capture-bootstrap CIs and Nadeau–Bengio, which is correct. But "5 × 3 folds" is infeasible under F36, and the plan reports no power analysis.
- **What would defuse it.**
  - Power analysis in week 0. From v1-style OOF predictions under 3-fold grouped CV, compute the capture-bootstrap CI half-width of shared-class macro-F1, and hence the minimum detectable effect (MDE).
  - Pre-register the primary metric (shared-class macro-F1 on held-out-capture mixtures, purity ≤ 0.5), the primary comparison and the threshold.
  - Treat the other ablations as exploratory. Run hyperparameter selection nested inside training folds.

### O6 (serious). "Is the host-level JEPA objective even well-posed on mixtures?"
- **What a reviewer will say.** "q_ω predicts *one* masked flow's embedding from a context set. On a mixed host, which app the next flow belongs to is random. The L1/cosine-optimal deterministic predictor then outputs the prevalence-weighted mean of the apps' embeddings. So c_i learns a bag-of-apps summary, identical for every flow in the window, and the 'world model' story is decoration. On single-app windows the objective is easy exactly because of capture identity (the proposal's own F20). Mixture-heavy training makes the target less predictable; single-app-heavy training brings the shortcut back. Which is it?"
- **How the plan answers it.** It does not discuss multimodality. The τ conditioning ("decision horizon", V-JEPA 2-AC analogy) is under-specified: Δt_ij is already in the tokens, and the target's own time offset is the only free variable.
- **What would defuse it.**
  - Two trivial baselines for the host loss: (a) predict the window mean of context z; (b) predict the per-capture mean (oracle). Show the host predictor beats (a) on held-out captures.
  - Show that c is not constant within a window (per-flow variance), or embrace the bag-of-apps view and say so.
  - Drop τ / "world model" language unless an early-decision experiment uses it. Early decision is deferred in the plan, so drop it from paper 1.

### O7 (moderate–serious). "The deep model may not beat kNN/GBDT even at the packet level."
- **What a reviewer will say.** "Jerabek/Luxemburk and the SIGCOMM 2025 re-assessment say simple baselines match deep models under strict splits. Your only SSL evidence is +5 pts over a high-variance random init on one split. Where are kNN-L1 and LightGBM?"
- **How the plan answers it.** Baselines 1–7 are listed but scheduled implicitly. The TL;DR also adds C3 to paper 1, which contradicts "paper 1 = C1+C2".
- **What would defuse it.** Run B1/B2 in week 0–1 on the v2 splits, **without** per-capture host stats. If LightGBM on S+H is at least the deep no-context model on shared classes, say so and frame JEPA only where it wins (low-label). Either way, the flow encoder for C1 can be whichever is best.

### O8 (moderate). "Kitchen sink: too many components, none isolated."
- **What a reviewer will say.** "Input masking, a shared pool, SIGReg + EMA (+ VICReg ablation), a host JEPA with time conditioning, GRL, context dropout, an empty-context token, hierarchical SupCon, α-centering, prototypes, kNN open set, ACC/EMQ quantification and TTT adaptation. Which part matters? An IMC/CoNEXT paper needs one clear thesis."
- **How the plan answers it.** It has an ablation table, but its rows A1–A4 and A9–A12 test packet-level choices that are not C1/C2.
- **What would defuse it.** Cut E5 (open set), E7 (quantification), hierarchical SupCon, Level 4 adaptation and SIGReg-vs-VICReg from paper 1. Fix one collapse guard (EMA + VICReg, which v1 already validated). Keep exactly the ablations that bear on C1/C2.

### O9 (moderate). "Novelty is a combination; the 'first' claims are fragile."
- **What a reviewer will say.** "Set-level JEPA is Graph-JEPA on flows; context-aware classification is TrafficScope; mixture training is TMWF / multi-tab WF. The plan's own novelty check is admittedly not exhaustive, and several 2026 citations are unverified preprints, one of them withdrawn."
- **How the plan answers it.** The novelty statement is appropriately hedged.
- **What would defuse it.** Lead with the **finding** (the size of the context shortcut, and what survives its removal) and the **protocol** (purity-binned, mixture-controlled evaluation, released as a tool). The model is one arm of the comparison, not the contribution. Verify every 2026 citation before writing.

### O10 (minor, venue-specific). NDSS and ethics/threat model.
- **What a reviewer will say.** At NDSS: "App identification from encrypted metadata is a privacy attack. What is the threat model and what are the countermeasures?" At IMC: "Where is the measurement?"
- **What would defuse it.** Pick the venue now. IMC/PAM/TMA suits a measurement framing (§5 below), CoNEXT a method framing. NDSS only with an explicit adversary model (an on-path observer on a shared host or NAT) and a defence discussion.

---

## 2. The core bet: is a two-level JEPA justified?

### What C1 needs vs what Net-JEPA provides
C1 is a claim about **data and evaluation**: context helps only once the label shortcut is removed. It can be answered with *any* reasonable context model. The proposal says so itself (§0: "C1 does not depend on JEPA", R4 before R7). The Net-JEPA plan ties C1 to an untested two-level SSL stack. If the stack has a bug, collapses or under-trains, C1 looks negative for reasons unrelated to context. **That is a risk-ordering error, not just extra cost.**

### Simpler designs that answer C1 as well or better

| Design | Answers C1? | Answers C2? | Cost | Expected strength |
|---|---|---|---|---|
| **(a) Oracle label-set restriction.** No-context classifier, argmax restricted to categories truly present in the window. | Gives the **ceiling** on what context can add by narrowing the label set | no | hours | Essential calibration point |
| **(b) Collective GBDT.** First-pass OOF per-flow probabilities → past-60 s histogram of the host's predicted classes (+ counts, rates) → second-stage LightGBM; trained on mixtures | Yes, a strong and interpretable context baseline | no | 2–3 days | Likely captures most of the "which apps are on this host" gain |
| **(c) Supervised set encoder.** DeepSets/2-layer Transformer over context flows' S+H tokens (F35) or frozen flow z; trained on mixtures with context dropout | Yes, the proposal's R4 | baseline for C2 | 1 week | The fair "learned context" control |
| **(d) Packet-level SSL only, no context** | No (it is the no-context arm) | no | already planned | Needed as the C1 reference |
| **(e) Net-JEPA host-JEPA** | Yes, if it works | Yes | 3–5 weeks | Unknown, high variance |

My prior: (b) and (c) will be within noise of (e) at full labels. The legitimate signal in synthetic mixtures is mostly "which apps are present" (inter-app co-occurrence is random by construction) plus within-app helper-flow co-occurrence. Both are easy for a supervised model.

### Result pattern that would justify Net-JEPA's complexity
All of the following, on held-out-capture **same-source** mixtures and on real mixed data:
1. Context beats no-context at purity ≤ 0.5, with capture-bootstrap CI excluding 0, and (a) shows real headroom.
2. Host-JEPA-pretrained context ≥ (b) and (c) at full labels, and **clearly better at 1–2 labelled captures per class**. This is the only regime where an SSL argument is natural, because pretraining can also use unlabelled mixtures and ITC traffic.
3. The capture/source probe on c is lower for Net-JEPA than for (c) at equal accuracy. That is a "less shortcut per point of accuracy" argument, and it is genuinely novel if it holds.
4. The gain holds on main flows only (O3), not only on helper flows.
5. The host-loss beats the window-mean predictor (O6).

### Result pattern that would make it unpublishable as a method paper
- Net-JEPA ≈ (b) or (c) within CI everywhere ("complex model, no win"). This is the most likely outcome.
- The gain appears only in cross-source mixtures or only on helper flows (artefact).
- The gain appears only at high purity, where single-app-trained context does even better (that is the shortcut).
- Packet-level JEPA ≤ kNN-L1/GBDT, so the flow embedding underneath has no case either.
- Collapse or capture-identity encoding in c (probe high), as in the Graph-JEPA diagnostic the plan cites.

In every one of these cases the **measurement result** (§5, framing A) is still publishable. That is the argument for framing the paper around it from the start.

### Is C2 falsifiable as stated?
**No.** "A host-context JEPA is *the right way* to learn it" has no comparator, metric or threshold. "Learns which flows co-occur without labels" (proposal wording) is unfalsifiable too, because any embedding "learns" something. A falsifiable version:

> **C2 (operational).** On held-out-capture same-source mixtures (purity ≤ 0.5) and on the real mixed set, a set encoder initialised by host-context JEPA pretraining achieves higher shared-class macro-F1 than the same architecture trained supervised from scratch (c) and than masked-flow reconstruction pretraining, at label budgets of 1, 2 and all captures per class. The gain must be ≥ the pre-computed MDE, with Nadeau–Bengio p < 0.05, and come with a capture probe on c no higher than (c)'s.

If the field-level null holds (no difference), C2 is false and gets reported as such.

---

## 3. Synthetic mixtures: will conclusions transfer?

**Verdict:** cross-source, cross-device mixtures are realistic enough as a **shortcut-control training aid** and as a **stress test**, but not as evidence of real-world gain. Same-source (and same-OS) mixtures are acceptable as the primary synthetic evidence. Cross-source mixtures (desktop VLC + Android 5G under one rewritten IP) should be secondary and caveated.

| Artefact | Mechanism | Likely effect | Mitigation / check |
|---|---|---|---|
| **Timing resolution / timestamp regime** | 5G flows so far come from Wireshark CSV `Time` (printed precision). PCAPdroid VPN timestamps are taken in user space at the tun interface (ms-scale jitter). VLC is kernel-captured pcapng. | IAT distributions mark each context flow's source, and source predicts class for 4/8 categories | Use raw 5G pcaps (F1) or quantise all IATs to a common resolution; per-flow source probe inside mixed windows |
| **MTU / MSS / segmentation** | PCAPdroid VPN mode: zdtun terminates TCP and re-segments locally. Desktop capture with GRO/TSO can show super-segments > MTU. Downstream size distributions differ by tool, not app. | Size features carry the source; the hard VoD/VC distinction is size/rhythm based | Run the F28 check (max segment size, >MTU share, handshake RTT) in week 0; apply A′ masks (F39) in mixtures |
| **Handshake RTT / path** | Korean 5G carrier + CDN edges vs European (Valencia) wired paths; PCAPdroid VPN handshake may be local (≈0 ms) | First gaps and `handshake_rtt` identify the source | Drop or mask handshake timing in cross-source mixtures; report with and without |
| **NAT/VPN artefacts** | PCAPdroid VPN uses a fixed virtual client address; 5G sits behind CGNAT; IPv4/IPv6 mixes; ephemeral port ranges differ by OS | Rewriting the client IP does not unify the IP version, port ranges or TCP option sets (window scale, timestamps, MSS): an OS fingerprint per context flow | Make sure X[15] contains no TCP-option/window fields, or ablate them; rewrite v4/v6 consistently or mix only same-family; per-flow OS probe |
| **Background traffic of each capture** | Each capture brings its own OS background (Android Google services/Samsung, Windows telemetry, Linux updates). Its flows are labelled with the capture's app unless `main_only` is used. | An "Android-and-Windows host" is impossible; background flows in context are the purest capture/source fingerprint left after mixing | Label background separately (Step 5 `main_only`) and exclude it from context by default, beyond DNS only; ablate it in |
| **Capture duration and activity** | Web 2–5 min vs 10–33 min; Zepeto 15 h idle; Roblox auto-clicker | With random offsets, a short web capture overlaps only part of a long one, so purity varies over time, the edges of the overlap are detectable, and long captures dominate windows | Cut captures into equal-length segments before mixing; sample windows only inside the full-overlap region; drop idle segments (F15); weight by capture |
| **No bandwidth contention or cross-app TCP interplay** | Real concurrent VoD + VC share a bottleneck: ABR bitrate drops, VC adapts, IATs interleave. Overlay does not reproduce this. | Precisely the VoD/VC rhythm features differ between synthetic and real mixtures | Only real mixed captures can test it; state it as a limitation |
| **Unrealistic co-occurrence statistics** | Uniform random app combinations (e.g. Battleground + Netflix + Teams at once). Real hosts usually run one foreground app plus OS/push/sync. Plausible combinations are things like VC + web or music + web. | (i) The host JEPA can only learn intra-app co-occurrence, since inter-app co-occurrence is noise by construction. (ii) Real purity is probably **high**, so the "shortcut" is partly a valid prior in deployment, and a mixture-trained model may *underperform* a single-app-trained one on real traffic | Measure the real purity distribution (own captures/ITC); sample mixture composition from a plausible-co-usage prior; report the crossover curve (single-app-trained vs mixture-trained as a function of purity). That curve is itself a contribution. |
| **Flow-rate and window-occupancy differences** | Web opens many short flows; VoD few long ones. K ≤ 32 / W = 60 s truncation differs by class. | Context size and occupancy are class signals | Log K per class; context dropout and truncation; ablate W (10/60/300 s, proposal §10.14) |
| **Label leakage via merging** | Step 5 rerun on mixtures could cross-label via shared CDN IPs (F34) | Wrong labels | Already handled by F34 provenance; keep its unit test |

**Bottom line for transfer.** Synthetic results show whether a method *can* exploit context without the single-app shortcut. They do not show that it *will* help on real hosts. Without real per-socket-labelled mixed data, a PC at IMC/CoNEXT will treat C1 as unsupported.

---

## 4. Scope, timeline, risk ordering, kill criteria

### Timeline realism (10 weeks, one student)
Not realistic as written. Missing or under-costed items:
- 5G raw pcap download and processing (432 GB, F1). Without it, the source and fidelity confound stays.
- VLC re-download (58 vs 40 files, F38).
- ITC ingest and label mapping (unknown format).
- TrafficScope reproduction (commonly 1–2 weeks alone), a byte-model baseline and the CESNET embedding.
- Own real mixed collection: absent entirely.
- The grid: about 13 ablations × 15 folds × 3 seeds ≈ 585 three-phase runs, plus 7 protocols. "1–2 GPU-days" is unmeasured.
- Writing a top-venue paper: 2–3 weeks, not part of weeks 8–10.

A fair estimate for the full plan is **18–24 weeks**. A **10-week paper is feasible only for the reduced scope** below. Check the actual IMC/CoNEXT/PAM/TMA 2027 deadlines and plan backwards.

### Risk ordering: what is wrong
The plan spends weeks 1–4 on packet-level JEPA (bugs, Phase 1, MAE/contrastive comparisons) before the question that decides whether there is a paper (weeks 4–6: does context help on mixtures?). Reverse this. C1 comes first, using the cheapest context models. JEPA work starts only if C1 is alive.

### Week 0–1 de-risking (with go/no-go)

| # | Check | Cost | Go / no-go rule |
|---|---|---|---|
| D1 | **Strip context from the baseline.** Recompute v1-style no-context results under 3-fold grouped CV (F36), plus kNN-L1 (B1) and LightGBM on S+H (B2) | 2 days | Sets the real no-context bar. If GBDT ≥ deep no-context on shared classes, C3 is out of paper 1. |
| D2 | **Context ceiling.** Build test mixtures (same-source VLC first). Apply (a) oracle label-set restriction and (b) collective GBDT on OOF probabilities. Report shared-class macro-F1 by purity bin. | 3 days | **No-go for C1-as-method** if the oracle ceiling at purity ≤ 0.5 is < 3 pts macro-F1 on shared classes: there is nothing for any context model to win. Then go to framing A (measurement). |
| D3 | **Label-scope check (O3).** Step 5 per-flow labels on VLC VoD/VC/web; confusion matrix main-only vs all flows | 1–2 days | If VoD/VC "errors" are mostly helper flows predicted web, redefine the hard-class problem before claiming any context gain |
| D4 | **Fidelity/source check (F28).** 5G link type, PCAPdroid trailer, >MTU share, handshake RTT; source probe on raw S/H | 1–2 days | If the source probe ≈ 1.0 even on shared classes after A′ masks, cross-source mixtures are demoted to an appendix |
| D5 | **Real mixed data availability.** Download ITC; verify format, per-flow labels, overlap with VoD/VC/metaverse/web. In parallel, record a first 1–2 h of own mixed sessions with PCAPdroid app attribution | 2–3 days (+ ongoing) | **No-go for a top-venue C1** if neither ITC nor own data gives ≥ ~10 labelled mixed sessions covering ≥ 2 shared classes by week 4. Then target a workshop/TMA, or framing A with synthetic-only scope stated. |
| D6 | **Power analysis.** Capture-bootstrap CI half-width of shared-class macro-F1 from D1's OOF predictions; MDE for paired comparisons | 0.5 day | If MDE > 3 pts, C2 (a second-order comparison) is untestable at this scale. Drop C2 from paper 1 or restrict it to the low-label regime, where effects are larger. |
| D7 | Duplicate-sequence rate across grouped splits (F4) | 0.5 day | Report; dedup if > ~10% |

### Explicit kill criteria
- **C1 is killed as a positive claim** if, on held-out-capture **same-source** mixtures at purity ≤ 0.5, the best mixture-trained context model (collective GBDT, supervised set encoder or Net-JEPA) improves shared-class macro-F1 over no-context by less than max(2 pts, MDE), or the capture-bootstrap 95% CI includes 0. It is also killed if the gain appears only in cross-source mixtures or only on helper/background flows, or if the context delta on the real mixed set is ≤ 0. **Action:** publish the negative/measurement result (framing A). The proposal (§0 "If C1 fails") already allows for this.
- **C2 is killed** if, at label budgets of 1, 2 and all captures per class, host-JEPA pretraining does not beat both the supervised set encoder and masked-flow reconstruction by ≥ MDE (Nadeau–Bengio p < 0.05). It is also killed if the host predictor does not beat the window-mean predictor on held-out captures, or if the capture probe on c is higher than for the supervised encoder. **Action:** report as a negative ablation; drop "JEPA" from the title, which the proposal already anticipates.
- **Packet-JEPA (C3) leaves paper 1** if it is ≤ kNN-L1/GBDT within CI at full labels and not better at 1–2 captures per class.
- **Hard stop on engineering:** if Phase 1 with the bug fixes is not stable (no collapse, beats random init on grouped CV) by end of week 4, freeze the flow encoder as "best of GBDT features / supervised Transformer" and continue C1 without SSL.

---

## 5. The sharper, smaller paper(s) hiding in the plan

### Framing A (recommended): "Context is a shortcut: measuring and removing co-occurrence leakage in context-aware encrypted-traffic classification"
- **Thesis.** Context features (host stats, flow co-occurrence, cross-attention context) inflate app/category classification because public datasets are single-app captures. Once this is controlled (capture-grouped splits, mixtures, purity bins, label-scope-aware scoring), most of the reported context gain disappears. Some genuine gain survives at low purity, and only a bounded amount is possible.
- **Evidence you already have or can cheaply get:**
  - your own v1 trajectory: 0.997 → 0.753 from the split, and per-capture vs global host stats +4.4 pts;
  - the oracle label-set ceiling;
  - no-context vs P stats vs collective GBDT vs supervised set encoder vs one SSL context model (host-JEPA as *one arm*);
  - TrafficScope re-evaluated under the protocol;
  - single-app-trained vs mixture-trained crossover as a function of purity;
  - main-flow vs helper-flow scoring;
  - real mixed validation;
  - the mixer + purity protocol released as a tool.
- **Venue.** IMC (short or long), PAM, TMA; possibly CoNEXT. It fits the 2025–26 "shortcut / sweet danger" line, which reviewers currently reward.
- **Risk.** Lower: it is publishable whether C1 is positive or negative. Main dependencies: one external context model reproduced, and some real mixed data.

### Framing B: "Does self-supervision help metadata-only classification under strict splits? JEPA vs MAE vs contrastive vs kNN/GBDT, with label budgets"
- **Thesis.** Packet-level SSL on sizes/IATs/directions, compared under capture-grouped splits and capture-counted label budgets, on your data plus CESNET-QUIC22/MIRAGE/UTMobileNet.
- **Risk.** Crowded (Jerabek/Luxemburk 2025, SIGCOMM 2025 re-assessment, CESNET embedding). It needs the multi-dataset ingest layer (S2/S3), which is not built. Likely outcome: "kNN/GBDT ≈ SSL except at 1–2 labels", which is useful but incremental. Better as a section of A or as a later workshop paper.

### Expected-value comparison (subjective estimates, for planning only)

| Option | P(finished to submission quality in ~10–12 wk) | P(accept at IMC/CoNEXT-class venue \| finished) | Rough EV | Downside if results are negative |
|---|---|---|---|---|
| Full Net-JEPA plan (C1+C2, +C3, E1–E7) | ~0.2 | ~0.2 | ~0.04 | Hard to publish: "complex, no win" |
| **Framing A, with host-JEPA as one arm** | ~0.6 | ~0.3 (IMC/PAM/TMA) | **~0.18** | Still publishable as a negative/measurement result |
| Framing B | ~0.4 (needs ingest work) | ~0.15 | ~0.06 | Incremental |

Recommendation: write paper 1 as **Framing A**. Keep Net-JEPA host-JEPA as the "best learned context" arm and keep C2 as a secondary, pre-registered question. If C2 wins clearly in the low-label regime, upgrade the title. If not, nothing is lost. Packet-level JEPA, open set, quantification and adaptation (C4) go to paper 2.

---

## 6. Verdict: **GO WITH CHANGES**

The question is good and the anti-shortcut instinct is right. The plan is ordered around building the model rather than answering the question, its evidence chain ends in synthetic data, and C2 is not falsifiable as written.

### Must-change items
1. **Reorder.** C1 first with cheap context models (oracle ceiling, collective GBDT, supervised set encoder; proposal R3/R4) in weeks 1–4. Host-JEPA only after the D2 go decision. Restore "C1 does not depend on JEPA" (proposal §0, F35).
2. **Fix the baseline.** Remove per-capture host stats and any capture-position/time feature from every "no-context" number. Stop quoting 0.807 as the honest baseline for C1; it contains capture-level context.
3. **Add the missing controls.** True no-context; oracle label-set ceiling; collective/stacked GBDT; supervised set encoder on mixtures; masked-flow reconstruction (proposal A-H1); window-mean predictor for the host loss.
4. **Real mixed data is mandatory.** Verify ITC in week 0. Start own per-socket-labelled mixed captures on the shared classes now (proposal R0/F40, trimmed to about 10–20 sessions). Measure real purity and calibrate mixtures to it.
5. **Primary stratum = same-source (same-OS) mixtures, restricted to the shared classes.** Cross-source mixtures are secondary. Segment captures to equal length, sample only full-overlap windows, exclude OS background from context, apply A′ masks (F39), and run the per-context-flow source probe.
6. **Label scope.** Score main flows / with Background / `app_all` (F24). Publish the confusion matrix. Test whether the VoD/VC → web errors are helper flows.
7. **Statistics.** Use 3-fold grouped × repeats plus LOGO per F36 (not 5 × 3). Compute the MDE in week 0. Pre-register the primary metric and comparison. Tune hyperparameters with nested selection.
8. **Make C2 falsifiable** with the operational statement in §2, and write down the kill criteria in §4 before running anything.
9. **Cut scope for paper 1.** Drop E5 open set, E7 quantification, hierarchical SupCon, Level-4 adaptation, the SIGReg-vs-VICReg study (fix EMA + VICReg) and τ "world-model" conditioning. Keep C3 only as the low-label row.
10. **Reconcile the plan with the proposal.** Fold count (F36), R0 collection, A-H1 and label scope are all in the proposal but missing or contradicted in NET_JEPA_PLAN.md. Verify all 2026 citations before writing.
11. **Lead with the finding, not the architecture** (Framing A). Title per proposal §0; "JEPA" only if C2 survives its kill criteria.
