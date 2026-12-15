# Net-JEPA: A Hierarchical Host-Context JEPA for Shortcut-Free Encrypted App Classification — Literature Synthesis, Architecture Spec and Execution Plan

Status: **proposal, not built.** Branch `H2-JEPA`, based on `refactor/split-prep-train`
(v2 preprocessing + `docs/ARCHITECTURE_PROPOSAL.md`). Citations and figures below are as
supplied and are being validated; do not quote them before that check is done.

The best architecture for your project is a two-level ("hierarchical") JEPA. A packet-level JEPA with true input masking trains one shared flow embedding. A host-level JEPA then predicts a masked flow's embedding from the metadata-only embeddings of the same host's *past* flows, conditioned on time. The classifier reads exactly those two pretrained outputs, is trained on synthetic multi-capture mixtures with capture/source probes, and adapts to new networks by continuing the same JEPA losses on unlabelled target pcaps. A novelty check found no published work doing host-scoped, past-window, latent-space (EMA-target) prediction of a flow from other flows using only metadata. The individual parts are prior art, so the paper must claim the *combination plus the anti-shortcut protocol*, not "JEPA for traffic".

## TL;DR

- **Build Net-JEPA:** (1) a packet-level JEPA where the context encoder sees *only* visible packets, with length-aware multi-span targets; (2) one shared attention-pooling head that produces the flow embedding used everywhere; (3) a time-conditioned host-context JEPA that predicts a flow's EMA embedding from the host's previous 60 s of flows; (4) hierarchical SupCon with kNN/prototype read-out and kNN-distance open-set rejection; (5) label-free adaptation by continuing the JEPA losses. Use EMA targets plus SIGReg (LeJEPA) as the main collapse guard and VICReg as an ablation.
- **The field's main risk is shortcuts, not model capacity.** The SIGCOMM 2025 "Sweet Danger of Sugar" paper, the IEEE S&P 2025 SoK, and Jerabek, Luxemburk et al.'s 2025 "When Simple Model Just Works" study (arXiv:2506.08655) all show that leakage and redundancy inflate deep models, and that a k-NN on packet sizes/times/directions "can be on par or even outperform more complex methods". Your v1 already showed this (0.997 → 0.753). Every claim must therefore be backed by capture-grouped CV, source/capture probes, deduplication, kNN/GBDT baselines and a real mixed-traffic test (ITC-Net-MingledApp).
- **First paper: claims C1+C2** (host context helps only once the single-app-capture shortcut is removed, and a host-context JEPA is the right way to learn it). Add C3 in low-label/cross-source settings. Defer C4 (adaptation) and nDPI/early-decision extras. Run the PCAPdroid fidelity check on the 5G pcaps and fix bugs 1–4 before any new number is reported.

## Key Findings

### 1. What the literature says about the field you are entering

- **Representation-learning results in encrypted traffic classification are mostly shortcut-inflated.**
  - Zhao, Dettori, Boffa, Vassio and Mellia (SIGCOMM 2025) re-assessed BERT-style traffic models. They found that "the reported successes are heavily influenced by data preparation problems, which allow these models to find easy shortcuts". When such shortcuts are absent, "these models perform poorly". Their own Pcap-Encoder was the only model that produced a useful representation.
  - The same group's ShortcutCatcher (CoNEXT 2026) automates shortcut detection via explainability plus cross-scenario verification. It reports cross-scenario generalisation improvements "up to three times over standard training".
- **Identifiers are the dominant shortcut.**
  - A November 2026 study by Liu, Mao, Chuai and Du (University of Hong Kong), "Understanding Self-Supervised Representation Learning for Encrypted Traffic" (arXiv:2611.07452), found that keeping 5-tuple identifiers on CSTNET raised ET-BERT's Macro-F1 from 60.04% to 85.23%, and YaTC's from 74.42% to 92.92%.
  - The IEEE S&P 2025 SoK (Wickramasinghe, Shaghaghi, Tsudik, Jha) warns that SNI used for labelling becomes a shortcut. It also found that classifiers rely on *session-specific contextual features* and *time-dependent features* as shortcuts. Its Guideline 6 is to focus on encrypted payload *length*, not content.
  - Your hard constraint (no IP/port/SNI/DNS/payload) is therefore exactly right. Your "context" feature is precisely the kind of session-specific signal the SoK flags, which is why C1's anti-shortcut design is essential.
- **Simple baselines are strong because datasets are redundant.**
  - Jerabek, Luxemburk et al. (2025) evaluated a k-NN baseline across 12 datasets and 15 tasks. The baseline uses L1 distance on sizes, inter-packet times and directions of the first ≤30 packets.
  - They found that "most datasets contain over 50% redundant samples (identical packet sequences)", which frequently cross train/test splits.
  - Implication: report a *duplicate-sequence rate across your capture-grouped splits*, and keep kNN-on-raw-metadata in every table.
- **Metadata-only embeddings can transfer.**
  - CESNET's universal embedding function (Luxemburk et al., 2025) pretrains on QUIC domain recognition using packet sizes, inter-packet times and directions of the first 30 packets of CESNET-QUIC22, which has 153 million flows. It then transfers that embedding across tasks.
  - It is supervised (SNI labels), not self-supervised. It is the strongest "metadata-only foundation" prior you must cite and, ideally, use as a frozen baseline.

### 2. JEPA family: what transfers to short, variable-length packet sequences

- **I-JEPA's two essential design decisions are exactly what v2 violates.**
  - The I-JEPA paper states that it "only needs to process visible patches through the context encoder". It also states that "the target blocks are obtained by masking the *output* of the target-encoder, not the input".
  - Multi-block masking is "essential": switching to traditional block masking "reduces ImageNet performance by over 24% top-1".
  - Your bug 1 (attending over masked packets before selecting visible tokens) breaks the first rule. Bug 2 (shifted online view against unshifted target indices) breaks target alignment.
- **V-JEPA / V-JEPA 2 transfer cleanly.**
  - Useful pieces are an L1 latent loss, an EMA target, contiguous temporal "tube" spans, and, in V-JEPA 2, a two-stage recipe.
  - In that recipe, actionless masked pretraining is followed by an *action-conditioned predictor* trained on top of a frozen encoder. V-JEPA 2-AC was post-trained on less than 62 hours of robot video.
  - The networking analogue of "action" is the *time offset/decision horizon* at which you query the host's next flow. This is the basis for the world-model-style host predictor below.
- **Time-series JEPAs work at your scale.**
  - TS-JEPA (Ennadir et al., 2025) masks patches, uses a standard Transformer, and predicts encodings of masked tokens from non-masked ones. It "outperforms both contrastive and autoregressive approaches in the majority of classification tasks", while matching MAE.
  - Lightweight JEPAs with d_model=128 and 4 layers (e.g., SPLICE) are standard.
- **Graph-JEPA is the right template for the set/host level.**
  - Graph-JEPA predicts the latent of a target subgraph from a context subgraph plus positional information, then pools subgraph latents into a graph embedding. Your host level is the same structure: flows play the role of subgraphs and time plays the role of position.
  - A 2026 diagnostic paper ("When Graph-JEPA Learns the Wrong Thing") is a direct warning for you. Its Graph-JEPA passed linear-probe and effective-rank checks while the representation mostly encoded *paper identity*: "86.05% of its variance" went to identity.
  - Your analogue is capture identity. You must measure it, not assume it away.
- **Collapse prevention: LeJEPA/SIGReg is the 2025–26 default.**
  - Balestriero and LeCun's LeJEPA proves the isotropic Gaussian is the optimal embedding distribution for downstream risk.
  - Its SIGReg penalty matches random 1-D projections of the batch embeddings to N(0,1) via an Epps–Pulley characteristic-function test, with linear time and memory. It uses a single trade-off hyperparameter, (1−λ)L_pred + λ·L_SIGReg.
  - The 2026 paper "When Does LeJEPA Learn a World Model?" (arXiv:2605.26379) notes that SIGReg's Gaussianisation is "more robust to non-Gaussian latent variable distributions than whitening".
  - With 29k flows and batch ≈256, keep the EMA target (for stability) *and* add SIGReg on the pooled flow embedding. Run VICReg as the ablation, since v1 already has VICReg numbers.
- **JEPA has barely been applied to traffic.**
  - Izquierdo and Zagidullina (HSLU) applied JEPA to JA4-derived fingerprints in arXiv:2607.08465, though the paper was withdrawn on 21 July 2026 because "the manuscript requires substantial revision following further validation". Those are handshake-derived tokens, which are identifier-like and break under ECH.
  - An, Yu, He, Li, Chen and Leung (IEEE TNSM 21(6), December 2024) use JEPA for IoT web-attack detection.
  - Your own team's June 2026 NetJEPA presentation used intra-flow JEPA: it "is trained self-supervised to predict the latent of a clean flow from a degraded view (RTT shifts, jitter, packet loss) against an EMA target". Its stated limitation was that "host-behaviour features need multiple flows". Net-JEPA is the natural cross-flow extension of that work.

### 3. Host/context-aware classification: closest prior art

| Work | What it uses as context | Learning | Uses identifiers? | Gap Net-JEPA fills |
|---|---|---|---|---|
| TrafficScope (KDD 2025) | Contextual traffic around a flow; wavelet transform; cross-attention fusion of temporal and contextual encoders | Supervised | Session-based context | No SSL on context; no anti-shortcut protocol |
| MAppGraph (ACSAC 2021) / FlowPrint (NDSS 2020) | Graph of destination (IP, port) services per traffic chunk | Supervised GCN / semi-supervised fingerprints | Yes (IP:port nodes) | Breaks under your constraints; MAppGraph could not even build graphs on CSTNET-TLS 1.3 per Bianchi et al. |
| Bianchi, Di Paolo, Spognardi (2025) "inter-flow signals" | Unified time-series "signal" of all flows in a chunk | Supervised, hand-crafted | Port filtering in preprocessing | Chunk-level labels, not per-flow; no learned context |
| netFound (arXiv 2310.17025) | Bursts within one flow; "operational context embedding" | SSL masked tokens | Excludes IPs/ports/SNI | Context is *intra-flow*; no cross-flow prediction |
| GraphIDS (arXiv 2509.16625) | Other flows' GNN embeddings in windows of 512 | SSL reconstruction (MSE), no EMA | Yes (IP graph) | Reconstruction, not host/past-scoped latent prediction |
| BERT masked-flow IDS (arXiv 2306.04920 / 2310.17127) | Neighbouring flows in a 128-flow sequence | Masked input prediction | NetFlow features | Input-space target; not host-scoped or causal |
| Lens (arXiv 2402.03646) | "Homologous Traffic Prediction" between traffic pieces | Discriminative SSL | Masked port digits | Pairwise same-source discrimination, not latent prediction |

**Real mixed-traffic data exists. Use it as your external C1 test.** ITC-Net-MingledApp contains "network traffic data from 36 Android applications, with each capture featuring concurrent traffic from multiple applications and smartphones". It spans several scenarios (e.g., Qom, Iraq) and provides SSL keys for labelling. That is far stronger evidence than synthetic mixtures alone.

### 4. Adaptation, open set, quantification

- **Adaptation.** The classic options are TTT (a shared SSL head at train and test time), TTT-MAE, TENT (entropy minimisation), CoTTA and SHOT; the TTA survey literature frames TTT as the multi-task SSL-head approach. Traffic-specific evidence is still thin. Recent 2026 works (SEROA, OHCE online hash-centre evolution) show the interest, but none uses a host-level JEPA as the adaptation signal. Because your SSL objective *is* the pretraining objective, "continue Net-JEPA on target pcaps" is a principled TTT variant and is easy to compare against re-centering, DANN, MMD and TENT.
- **Drift data.** CESNET-TLS-Year22 provides a year of TLS flows with 30-packet sequences. Abbasi's September 2026 study (arXiv:2609.31141), which used the 25M-flow S subset with 180 services, excluded weeks 1–10 because "the flow exporter was updated in week 10, which changed the packet-sequence distribution", and found only 1.8% of test flows had an exact 30-packet duplicate in their training window. This is a natural "fidelity shift" test, but its 30-packet, partial-feature format requires your availability masks.
- **Open set.** Sun et al. (ICML 2022) showed that kNN distance on *L2-normalised* embeddings is a strong out-of-distribution (OOD) detector, that normalisation is key, and that it pairs well with supervised contrastive training. This matches your cosine-kNN read-out directly.
- **Quantification (app share).** Classify-and-count is biased under prior shift. Adjusted Classify & Count (ACC/BBSE) corrects it using the confusion matrix, and EMQ/SLD re-estimates priors by EM. Both assume p(x|y) is stable, which fails under covariate shift. Report these alongside a pcap-level share error.

### 5. Capture fidelity (PCAPdroid)

PCAPdroid's normal mode "simulates a VPN in order to capture the network traffic without root". It terminates traffic through zdtun, a "minimal TCP/IP stack for the non-root capture". Its developer states that root capture "will exclude any VPNService routing/limitation, so you will get exactly the packets as seen on the network interface". If the 5G Korean captures used VPN mode, packet sizes, segmentation and handshake timing are shaped by the phone-local stack. VLC desktop captures are wire-level. This is a candidate *source shortcut* that could explain part of why single-source classes score high.

## Details: the Net-JEPA Architecture Specification

### Block diagram (data flow)

```
pcap ─► v2 ingest (decap, clean, 5-tuple flows, labels for EVAL ONLY)
        │
        ├─► per-flow tensors: X[64×15] + A[64×15] (availability), H[26], S[20], B[16×4]
        │
        ▼
 ┌──────────────── LEVEL 1: FLOW JEPA ────────────────────────────────┐
 │ Tokeniser: packet tok = Lin(concat(X·A, A)) + idx-pos   [B,64,128] │
 │            + 3 "feature tokens" from H,S,B (masked as units)       │
 │ Mask sampler (per flow, length-aware): ctx idx / tgt spans         │
 │ Context enc E_θ  (sees ONLY visible tokens)  [B,Nv,128]            │
 │ Target enc E_ξ = EMA(E_θ) (sees full clean seq) → select tgt idx   │
 │ Packet predictor g_φ (narrow, 64-d, 2 layers) → L_pkt (L1)         │
 │ SHARED attention pool P (1 query, 4 heads) → z ∈ R^128             │
 │   L_flow: proj(P(E_θ ctx)) ≈ sg P_ξ(E_ξ full)  + SIGReg(z)          │
 └────────────────────────────────────────────────────────────────────┘
        │  z_i for every flow (same function at train/test)
        ▼
 ┌──────────────── LEVEL 2: HOST-CONTEXT JEPA ────────────────────────┐
 │ For target flow i of host h at time t_i:                           │
 │   C_i = { z_j : same host, start ∈ [t_i−60s, t_i), j≠i }, K≤32     │
 │   each z_j + Fourier(Δt_ij, dur_j, log bytes_j)                    │
 │ Set encoder S_ψ (2-layer Transformer, no order pos) → c_i ∈ R^128  │
 │ Host predictor q_ω(c_i, Fourier(τ)) ≈ sg z̄_i (EMA flow embedding)  │
 │   τ = decision horizon / time offset ("action" à la V-JEPA 2-AC)   │
 │ Anti-shortcut: synthetic mixtures, context dropout, GRL source/    │
 │   capture head on c_i, empty-context token, no absolute time       │
 └────────────────────────────────────────────────────────────────────┘
        │  h_i = [ z_i ; γ·c_i ]  (γ learned gate, context dropout p=0.3)
        ▼
 ┌──────────────── LEVEL 3: READ-OUT ─────────────────────────────────┐
 │ Hierarchical SupCon: L_cat + 0.5·L_app  (+0.1·JEPA aux losses)     │
 │ α-centering → cosine kNN (k=5) + class prototypes                  │
 │ Stage 1 category → Stage 2 app-within-category → "unknown" if      │
 │   k-th NN distance > τ_95 (calibrated on held-out captures)        │
 │ Pcap report: flows & bytes per app, ACC/EMQ-corrected shares       │
 └────────────────────────────────────────────────────────────────────┘
        │
        ▼
 LEVEL 4: ADAPTATION — on unlabelled target pcaps, continue L_pkt+L_flow+L_host+SIGReg
 (LayerNorm + P + S_ψ trainable, small LR), re-centre, re-embed kNN bank.
```

### Why each block is intuitively right

- **Input-level masking (fixes bugs 1–3).** The prediction task is non-trivial only if the context encoder cannot see the targets. This is I-JEPA's core rule. Predicting packet *spans* rather than single packets forces the model to infer request/response rhythm (e.g., the video-conferencing near-symmetric cadence vs VoD's downlink bursts) instead of interpolating neighbours.
- **One shared pooling head.** v1's biggest gain (+5 pts) came from aligning the JEPA loss with the pooled output that the classifier uses. Net-JEPA makes that structural: P is trained by L_flow *and* supplies the host-level targets *and* feeds the classifier. There is no untrained path, which closes the "fusion/context encoder trained but unused" mismatch.
- **Host-context JEPA instead of hand-crafted host stats.** Hand-crafted P stats encode capture position (P_valid) and DNS/background counts, which are shortcuts. A learned set encoder over *flow embeddings*, trained to predict what flow the host emits next, captures "what else this host is doing" in the same semantic space. This is the latent analogue of FlowPrint/MAppGraph co-occurrence, without identifiers.
- **Time conditioning ("world model").** Conditioning the host predictor on τ makes the predictor a small latent dynamics model of host activity, which supports early decisions (N=8/16/32 packets) and streaming use.
- **Anti-shortcut training.** Context is the most capture-identifying signal you have, as the SoK warns about session-specific features. Synthetic mixtures break the "all flows in a capture share one label" shortcut. The GRL head and the probes measure and reduce what is left.

### Masking strategy for short, variable-length flows (concrete)

For flow i with true length L_i (5–64):

- **Number of target spans M:** 1 if L_i < 12; 2 if 12 ≤ L_i < 32; 3 if L_i ≥ 32 (optionally 4 for L_i = 64).
- **Span length:** round(U[0.10, 0.20]·L_i), minimum 1. Spans may not overlap.
- **Total target fraction:** 25–40% of L_i. Resample if the total is outside this range.
- **Context:** all non-target valid positions, minus an extra random 0–10% "packet-loss" drop. Dropped packets become *invisible*; they are never deleted or shifted. Enforce ≥4 visible tokens.
- **Feature tokens (H, S, B):** each is masked as a unit with p=0.25 and is never a prediction target. H/S/B must be computed from the *full* flow, so they leak target-span information. Default: do not feed H/S/B into the context encoder during pretraining, and only add them at fine-tuning; ablate.
- **Augmentations:** gap rescale 0.5–1.5× and jitter are applied to the *context view only*. Targets are always the clean sequence at *original indices*. The predictor receives original-index position embeddings, so alignment is exact.
- **Implementation:** sample masks per sample on the main process (GPU) or with per-worker seeded `np.random.default_rng(base_seed + worker_id + epoch*1000)`. This fixes bug 4. Represent masks as index tensors plus key-padding masks, so short flows never predict padding (bug 3).

### Tensor shapes (batch B=256 flows; host batch Hb=64 hosts)

| Tensor | Shape | Notes |
|---|---|---|
| X, A | [B, 64, 15] | A = availability (1 if field observed) |
| packet tokens | [B, 64, 128] | Lin(30→128) + index pos-emb |
| context tokens (gathered) | [B, Nv_max, 128] + pad mask | Nv_max = max visible count in batch |
| target selection | [B, Nt_max] indices + pad mask | per-sample, < L_i |
| predictor in/out | [B, Nv_max+Nt_max, 64] → [B, Nt_max, 128] | mask tokens + target pos |
| z (pooled) | [B, 128] | L2-normalised for kNN; raw for SIGReg |
| host context set | [Hb, K≤32, 128+16] | z_j ⊕ Fourier time features |
| c (set output) | [Hb, T≤8, 128] | T target flows per host sampled |
| host prediction | [Hb, T, 128] | vs sg EMA z̄ of the same flows |

### Losses and weights

- **Pretraining (Phase 1):** L = L_pkt + 1.0·L_flow + λ_s·SIGReg(z). L_pkt is L1 on LayerNorm'd targets. L_flow is cosine distance between projected online pooled context and EMA pooled full view. Tune λ_s ∈ {0.02, 0.05, 0.1}; SIGReg uses 512 random projections.
- **Host stage (Phase 2):** L = L_pkt + L_flow + 0.5·L_host + λ_s·SIGReg([z; c]) + 0.1·L_GRL(source, capture | c).
- **Fine-tune (Phase 3):** L = SupCon_cat + 0.5·SupCon_app + 0.1·(L_pkt + L_flow + L_host). Use source-balanced and capture-balanced sampling, context dropout p=0.3, and the "empty context" token for 20% of samples.

### Hyperparameters for ~29k flows / 111 captures (starting point)

- **Encoder:** d_model=128, 4 layers, 4 heads, FFN 256, dropout 0.1.
- **Predictor:** 64-d, 2 layers. Narrow predictors follow I-JEPA practice and keep the encoder doing the work.
- **Optimiser:** AdamW, lr 5e-4 (pretrain) / 1e-4 (fine-tune), weight decay 0.05, cosine schedule, 10-epoch warm-up.
- **EMA momentum:** 0.996 → 1.0 (cosine).
- **Epochs:** Phase 1 100–150; Phase 2 60 (flow encoder frozen for the first 20); Phase 3 60–120 with early stopping on validation captures.
- **Host window and sampling:** W=60 s past-only; K≤32 context flows; T≤8 targets per host.
- **Compute estimate (my estimate, not measured):** 29k × 64 tokens is tiny, so one Phase-1 epoch should take seconds on a consumer GPU (T4/RTX 3060 class). A full 5-fold × 3-seed × ~12-ablation grid is plausibly ~1–2 GPU-days. Measure this on Phase 1 before committing.

### Mapping onto the v2 codebase (fix list)

1. **Bug 1 (leakage):** split `TemporalEncoder.forward(x, idx_visible, pad_mask)`. Gather visible tokens *before* any attention. Unit test: perturbing masked packets must leave context outputs bit-identical.
2. **Bug 2 (misalignment):** delete the shift-left drop augmentation and replace it with the "invisible drop" described above. Unit test: target indices map to the same packet ids in both views.
3. **Bug 3 (padding targets):** masks come from per-sample L_i, not the batch median. Assert `tgt_idx < L_i`.
4. **Bug 4 (identical augmentations):** add `worker_init_fn` and per-worker `default_rng`, or move masking to the GPU in the training step.
5. **Path mismatch:** replace `forward_downstream` with `embed(flow) = P(E(flow))` and `context(host, t) = S(C)`. The classifier consumes `[z; γc]`. Delete the raw concat of S, H, P, B from the embedding head, or turn them into feature tokens inside E so that they are pretrained.
6. **Shortcuts:**
   - Delete P_valid and any time-since-capture-start feature.
   - Exclude DNS/background flows from context sets by default; ablate including them.
   - Simulate cold start by randomly truncating context during training.
7. **Synthetic mixtures:**
   - Merge 2–4 captures from *different* categories and, where possible, different sources.
   - Align them to a common relative start with a random offset and rewrite the client address.
   - Recompute flows and contexts after merging, at train *and* test time, using one shared function.
   - Bin test results by context purity (fraction of context flows sharing the target's label).

### Evaluation protocol (minimum publishable set)

- **Splits:** repeated StratifiedGroupKFold by capture (5 folds × 3 repeats). Report mean ± bootstrap 95% CI resampling *captures*. For pairwise model comparisons, use the Nadeau–Bengio corrected resampled t-test, because folds share training data.
- **Hygiene table (reported first):**
  - (a) duplicate packet-sequence rate within/between splits;
  - (b) linear source probe and capture probe on z and on c (lower is better);
  - (c) "label-shuffled context" control, where c comes from a random other host;
  - (d) PCAPdroid fidelity check results.
- **E-protocols to keep in paper 1:**
  - E1 grouped CV;
  - E2 leave-one-source-out on *shared* classes only (VoD, video conferencing, metaverse; single-source classes cannot be evaluated this way);
  - E3 synthetic-mixture test with purity bins;
  - E4 external mixed test on ITC-Net-MingledApp (category-mapped, label-free pretraining allowed);
  - E5 open set (leave-one-category-out, AUROC/FPR@95 with the kNN distance);
  - E6 low-label (1/5/10% labelled captures);
  - E7 pcap-level app-share error (classify-and-count vs ACC vs EMQ).
- **Defer:** nDPI comparison, early decision, few-shot new apps, CESNET-TLS-Year22 drift, and full C4 adaptation.

### Ablation table (each run on identical folds/seeds)

| # | Variant | Tests |
|---|---|---|
| A0 | Full Net-JEPA | — |
| A1 | Context encoder attends over all packets (v2 bug) | leakage cost |
| A2 | Single random-token masking vs multi-span | masking design |
| A3 | No L_flow (pooling not pretrained) | shared-pool claim |
| A4 | SIGReg → VICReg; → EMA only | collapse choice |
| A5 | No host JEPA; c from hand-crafted P stats | C2 |
| A6 | Host JEPA, no synthetic mixtures | C1 shortcut |
| A7 | No GRL / no context dropout | anti-shortcut parts |
| A8 | Context from cross-attention fusion (TrafficScope-style, supervised) | context-integration choice |
| A9 | MAE (input reconstruction) at equal compute | C3 pretext choice |
| A10 | SupCon/SimCLR contrastive pretraining at equal compute | C3 pretext choice |
| A11 | Random init, same fine-tuning | does SSL matter |
| A12 | H/S/B fed to context encoder in pretraining | feature-token leakage |

### Baselines

1. kNN (L1) on raw first-N sizes/IPTs/directions (the Jerabek/Luxemburk "input-space" baseline).
2. LightGBM/XGBoost on S+H+B.
3. Supervised Transformer (same encoder, no SSL).
4. Random-init encoder + kNN.
5. CESNET universal embedding (frozen) + kNN.
6. TrafficScope (official repo), fed metadata-only context.
7. One byte-level model (e.g., YaTC or ET-BERT) with identifiers masked, explicitly to show the shortcut gap.

## Recommendations

1. **Week 0–1: run the checks before training anything.**
   - Inspect the 5G pcaps' link type (raw-IP vs Ethernet/cooked) and any PCAPdroid trailer.
   - Look at the max segment size distribution, the presence of super-segments larger than the MTU, and TCP handshake RTT distributions per source.
   - Compute the cross-split duplicate-sequence rate.
   - Train a source probe on raw S/H features. If it is near-perfect, the source confound dominates and must be stated as a limitation.
2. **Week 1–2: fix bugs 1–4 and the path mismatch.** Re-run v1's best configuration in the v2 pipeline and record the new honest baseline (it may drop).
3. **Week 2–4:** Phase 1 (flow JEPA + shared pool + SIGReg) vs MAE vs contrastive vs random init, at equal compute.
4. **Week 4–6:** synthetic-mixture generator and Phase 2 host-context JEPA, with probes and purity bins.
5. **Week 6–8:** Phase 3 hierarchical SupCon, open-set thresholds and quantification. Run the ITC-Net-MingledApp external test.
6. **Week 8–10:** full ablation grid, CIs and paper 1 write-up ("Context without shortcuts").
7. **Later (paper 2):** C4 adaptation (continue Net-JEPA vs re-centering/DANN/MMD/TENT/SHOT) on CESNET-TLS-Year22 and cross-network splits, early decision, nDPI.

**Novelty statement (what you can claim, against named prior art):**
- (i) A *hierarchical* JEPA for metadata-only traffic, in which the host-level target is the same pooled flow embedding the classifier uses. netFound's SSL stays intra-flow; GraphIDS reconstructs embeddings, without an EMA target, over an IP graph; the BERT masked-flow IDS predicts in input space; Lens's HTP is pairwise discrimination.
- (ii) A *past-only, time-conditioned* host predictor (world-model style, inspired by V-JEPA 2-AC) for per-flow app classification. TrafficScope's context is supervised and not predictive.
- (iii) An anti-shortcut protocol integrated *into* SSL: synthetic mixtures, context dropout, GRL, capture/source probes, and purity-binned evaluation.
- (iv) Label-free adaptation by continuing the same hierarchical objective.
- Do **not** claim "first JEPA for traffic" (the since-withdrawn JA4-JEPA preprint and the TNSM 2024 IoT JEPA exist) or "first context-aware classifier" (TrafficScope, FlowPrint, MAppGraph and inter-flow signals exist).

## Caveats

- **Novelty check is not exhaustive.** It covered web/arXiv search and did not systematically sweep all SIGCOMM/IMC/NDSS/USENIX proceedings. Re-check before submission, especially for 2026 CoNEXT/IMC papers.
- **The host-context gain may vanish.** On single-app captures, context equals the label, so any gain there is suspect by construction. On real mixed traffic, context purity is unknown. If the host JEPA does not beat "no context" on E3/E4 at matched shortcut controls, report that as a finding. A negative C1 with clean controls is still publishable at a measurement venue.
- **Source confound cannot be fully removed** while 4 of 8 categories are single-source. Restrict causal claims to shared classes, and treat single-source per-class F1 (e.g., 0.974 online gaming) as an upper bound, not as evidence.
- **SIGReg's advantage is unproven at this scale.** Evidence for it comes from vision at much larger scale. VICReg and EMA-only are kept as ablations for this reason.
- **Compute and timeline figures are estimates.** Measure Phase-1 epoch time first.
- **PCAPdroid fidelity is an open question.** If the 5G data turns out to be VPN-mode, either restrict cross-source comparisons or add a "fidelity" availability flag and test robustness explicitly. Do not silently pool it with the wire-level data.
