# Net-JEPA novelty validation: prior-art search for claims (i)–(iv)

Date: 2026-12-14. Inputs:
- `docs/NET_JEPA_PLAN.md`, read in full.
- `reports/Net JEPA novelty and related work.md` and `research_notes/.../novelty_checks.md`, `context_multiflow.md`, `ssl_traffic_models.md`, skimmed.

Method:
- About 30 web searches, mostly in "extended" mode, plus page fetches.
- **Opened** means I fetched the page and read the relevant part.
- **Snippet** means I saw only search-result text.
- **Prior knowledge** means I did not open it in this pass.

Limitations:
- Google Scholar, dblp and the workshop programs were not browsed directly.
- OpenReview blocked automated fetches.
- PDF-only pages could not be text-extracted because no poppler is available here.

## Bottom line

- **No single paper does any of (i)–(iv) exactly as stated.**
- **Every claim has close prior art that the plan does not cite.** The three most dangerous are:
  1. **NetFlow-JEPA** (NeurIPS 2026, NewInML affinity poster). It is a JEPA over *temporal graphs of network flows*: "predicting latent representations of target graph context from observed context". This is the first multi-flow JEPA on network traffic that I found. The plan's JEPA prior-art list omits it.
  2. **GraphIDS** (NeurIPS 2025). It is a two-level model: a GNN produces flow embeddings, and a Transformer masked autoencoder *reconstructs those learned flow embeddings*. The two levels are trained jointly. This is masked latent-space prediction of flow embeddings from co-occurring flows, without an EMA/stop-grad target. The plan's contrast ("reconstruction vs latent prediction") is therefore weaker than it implies.
  3. **NetTTT** (IEEE IoT Journal 13(6), 2026). It does test-time training for encrypted-traffic classification. This directly undercuts "traffic-specific evidence is still thin" and the framing of (iv).
- **Verdicts:**

  | Claim | Verdict |
  |---|---|
  | (i) | NOVEL ONLY IN COMBINATION |
  | (ii) | NOVEL ONLY IN COMBINATION |
  | (iii) | NOVEL ONLY IN COMBINATION (strongest claim) |
  | (iv) | ALREADY DONE as a technique; only the choice of SSL signal is new |

---

## Claim (i): hierarchical JEPA for metadata-only traffic, with the host-level target being the same pooled flow embedding the classifier uses

### Closest prior work

| Work | Status | What it does | Difference from (i) |
|---|---|---|---|
| **NetFlow-JEPA: Temporal Self Supervised Graph Based Network Intrusion Detection** (Batra, Raman, Miglani, Singh, Jain), NeurIPS 2026 NewInML affinity poster. https://neurips.cc/virtual/2026/179933 (opened). OpenReview `qq6TARp3S9` was blocked. | Opened | "Network flows are organized into temporal graphs"; it predicts latent representations of target graph context from observed context; there are no attack labels; frozen linear/MLP probes on NF-CSE-CIC-IDS2018-v3, with cross-dataset NetFlow-v3 transfer. | Single level: NetFlow aggregate records with no packet-level JEPA. The graph is almost certainly IP-based (unconfirmed). The task is IDS, not app ID. EMA and causality are not stated on the page. **It is a multi-flow JEPA on network traffic, so the plan's statement that no published work does latent prediction of flows from other flows is now only true with qualifiers.** |
| **GraphIDS**, "Self-Supervised Learning of Graph Representations for Network Intrusion Detection" (Guerra et al.), NeurIPS 2025. https://arxiv.org/abs/2509.16625v5 (opened; the comments field says "Accepted at NeurIPS 2025") | Opened | An E-GraphSAGE encoder embeds each flow with its local topological context. A Transformer encoder-decoder masked autoencoder *reconstructs those flow embeddings* ("learning global co-occurrence patterns", per the repo README). The two are trained jointly end to end; reconstruction error flags intrusions. | It is hierarchical: flow embedding, then a model over the set of flows. The set-level target is the learned flow embedding itself. That is structurally the same idea as "the host-level target is the pooled flow embedding". Differences: no EMA/stop-grad target, IP graph, NetFlow features, no packet-level SSL, IDS by anomaly score, and no host/past scoping. "Windows of 512" was not verified. |
| **netFound** (arXiv 2310.17025v5). https://arxiv.org/html/2310.17025v5 (opened) | Opened | A hierarchical packet → burst → flow Transformer. Losses: MLM on header tokens, swapped-burst detection (bursts from a *different flow*), burst-metadata L1 regression, and direction prediction. No EMA target. "Uses directional information instead of endpoint IP addresses." | Its hierarchy is intra-flow, and it predicts in input space. It has one cross-flow signal (swapped burst), which is discriminative. Whether ports are excluded is unclear (see the table audit). |
| **MMAE: Mean Masked Autoencoder with Flow-Mixing** (Liu, Fu, Huang, Zhang), arXiv 2603.29537, Mar 2026. https://arxiv.org/html/2603.29537v1 (opened) | Opened | An EMA teacher (momentum 0.96 → 0.99) sees the unmasked flow. The student sees a "FlowMix" sample, in which some tokens are replaced by those of a statistically similar flow in the batch. Losses: L_rec + L_pred + 0.1·L_align, where L_align is cosine to the teacher latent. | An EMA-teacher latent target on traffic already exists, which weakens any "first latent/EMA traffic SSL" phrasing. But MMAE is intra-flow and byte-based (5 packets × 320 B), with no host level. "Cross-flow mixing" means token corruption, not context. |
| **Multi-flow BERT IDS** (Nguyen & Watabe; CoNEXT-SW'22, arXiv 2306.04920 / 2310.17127). https://ar5iv.labs.arxiv.org/html/2310.17127 (opened) | Opened | Treats a flow as a word and a sequence of temporally close flows as a sentence (128 train / 1024 test). MLM on masked flows' features; per-flow benign/malicious. | Input space, bidirectional, not host-scoped, single level. |
| **Graph foundation model for traffic** (Van Langendonck, Castell-Uroz, Barlet-Ros; GNNet@CoNEXT 2024; arXiv 2409.08111). https://arxiv.org/html/2409.08111 (opened) | Opened | Flows and IPs are nodes, with temporal edges ordering flows that share an IP. Self-supervised link prediction; few-shot traffic classification gives +6.87%. | Discriminative, uses IP nodes, single level. |
| **H-JEPA**, hierarchy of action-conditioned JEPAs (Zhang, Terver, Rabbat, LeCun, Balestriero; listed as arXiv 2610.06805) | Snippet | — | Prior use of "hierarchical JEPA" as a term; not traffic. |
| **HiT-JEPA** (trajectories; arXiv 2507.00028, opened abstract) | Opened (abstract) | — | Prior use of "hierarchical JEPA" as a term; not traffic. |
| "Hierarchical JEPA Meets Predictive Remote Control in B5G Networks" (arXiv 2602.07000) | Snippet | Wireless control. | Prior use of "hierarchical JEPA" as a term; not traffic. Reviewers will expect H-JEPA cited for the name. |

### Verdict: NOVEL ONLY IN COMBINATION

What survives:
- A packet-level JEPA (I-JEPA-style masking on metadata sequences) plus a host-level JEPA whose stop-grad EMA target is the *same shared pooled flow embedding* that feeds the classifier.
- Metadata only.
- Per-flow app/category labels.

What does not survive:
- "Hierarchical SSL for traffic" (netFound, YaTC, HF/MLETC multi-level pretraining).
- "Masked prediction of flow embeddings from co-occurring flows" (GraphIDS).
- "JEPA over multiple flows" (NetFlow-JEPA).
- "EMA latent target for traffic SSL" (MMAE intra-flow, Rosetta/BYOL USENIX Sec'23, the JA4-JEPA preprint).

---

## Claim (ii): a past-only, time-conditioned host predictor that predicts a masked flow's EMA latent from the same host's previous 60 s, for per-flow app classification

### Closest prior work

| Work | Status | What it does | Difference from (ii) |
|---|---|---|---|
| **NetFlowGen** (Zhou, Kim, Xu, Rush, Yu), arXiv 2412.20635. https://arxiv.org/html/2412.20635 (opened) | Opened | **Per-IP-address** time series of 1-min aggregated NetFlow features (86 discretised features, 512-min windows). A GPT-style decoder does "predicting the next step of traffic given the history". Frozen-model fine-tuning for early DDoS detection. | It is a per-host, past-only, predictive pretraining, which is the nearest analogue of (ii). Differences: input-space token prediction of aggregates (not latent, not per-flow embeddings); IDS rather than app ID; no time-offset conditioning beyond sequence position. |
| **TrafficScope** (Zhao et al., KDD'25, DOI 10.1145/3690624.3709315) | Venue confirmed via the SMU repository listing; the author PDF returned 404, so method details come from the earlier notes | The context window is symmetric around the flow-of-interest start, so it **includes future** traffic. It is not stated to be host-scoped. Supervised cross-attention fusion. | Not predictive, not past-only, not SSL. |
| **Rezaei, Kroencke, Liu** (IEEE Access 8, 2019; arXiv 1910.02350; abstract opened) | Opened (abstract) | A CNN+LSTM over *adjacent flows* to attribute ambiguous flows, with robustness tested when unrelated flows are mixed in. | Supervised. Past-only versus symmetric could not be verified (PDF not extractable). The closest *per-flow app-ID-with-neighbour-flows* precedent; cite it. |
| **Multi-flow BERT IDS** (above) | Opened | Bidirectional (non-causal) neighbour-flow context. | — |
| **V-JEPA 2-AC; H-JEPA** | Generic | Action-conditioned latent predictors, which the plan itself cites as inspiration. | Generic, not traffic. "Time offset τ as action" is a straightforward transfer. Reviewers may call τ a positional encoding, not an action, because nothing is controlled. |
| **Kitsune/AfterImage** (NDSS 2018) | Prior knowledge, not opened | Past-only, per-host damped-window statistics. | A precedent for causal host context, but hand-crafted and for anomaly detection. |

### Verdict: NOVEL ONLY IN COMBINATION

The specific combination is apparently new:
- past-only;
- host-scoped;
- latent EMA target;
- time-conditioned prediction of an individual flow's embedding, used as context for per-flow app ID.

Each ingredient has precedent:
- causal per-host predictive pretraining: NetFlowGen;
- multi-flow latent prediction: NetFlow-JEPA;
- neighbour-flow app ID: Rezaei 2019;
- action-conditioned latent prediction: V-JEPA 2-AC.

The "world model" label is the weakest part. Unless the paper shows multi-horizon prediction (varying τ) that is actually used, such as early decision or streaming, call it a "time-conditioned, causal host predictor" and drop "world model".

---

## Claim (iii): an anti-shortcut protocol integrated into SSL

The protocol has five components:
- synthetic multi-capture mixtures with client-address rewrite;
- context dropout;
- a GRL source/capture head;
- capture/source probes;
- purity-binned evaluation.

### Closest prior work

**Synthetic mixtures:**

| Work | Status | What it does | Difference from (iii) |
|---|---|---|---|
| **TMWF** (CCS'23). https://github.com/jzx-bupt/TMWF (opened) | Opened | `MergeSingleTraces_openworld.py` "synthesize[s] multi-tab traces through the original single-tab traces", for train and test. | Established in multi-tab website fingerprinting, not app ID. |
| **MMF** (Liu & Lin, USENIX Security 2026) | Snippet | Builds multi-tab training episodes from single-tab traces. | As above. |
| Wang/Goldberg-era k-NN (arXiv 1512.00524) | Snippet | Training on mixed traces raises multi-tab TPR from 14% to 68%. | As above. |
| **ARES** (S&P'23; arXiv 2501.12622) | Snippet | Its main data is real multi-tab browsing; only its "dynamic" set is merged. | As above. |
| **App-ID side:** a UC3M thesis on DNS-based app inference | Search result | Merges traces of three random apps (PCAPdroid captures). | For testing only, as far as the snippet shows. |
| **MAppPrint** (NDSS 2027; arXiv 2610.22148; abstract opened) | Opened (abstract) | Decomposes real mixed traffic; per the earlier notes it simulates NAT by aligning start times. | Not training augmentation. |

**GRL/adversarial invariance:**
- DANN-style traffic UDA exists. This was noted earlier (IEEE 2020, LCN'23, CBD), and a few-shot malicious-traffic paper uses a GRL (Sci. Rep. 2024, snippet).
- SSL plus a GRL domain head exists generically, e.g. AdvDINO (arXiv 2508.04955, snippet). Nothing was found for traffic SSL with a capture/source GRL.

**Shortcut diagnosis:**
- **ShortcutCatcher** (Zhao, Boffa, Vassio, Mellia; Proc. ACM Netw. 4(CoNEXT2), June 2026, DOI 10.1145/3808671; snippet). It does XAI plus cross-scenario closed-loop feature removal, with up to 3× cross-scenario gain.
- **BiasSeeker / "Bias in the Shadows"** (Tsinghua; arXiv 2601.10180; opened). Shortcut-feature detection.
- **"Sweet Danger of Sugar"** and the Graph-JEPA "learns the wrong thing" diagnostic. Probing for identity confounds is an accepted practice.

**Context-purity binning:**
- Nothing found.
- Nearest: TrafficScope's same-class vs other-class κ-context experiment (from the notes).

### Verdict: NOVEL ONLY IN COMBINATION (the most defensible claim)

All the mechanisms are known individually: mixing in WF, GRL/DANN, probes, dropout.

Apparently new:
- using address-rewritten multi-capture mixtures *as the SSL and fine-tuning data for host context*, with the stated aim of breaking the "context ≡ capture label" shortcut;
- the context-purity evaluation axis;
- probing *the context embedding c* for capture identity.

Phrase it as a protocol or methodology contribution. Do not phrase it as a new algorithm.

---

## Claim (iv): label-free adaptation by continuing the same hierarchical SSL objective on target traffic

### Closest prior work

| Work | Status | What it does | Difference from (iv) |
|---|---|---|---|
| **NetTTT: Online Self-Adaptation Inference via Test-Time Training for Encrypted Traffic Classification** (Liu, Song, Hu, Gu, Tian, Jia), IEEE IoT Journal 13(6):12280–12294, 2026, DOI 10.1109/JIOT.2026.3652996. https://api.openalex.org/works/doi:10.1109%2FJIOT.2026.3652996 and the HIT scholar page (both opened) | Opened (both pages) | A hierarchical feature encoder over raw sessions plus a pretrained generic extractor. A lightweight test-time adapter does "unsupervised, layer-wise parameter optimization during inference" under network/protocol drift. Gains 0.08–9.34%. | **TTT for encrypted traffic is published.** The exact test-time loss could not be read from the pages; verify in the full paper whether it is the pretraining objective. Uses raw sessions, not metadata-only. |
| **MADCAT** (Roh, Kaya, Kruegel, Vigna, Hong), arXiv 2505.18734. Opened | Opened | MAE-style test-time training of the encoder under concept drift. | Android malware features, not traffic. Shows that "SSL-objective TTT in security" is known. |
| **Generic** | Prior knowledge | TTT (Sun et al., ICML 2020), TTT-MAE, TTT++ (NeurIPS 2021), DAPT ("Don't Stop Pretraining", ACL 2020). | — |
| **Traffic UDA/TTA with other losses** (from the earlier notes) | From notes | OHCE (TENT-style, 2026) and SEROA (bandit feedback). | Other losses; not SSL continuation. |

### Verdict: ALREADY DONE (as a technique)

Only the choice of SSL signal (the hierarchical host-level JEPA) is new. Present (iv) as an *evaluation* of an established adaptation recipe, with NetTTT, TENT, DANN/MMD and re-centering as baselines. Do not present it as a contribution. The plan already defers it to paper 2, which is the right call.

---

## Audit of the plan's related-work table and prose (papers I opened)

1. **Lens (2402.03646): mischaracterised.**
   - The plan says "Homologous Traffic Prediction between traffic pieces … Masked port digits … pairwise same-source discrimination".
   - In v1, HTP splits *one flow* into two halves and swaps the second half with another flow's. It is a binary same-*flow* vs recombined task.
   - IPs and ports are *reset to 0* (anonymised). They are not "masked port digits".
   - Fix: "intra-flow homology (same-flow halves) discrimination; identifiers zeroed".
   - Later versions are retitled "Lens: A Knowledge-Guided Foundation Model…"; re-check v5.
2. **netFound: partly imprecise.**
   - The "operational context embedding" is per-packet/burst *metadata* (IAT, sizes, direction, positions). It is not host or operational context, so the table wording invites confusion.
   - "Excludes IPs/ports/SNI": IPs and SNI are confirmed excluded. Ports are unclear, because the tokenisation section lists "source port" as an example field.
   - The plan omits the swapped-burst detection task, which uses bursts from another flow. That task is its one cross-flow objective and should be named, then distinguished as discriminative.
3. **GraphIDS: contrast overstated.**
   - It masks and reconstructs *learned flow embeddings* produced by a jointly trained GNN. That is latent-space masked prediction, minus EMA/stop-grad.
   - The real differences are: no EMA target, IP-graph neighbourhood rather than host/past scoping, NetFlow features rather than packet sequences, and anomaly scoring rather than classification.
   - "Windows of 512" was not verified. The NeurIPS 2025 venue is confirmed.
4. **TrafficScope: incomplete.**
   - The table omits the two strongest contrasts: its context window is *symmetric (includes future traffic)*, and its flow-of-interest branch uses raw packet *bytes* (not metadata-only).
   - "Session-based context / uses identifiers" is not clearly supported. The paper describes time-window "contextual traffic" and criticises address-based aggregation.
5. **BERT masked-flow IDS: accurate.**
   - The table is right (128-flow sequences, input-space MLM, not host-scoped, bidirectional).
   - Add that the sequences are grouped by temporal closeness, and that 2306.04920 is a 2-page CoNEXT-SW'22 abstract.
6. **Bianchi et al. (2508.21558): accurate.** Chunk-level, Random Forest, port filtering; "MAppGraph is unable to even create the graphs" on CSTNET-TLS1.3 is verified.
7. **JEPA-on-traffic list: incomplete.**
   - Add NetFlow-JEPA (NeurIPS 2026) and MMAE (EMA teacher, 2026).
   - The JA4-JEPA withdrawal is confirmed: v2 is dated 21 Jul 2026, and the comment says the manuscript "requires substantial revision following further validation".
   - The TNSM 2024 IoT-JEPA paper is confirmed via dblp: An, Yu, He, Li, Chen, Leung, TNSM 21(6):6885–6898.
8. **Adaptation section: incomplete.** It omits NetTTT. "Traffic-specific evidence is still thin" should become "TTT for encrypted traffic exists (NetTTT, 2026); no work uses a host-level JEPA as the TTT signal."
9. **Opening paragraph: needs qualifiers.** "No published work doing host-scoped, past-window, latent-space (EMA-target) prediction of a flow from other flows using only metadata" is still literally true. It must now be qualified with NetFlow-JEPA (multi-flow JEPA, IDS, NetFlow graphs) and GraphIDS (masked flow-embedding prediction).
10. **Identifier-shortcut numbers: verified.** The 60.04 → 85.23 (ET-BERT) and 74.42 → 92.92 (YaTC) figures are in arXiv 2611.07452 §II-B, so the plan's attribution is correct. The earlier report's "verify" list wrongly associated them with "Bias in the Shadows" (2601.10180), which does not contain them.

---

## Recommended rewording of the novelty statement

> To our knowledge, Net-JEPA is the first self-supervised model for **metadata-only** encrypted-traffic classification that couples (a) a packet-level JEPA with (b) a **causal, host-scoped** flow-level JEPA whose stop-gradient EMA target is the same shared pooled flow embedding consumed by the classifier. Prior multi-flow self-supervision either reconstructs flow embeddings or features over IP graphs or flow sequences (GraphIDS; BERT flow-sequence IDS; graph link prediction), predicts per-host aggregates in input space (NetFlowGen), or applies JEPA to NetFlow graphs for intrusion detection (NetFlow-JEPA) or to static fingerprints (JA4-JEPA). None targets per-flow application identification, restricts context to a host's past, or uses a shared flow embedding as the cross-level target.
>
> Our main contribution is a **shortcut-controlled protocol for host context**: SSL and fine-tuning on address-rewritten multi-capture mixtures (adapting the single-tab→multi-tab synthesis of website-fingerprinting work to app ID), context dropout and a capture/source-adversarial head, capture probes *on the context embedding*, and context-purity-binned evaluation on synthetic and real (ITC-Net-MingledApp) mixed traffic.
>
> We additionally evaluate (not claim as novel) test-time adaptation by continuing the hierarchical objective, against NetTTT, TENT and DANN/MMD.

Additional guidance:
- Drop "world model" unless multi-τ prediction is evaluated.
- Do not claim:
  - "first hierarchical JEPA" (H-JEPA, HiT-JEPA);
  - "first multi-flow / graph JEPA on traffic" (NetFlow-JEPA);
  - "first EMA-target traffic SSL" (MMAE, Rosetta's BYOL);
  - "first TTT for traffic" (NetTTT);
  - "first synthetic mixtures" (multi-tab WF).
- Rename the model if possible. "H-JEPA" is LeCun/Balestriero's term, and "Net-JEPA" will read as derivative.

## Papers that must be cited and compared against (priority order)

1. **GraphIDS** (NeurIPS 2025). This is the closest *mechanism*. Make ablation A9 an explicit "host-level masked flow-embedding reconstruction, no EMA (GraphIDS-style)" variant at equal compute, not only packet-level MAE.
2. **NetFlow-JEPA** (NeurIPS 2026 poster). This is the closest *name and idea*. Cite and distinguish it (single-level, NetFlow, IDS, IP graph). Compare if code appears.
3. **TrafficScope** (KDD'25). This is the context-aware baseline, already planned as baseline 6 and A8. Stress its future-including window and byte input.
4. **netFound** (and/or MMAE). This is the hierarchical traffic-SSL foundation model and EMA-teacher traffic SSL baseline. At minimum it is the related-work anchor; ideally use a frozen netFound baseline with identifiers excluded.
5. **NetTTT** (IEEE IoT-J 2026). This is the mandatory baseline or citation for any adaptation claim (paper 2).

Also cite:
- NetFlowGen, for causal per-host pretraining.
- Rezaei et al. 2019, for neighbour-flow app ID.
- TMWF/MMF/ARES, for synthetic mixtures.
- ShortcutCatcher and BiasSeeker, for shortcut detection.
- MAppPrint, for mixed app traffic.
- H-JEPA and V-JEPA 2-AC, for the name and the conditioning idea.

## Sources opened in this pass

- https://neurips.cc/virtual/2026/179933 (NetFlow-JEPA)
- https://arxiv.org/abs/2509.16625v5 and https://github.com/lorenzo9uerra/GraphIDS (GraphIDS)
- https://arxiv.org/html/2310.17025v5 (netFound)
- https://arxiv.org/abs/2603.29537 and https://arxiv.org/html/2603.29537v1 (MMAE)
- https://ar5iv.labs.arxiv.org/html/2310.17127 (BERT flow-sequence IDS)
- https://arxiv.org/html/2409.08111 (graph foundation model, GNNet'24)
- https://arxiv.org/html/2402.03646v1 (Lens)
- https://arxiv.org/html/2412.20635 and https://arxiv.org/abs/2412.20635 (NetFlowGen)
- https://arxiv.org/abs/1910.02350 (Rezaei 2019)
- https://arxiv.org/html/2508.21558v1 (Bianchi inter-flow signals)
- https://arxiv.org/abs/2412.15306 (MIETT: intra-flow multi-instance, not multi-flow)
- https://arxiv.org/abs/2610.22148 (MAppPrint)
- https://github.com/jzx-bupt/TMWF (TMWF)
- https://api.openalex.org/works/doi:10.1109%2FJIOT.2026.3652996 and https://hit.globalimpact.cn/en/publications/netttt-online-self-adaptation-inference-via-test-time-training-fo/ (NetTTT)
- https://arxiv.org/abs/2505.18734 (MADCAT)
- https://arxiv.org/abs/2607.08465 (JA4-JEPA, withdrawn)
- https://arxiv.org/abs/2507.00028 (HiT-JEPA)
- https://arxiv.org/abs/2611.07452 and https://arxiv.org/html/2611.07452 (identifier-shortcut numbers)
- https://arxiv.org/html/2601.10180v1 (BiasSeeker)
- https://arxiv.org/abs/2606.17109 (timestamp-aware spatio-temporal graph contrastive learning for NIDS: contrastive, not JEPA)

Snippet-only: ShortcutCatcher (iris.polito.it), H-JEPA (2610.06805, hyper.ai), the B5G H-JEPA paper (2602.07000), MMF (USENIX Sec'26), AdvDINO, the UC3M DNS thesis, Rosetta (USENIX Sec'23, BYOL on packet lengths), TrafficScope (SMU listing; the author PDF returned 404), and ITC-Net-MingledApp (Mendeley entries: Iraq-Baghdad and Tehran scenarios). "Qom" was not seen, and no Data in Brief article was found.

## Open gaps (re-check before submission)

- NetFlow-JEPA full text: whether it uses an EMA target, causal windows, IP nodes, and whether code exists. OpenReview `qq6TARp3S9` needs a browser.
- NetTTT's exact test-time loss.
- Rezaei 2019 neighbour-flow selection (past-only? same device?).
- GraphIDS window size.
- Workshop proceedings (NetAI'26, GNNet'26, NNI) and the IMC/CoNEXT 2026 accepted lists were not browsed directly.
