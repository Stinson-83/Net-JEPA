# Novelty checks for four Net-JEPA claims (ARCHITECTURE_PROPOSAL §4.10, §4.11)

Scope: the claims are (a) a flow-level JEPA over a host's flows, (b) synthetic mixed-app captures as training augmentation, (c) continued SSL pretraining on unlabelled target-network traffic for domain adaptation, and (d) JEPA applied to network traffic at all. This pass builds on ssl_traffic_models.md and context_multiflow.md and does not repeat them. Searches were run on 2026-11-25. They used web search over arXiv, ACM DL, IEEE, GitHub and USENIX. Google Scholar and dblp were not queried directly; this gap is noted under each question.

Verdict summary:

| Claim | Verdict | Closest prior work |
|---|---|---|
| (a) flow-level JEPA over a host's flows | **Nothing found doing the same.** Close neighbours exist. | netFound swapped-burst detection (within a flow, discriminative); GraphIDS masked reconstruction of flow embeddings on host graphs |
| (b) merged single-app captures as training augmentation | **Close prior art exists** in multi-tab website fingerprinting, where merging single-tab traces into synthetic multi-tab *training* data is standard. Nothing found for app ID with address rewrite and the anti-shortcut motivation. | TMWF (CCS 2023); Guan et al. arXiv 2203.06376; STMWF; FMWF (WWW 2025) |
| (c) continued SSL pretraining on target-network traffic | **Nothing found doing exactly this for traffic.** The generic technique is well known (domain-adaptive pretraining in NLP, test-time training in vision), and traffic UDA/TTA exist with other losses. | UDA for traffic (IEEE 2020, UDAMNTD, LCN 2023); OHCE (TENT-style TTA); SEROA (bandit-based online adaptation) |
| (d) JEPA applied to network data | **Partly pre-empted.** A July 2026 preprint applies JEPA (EMA target, latent MSE) to JA4 TLS/HTTP fingerprints. Nothing found applying JEPA to packet or flow sequences. | Zagidullina and Izquierdo, arXiv 2607.08465 |

## (a) Does any multi-flow / host-level model mask whole flows and predict them from neighbouring flows?

### Takeaway
No source found masks a whole flow and predicts it (in latent space or by reconstruction) from the other flows of the same host for traffic classification. netFound, the main multi-level foundation model, has the flow as its input unit: its only cross-flow signal is a discriminative "swapped burst" task, and it has no EMA target. The nearest graph method, GraphIDS, reconstructs flow embeddings with a masked autoencoder on host graphs, but it targets intrusion detection and predicts in input/embedding space without an EMA target.

### Cited Findings
- **netFound** (arXiv 2310.17025 v5, "netFound: Principled Design for Network Foundation Models"; **preprint**). Its pretraining uses four losses (§3.6). Quotes are from the v5 HTML:
  - masked token reconstruction: 30% of header tokens, "trained to reconstruct original tokens using cross-entropy loss";
  - swapped burst detection: "randomly selected bursts are replaced with ones from a different flow", and "a binary classifier on the pooled flow-level representation detects the swap";
  - burst metadata regression (IAT, bytes, packet count) with L1;
  - burst direction classification.

  Pretraining samples are single flows ("each flow is truncated to a maximum number of bursts (i.e., 12)"). There is no EMA or momentum target encoder and no host-level grouping of flows. The last ~16k characters of the HTML were not read. — [arXiv 2310.17025v5](https://arxiv.org/html/2310.17025v5)
- **Demystifying Network Foundation Models** (Beltiukov et al., arXiv 2509.23089; **preprint**). Analyses netFound and others and describes netFound's tasks as masked tokens plus metadata and order prediction. It reports no flow-masking model — [arXiv 2509.23089](https://arxiv.org/abs/2509.23089)
- **GraphIDS** (Guerra et al., arXiv 2509.16625; the repo says NeurIPS 2025, which is **peer-reviewed if confirmed**). A GNN encoder runs on NetFlow host graphs, with a Transformer masked autoencoder that reconstructs flow embeddings. Flows with high reconstruction error are flagged as intrusions. It reports up to 99.98% PR-AUC and 99.61% macro-F1 on NetFlow benchmarks — [arXiv 2509.16625](https://arxiv.org/abs/2509.16625); [GitHub](https://github.com/lorenzo9uerra/GraphIDS)
- Other graph SSL for flows uses different objectives:
  - Anomal-E: DGI-style, cited in [arXiv 2509.16625](https://arxiv.org/pdf/2509.16625);
  - PPT-GNN: self-supervised link prediction on spatio-temporal NetFlow graphs;
  - graph contrastive sampling for anomaly detection ([MDPI Electronics 15(10):2119](https://www.mdpi.com/2079-9292/15/10/2119));
  - a dual-autoencoder one-class graph anomaly detector ([Springer 2026](https://link.springer.com/article/10.1007/s44443-026-01241-0));
  - SSL for NIDS with a GNN ([arXiv 2403.01501](https://arxiv.org/pdf/2403.01501)).
- A 2026 survey on contextualised NetFlow NIDS says self-supervised graph learning for NIDS "remains underexplored" — [arXiv 2602.05594](https://arxiv.org/pdf/2602.05594)

### Inferences
- The flow-level JEPA claim survives. The honest framing is "the latent, EMA-target counterpart of netFound's swapped-burst and GraphIDS's masked flow-embedding reconstruction, applied to a host's concurrent flows for app classification". GraphIDS should be cited as the closest masked-flow method, and netFound as the closest foundation model.
- GraphIDS is the most dangerous neighbour for a reviewer. It already does "mask flows in a host-graph window and predict them", only by reconstruction and for IDS. The novelty therefore rests on (i) latent prediction with an EMA target versus reconstruction and (ii) app classification with a past-only host context. An ablation of JEPA versus MAE at the flow level would directly answer the obvious review question.

### Gaps
- Graph-JEPA (Skenderi et al.), BGRL and GraphMAE were not searched together with network traffic by name. A graph-JEPA-on-flow-graph workshop paper cannot be ruled out.
- The GNNet, NetAI and Native Network Intelligence workshop proceedings were not browsed directly.

## (b) Is merging single-app/single-tab captures into synthetic mixed TRAINING data already done?

### Takeaway
Yes, in the neighbouring field. In multi-tab website fingerprinting, building multi-tab training and test sets by merging single-tab traces, with random delays and overlap, is a common and long-standing practice. For mobile/desktop app identification, no work was found that uses merged captures as training augmentation. The same holds for the specific motivation of stopping host context from becoming a label shortcut, and for client-address rewriting. Net-JEPA should cite the WF line and claim only the transfer to app ID, the address rewrite, and the anti-shortcut purpose.

### Cited Findings
- **TMWF**, Jin et al., "Transformer-based Model for Multi-tab Website Fingerprinting Attack", ACM CCS 2023 (**peer-reviewed**).
  - The repo says single-tab traces are "partitioned into training and testing (or validation) sets in a 4:1 ratio, used for synthesizing multi-tab traces". `MergeSingleTraces_openworld.py` is described as "Synthesize multi-tab traces through the original single-tab traces".
  - Real multi-tab captures (chrome/tbb realworld) are evaluated separately in `real_openworld.py`.
  - The repo does not give the overlap and delay details.
  - [GitHub TMWF](https://github.com/jzx-bupt/TMWF); [CCS paper](https://dl.acm.org/doi/pdf/10.1145/3576915.3623107)
- **End-to-End Multi-Tab Website Fingerprinting Attack: A Detection Perspective** (arXiv 2203.06376). Per the search snippet, it builds simulated multi-tab traces from single-tab traces with overlap between neighbouring tabs. It also shows that a detector trained only on three-tab data generalises. Peer-review status not verified — [arXiv 2203.06376](https://arxiv.org/pdf/2203.06376)
- **STMWF** (IEEE, 2026). Per the snippet, it builds its dataset by merging single-tab traces with controlled overlap ratios and also collects real multi-tab traffic — [IEEE](https://ieeexplore.ieee.org/iel8/10206/4358835/11395316.pdf)
- **FMWF**, "Beyond Single Tabs: A Transformative Few-Shot Approach to Multi-Tab WF" (WWW 2025, **peer-reviewed**). Per the snippet, it uses data augmentation to generate multi-tab sequences from single-tab traces for training — [DOI 10.1145/3696410.3714811](https://doi.org/10.1145/3696410.3714811)
- The **PGT** repo generates train, validation and test multi-tab sets from single-tab data — [GitHub PGT](https://github.com/nl77-seraph/PGT). The **MMF** paper (Liu and Lin, USENIX Security 2026) uses single-tab support traces against mixed queries — [USENIX](https://www.usenix.org/conference/usenixsecurity26/presentation/liu-lin)
- An early result (arXiv 1512.00524): a k-NN attack trained on single-tab data got 14% TPR on multi-tab traces, and training on mixed single- and multi-tab data raised it to 68%. This is direct evidence that mixed training data matters — [arXiv 1512.00524](https://arxiv.org/pdf/1512.00524)
- **ARES**, Deng et al., IEEE S&P 2023 (**peer-reviewed**), extended as arXiv 2501.12622. Its main closed- and open-world datasets were collected by real multi-tab browsing (Tor Browser and Selenium on 40 cloud servers, 2 to 5 tabs). Only its "dynamic" dataset was built by "randomly sample and combine traffic from different numbers of tabs" — [arXiv 2501.12622](https://arxiv.org/html/2501.12622v1)
- **App-ID side:**
  - MAppPrint (arXiv 2610.22148) avoids multi-app training data and decomposes mixed traffic into single-app problems. It argues that multi-app collection is expensive "due to combination explosion" — [arXiv 2610.22148](https://arxiv.org/pdf/2610.22148)
  - ITC-Net-MingledApp captures real concurrent multi-app traffic rather than merging — [PubMed 42007081](https://pubmed.ncbi.nlm.nih.gov/42007081/)
  - ID2T merges synthetic attack packets into pcaps for IDS datasets. This is a pcap-merging precedent, but not app mixing — [ACM TOPS](https://dl.acm.org/doi/fullHtml/10.1145/3424155)

### Inferences
- "Synthetic mixtures from single-label captures, used for training" is **not novel as a general idea**: WF has done it since at least 2015–2018 and routinely in 2022–2025. The claim should be narrowed to:
  1. app/category classification from pcaps;
  2. a pcap-level merge with a client-address rewrite, so that flows share one host and the host context is truly mixed;
  3. the explicit purpose of breaking the "host context identifies the capture's label" shortcut.

  I found no prior work on (3) specifically.
- ID2T and the WF merge scripts are useful engineering precedents for the merge tool, such as timestamp alignment and random offsets.

### Gaps
- Xu et al. 2018 (multi-tab WF), Yin et al. (TDSC 2021) and Gong et al. were not read. Whether they train on merged traces is unverified.
- The exact overlap and delay procedure in TMWF and arXiv 2203.06376 was not read from the papers themselves.

## (c) Continued SSL pretraining / test-time training / self-supervised DA on unlabelled target-network traffic

### Takeaway
No traffic-classification paper was found that adapts to a new network by continuing the self-supervised pretraining objective on that network's unlabelled traffic. Traffic DA work exists but uses adversarial or distribution-alignment losses (UDA) or entropy-style test-time adaptation. The general technique is well established outside networking, where it is called domain-adaptive pretraining (NLP) or test-time training (vision). The claim is therefore novel only as an application to traffic and should be framed modestly.

### Cited Findings
- **Cross-domain Network Traffic Classification Using UDA** (IEEE, 2020; **peer-reviewed**). A feature transformation adapts marginal and conditional distributions between labelled source traffic and unlabelled new traffic — [IEEE 9016470](https://ieeexplore.ieee.org/document/9016470/)
- **UDAMNTD**, UDA for malicious traffic detection (ACM, DOI 10.1145/3837765; **peer-reviewed**, year not shown in the snippet). Adversarial alignment of labelled source and unlabelled target traffic with a CNN+BiLSTM+attention extractor — [ACM](https://dl.acm.org/doi/10.1145/3837765)
- **Enhancing Encrypted Traffic Classification with Deep Adaptation Networks** (IEEE LCN 2023; **peer-reviewed**). MMD-style deep adaptation — [IEEE CSDL](https://www.computer.org/csdl/proceedings-article/lcn/2023/10223333/1QdFOGN4UPm)
- **CBD** (Sensors 2021): pretraining plus adversarial domain adaptation for encrypted traffic — [PMC8705865](https://pmc.ncbi.nlm.nih.gov/articles/PMC8705865/)
- **OHCE**, "Adaptive encrypted traffic classification via online hash center evolution" (Springer, 2026; **peer-reviewed**). Online test-time adaptation over sliding windows, building on TENT entropy minimisation — [Springer](https://link.springer.com/article/10.1007/s44443-026-00949-3)
- **SEROA** (Liu, Mao, Chuai, Du; arXiv 2611.07550; **preprint**). SSL (masked modelling plus contrastive) is offline only. Online adaptation uses contextual-bandit feedback (QoE, wireless state, allocation decisions), not a self-supervised loss on target traffic — [arXiv 2611.07550](https://arxiv.org/abs/2611.07550)
- **UniAlign** (arXiv 2605.17575; **preprint**) improves robustness under shift explicitly without target data — [arXiv 2605.17575](https://arxiv.org/pdf/2605.17575)
- **Non-i.i.d. traffic** (arXiv 2505.20866; **preprint**): accuracy drops to 44.03% under time shift, and the paper addresses this with invariant features rather than adaptation — [arXiv 2505.20866](https://arxiv.org/pdf/2505.20866)
- **Generic technique:**
  - Test-time training with a self-supervised auxiliary task (Sun et al., ICML 2020) — [PMLR v119](http://proceedings.mlr.press/v119/sun20b/sun20b.pdf);
  - contrastive TTA (AdaContrast, CVPR 2022) — [CVF](https://openaccess.thecvf.com/content/CVPR2022/papers/Chen_Contrastive_Test-Time_Adaptation_CVPR_2022_paper.pdf);
  - domain-adaptive continued pretraining in NLP ("Don't Stop Pretraining", Gururangan et al., ACL 2020) — [arXiv 2004.10964](https://arxiv.org/abs/2004.10964). This citation is from prior knowledge and was not fetched in this pass.

### Inferences
- Net-JEPA's step 3 ("continue JEPA pretraining on unlabelled traffic of the new network, then re-fit the kNN bank") is best described as DAPT/TTT-style adaptation applied to traffic. It is a reasonable contribution, but not a methodological novelty. The defensible claim is: "first to our knowledge to evaluate SSL-objective continuation as a target-network adaptation step for traffic classification, against UDA/TTA baselines".
- Reviewers will expect at least one traffic UDA baseline (adversarial or MMD) and a TENT-style TTA baseline in the adaptation experiment.

### Gaps
- Not checked: "Self-Training Mamba" (source-free DA for encrypted traffic), mentioned only in a search summary with no verified venue. It could be close because source-free adaptation also uses unlabelled target data.
- No direct Google Scholar search for "domain-adaptive pretraining" with "traffic" or "ET-BERT".

## (d) Any JEPA applied to packets, flows or network telemetry?

### Takeaway
One prior work now exists for network data in the broad sense. A July 2026 arXiv preprint applies JEPA, with an EMA target encoder and latent MSE, to JA4-derived TLS/HTTP/SSH fingerprints. It explicitly does *not* model packet or flow sequences. Nothing was found applying JEPA to packet sequences, flows, or multiple flows of a host. Claim (d) as worded ("JEPA applied to network traffic at all") should be dropped or narrowed to "packet/flow sequences".

### Cited Findings
- **Zagidullina and Izquierdo, "Applying JEPA-Style Predictive Learning to JA4-Derived Network Fingerprints"**, Lucerne University of Applied Sciences and Arts, arXiv 2607.08465v1, 9 Jul 2026 (**preprint**). Details from the HTML:
  - **Input:** tokenised JA4/JA4H/JA4S/JA4X subfields (13 subfields), about 397K samples from JA4DB and CIC-IDS-2017.
  - **Training setup:**
    - context encoder plus an EMA target encoder (decay 0.997) and a predictor conditioned on a mask vector;
    - MSE in latent space, with no reconstruction;
    - subfield masking at p = 0.15 and whole-view-group masking at p = 0.30;
    - a 2-layer Transformer with 512-d latent space.
  - **Results:**
    - frozen kNN accuracy 0.922 on the TLS/DNS/SSH protocol-family probe;
    - 0.770 on a TLS-only binary probe;
    - an anomaly pilot on 2.1M enterprise (JA4, JA4H) pairs with worst-class AUC 0.922.
  - **Scope and novelty statement:** "we do not model raw packet or flow sequences". It claims: "To our knowledge, no prior work applies JEPA-style latent prediction to compact protocol fingerprints". It cites no other network-JEPA work.
  - [arXiv 2607.08465](https://arxiv.org/html/2607.08465v1)
- Searches for JEPA with packets, flows, NetFlow, encrypted traffic or intrusion detection returned only non-JEPA traffic SSL: PacketCLIP (contrastive), NetFlowGen (generative), contrastive NetFlow transformers (IFIP Networking 2025), and GraphIDS (MAE) — [PacketCLIP](https://arxiv.org/html/2503.03747); [NetFlowGen](https://arxiv.org/pdf/2412.20635); [IFIP Networking 2025](https://networking.ifip.org/2025/images/Net25_papers/1571127827.pdf)
- PetTC (pairwise *joint embedding* contrastive tensor completion for traffic monitoring) uses "joint embedding" but is contrastive tensor completion, not JEPA — [ResearchGate](https://www.researchgate.net/publication/387010298_PetTC_Pairwise_Joint_Embedding_Based_Contrastive_Tensor_Completion_for_Network_Traffic_Monitoring_Services)
- "JEPA Guided Diffusion … Generative Traffic Forecasting" (arXiv 2609.21379) concerns road/vision traffic, as already noted in ssl_traffic_models.md — [arXiv 2609.21379](https://arxiv.org/pdf/2609.21379)

### Inferences
- arXiv 2607.08465 must be cited. Net-JEPA's claim becomes "first JEPA over packet-metadata sequences and over a host's flows, to our knowledge". The JA4 paper models single static fingerprints from handshake fields. Net-JEPA models temporal packet sequences and multi-flow context, so the distinction is clear and substantive.
- The JA4 paper's kNN-probe evaluation resembles Net-JEPA's kNN head. That is worth a sentence of positioning.

### Gaps
- No direct search of GitHub code (e.g. "jepa pcap", "jepa netflow") and no browsing of the NetAI, GNNet or NNI workshop programs. A small workshop paper or repo could still exist.
- Google Scholar was not queried directly. Coverage relies on web-search indexing of arXiv, ACM and IEEE.
