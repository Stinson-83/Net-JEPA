# Context-aware, multi-flow, host-level and mixed-traffic classification: prior work vs the Net-JEPA context design

Scope: how prior work uses information beyond one flow, what it found, and whether Net-JEPA's design is new. Net-JEPA's design (ARCHITECTURE_PROPOSAL §4.7, §4.11; PREPROCESSING_V2 Step 6) has five parts: a past-only same-host context set encoded as flow tokens, cross-attention fusion, a flow-level JEPA that predicts a masked flow's embedding from the host's other flows, synthetic mixed-app training captures with client-address rewrite, and a per-pcap app-distribution report.

Status labels: **[peer-reviewed]**, **[preprint]**, **[accepted, preprint version read]**. Research cut-off: 2026-11-25. Where a detail comes from my own reading of a PDF, the section is named.

## Q1. TrafficScope (Zhao et al., KDD 2025): what context, past-only or not, dynamic-context and robustness results

### Takeaway
TrafficScope's "context" is not a set of same-host flows. It is a packet-length time series taken from a window *centred* on the target flow's start time, so half the window is in the future. That series is aggregated at ms, s and min scales, turned into a wavelet spectrogram, and fused with the target flow's raw-byte Transformer through cross-attention. It is therefore not past-only, it is not grouped by host, and it is not a learned set of flow embeddings. Its "dynamic context" test injects up to 5 flows of other classes, and accuracy falls by about 3.7 points.

### Cited Findings
- **Venue and authors.** Ziming Zhao, Zhuoxue Song, Zhaoxuan Li, Jiongchi Yu, Tingting Li, "Towards Context-Aware Traffic Classification via Time-Wavelet Fusion Network", KDD '25 (Toronto), pp. 2089–2100, DOI 10.1145/3690624.3709315. Code is on Zenodo (10.5281/zenodo.14699123). **[peer-reviewed]** — [author PDF](https://ttfish.netlify.app/content/Papers/KDD25.pdf); [SMU repository](https://ink.library.smu.edu.sg/sis_research/10304)
- **Problem framing.** The paper defines the model as Ω(x⁽ⁱ⁾, ctx⁽ⁱ⁾), where ctx⁽ⁱ⁾ is "the contextual flows of the i-th sample". The unit of classification is a bidirectional 5-tuple flow. — [PDF §3.2](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **How the context is built (§4.3).** Contextual representations "are generated from the contextual packet length sequence of FoI [flow of interest]". The series is aggregated every τ seconds over G points, with "T_start = t_FoI − G/2·τ … T_end = t_FoI + G/2·τ. That is, (ctx) … corresponds to the packets from T_start to T_end." The window is **symmetric around the flow start, so it includes future traffic**. The paper does not state that context is restricted to the same host or IP. It describes "contextual traffic", and it criticises the baseline HyperVision for aggregating flows "based on addresses" because "attackers will deploy botnets and change IP configuration". — [PDF §4.3, §5.2](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **Wavelet and fusion details.** A continuous wavelet transform produces a spectrogram, Norm(log2‖W_x(a,b)‖), that serves as the context feature matrix (C_wt = 128 coefficients × G = 128 points per scale). The three scales are ms, s and min. A Transformer encodes the spectrum, and a cross-attention Transformer fuses it, with queries taken from the temporal FoI representation and keys and values from the wavelet context. The FoI branch uses the first 64 packets and the first 64 bytes of each. The paper's motivation is that "traffic contexts within the same category exhibit similar patterns in the wavelet domain" despite non-stationarity. — [PDF §2.2, §4.3–4.4, §5.1](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **Datasets and split.** CIC-IDS2017/2018, CrossNet2021 (20 desktop apps, 2 scenarios), ISCXVPN2016 and CIC-InvesAndMal2019. The split is "train : test = 8 : 2"; no grouping by capture or host is described. — [PDF §5.1](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **Dynamic-context experiment (Table 2, IDS dataset).** The authors add κ context flows of a *different* category from the FoI, with a control that adds κ flows of the *same* category. Same-category additions: AC 98.65 → 98.73 and F1 92.46 → 92.84 at κ = 5. Different-category additions: AC 98.65 → 94.92 and F1 92.46 → 89.30 at κ = 5. The authors conclude that "even if mix different types of traffic into context, the performance … will not be greatly affected". — [PDF §5.4, Table 2](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **Other robustness tests.**
  - With "similar intra-flow features" the model stays stable.
  - Under label noise (error-label probability p) it degrades less than the baselines.
  - Retransmission causes an average drop of 2.29% in precision and 2.72% in recall.
  - Packet loss from 0 to 50% lowers recall from 92.66% to 75.29%.

  — [PDF §5.4](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **Ablation.** Removing the temporal branch (TrafficScope/t) or the context branch (TrafficScope/c) hurts on all four datasets; the numbers are in Fig. 8a. Using all three scales is best. The choice of mother wavelet changes F1 by less than 1%. — [PDF §5.3](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **Cross-dataset (Table 4).** C17→C18: TrafficScope AC 91.20. nonVPN→VPN: 90.13. ScenA→ScenB: 94.35. Baselines mostly reach 32–73. With only the context drifted, the scores are 96.91, 95.73 and 95.02; with only the FoI drifted, 98.31, 97.16 and 97.96. — [PDF §5.6](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **Stated limitations.** The unit is a flow, so the method is "unsuitable for scenarios where network flows are inseparable, such as Tor". The paper does not discuss context-induced label leakage or single-app captures. — [PDF §6](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **Its own related work.** It says that MT-FlowFormer "only considers randomly introducing an additional flow for feature enhancement", and that PEAN and YaTC are intra-flow only. — [PDF §7](https://ttfish.netlify.app/content/Papers/KDD25.pdf)

### Inferences
- Net-JEPA's context differs from TrafficScope's in four ways:
  1. It is causal: past-only, or past-plus-concurrent truncated at t_obs.
  2. It is grouped by host. TrafficScope's window is time-only and appears to cover whatever traffic the capture holds.
  3. It is a set of learned per-flow embeddings, not an aggregate length signal.
  4. It is trained with mixing so that context cannot act as a label shortcut.

  The fusion mechanism (cross-attention from flow tokens to context tokens) is essentially the same as TrafficScope's. Net-JEPA's text already says it is "closer to TrafficScope's flow-in-context design", so fusion should not be claimed as new.
- In TrafficScope's datasets, most context comes from the same capture and class. Adding same-class context *helps* and adding other-class context *hurts* (−3.7 points AC at κ = 5). That pattern is consistent with context acting partly as a class-prior shortcut, which is exactly Net-JEPA's concern. The paper reads the result as robustness. The 8:2 random split and the symmetric (future-including) window make that reading weaker.

### Gaps
- Whether TrafficScope restricts the context window to the FoI's host or IP could not be confirmed from the PDF text; the paper does not say. The Zenodo code would settle it, but it was not inspected.
- Exact Fig. 8a ablation numbers were not extractable from the PDF text (they are a figure).

## Q2. FlowXpert (Zha et al., arXiv 2509.20861): host features and leakage handling

### Takeaway
FlowXpert is a **[preprint]** on binary benign/malicious detection on MAWI, not app classification. It adds four per-source-IP count features that closely match Net-JEPA's P vector. It gives no time window, no past-only rule and no group-aware split, and its weekly generalization collapses.

### Cited Findings
- **Paper.** "FlowXpert: Context-Aware Flow Embedding for Enhanced Traffic Detection in IoT Network", by Chao Zha, Haolin Pan, Bing Bai, Jiangxing Wu and Ruyun Zhang. arXiv, 25 Sep 2025, cs.CR; no venue listed. **[preprint]** — [arXiv abs](https://arxiv.org/abs/2509.20861)
- **Name collision.** A different KDD '25 paper with the same name is about LLM troubleshooting workflows and is unrelated. — [slides](https://luoyu100.github.io/assets/slides/slides-KDD25-FlowXpert.pdf)
- **Features (Table I, "FlowVision" extractor).**
  - Nine flow-level features: protocol, flow_dur, iat_mean, iat_std, fin_num, syn_num, rst_num, pkt_num, pkts_per_sec.
  - Four contextual features about the *same source IP*: num_s_port (distinct source ports), num_d_ip (distinct destination IPs), num_d_port (distinct destination ports) and con_per_sec (connections per second).
  - The aggregation window, and whether it is past-only, are not stated.
  - The abstract claims time and length features are removed, but Table I keeps duration, IAT and pkts/s, which is inconsistent.

  — [arXiv HTML](https://arxiv.org/html/2509.20861v1)
- **Training.** Embeddings are trained with DBSCAN clustering plus contrastive learning. — [arXiv abs](https://arxiv.org/abs/2509.20861)
- **Leakage handling.** The paper says IPs and ports were excluded and "potential associated cheating behaviors were explicitly avoided" but does not say how. The split is a random 3-fold, 2:1 "cross-test" over flows, with no host or capture grouping. — [arXiv HTML](https://arxiv.org/html/2509.20861v1)
- **Results.**
  - Mar 1 2021, in-distribution: malicious recall about 94.3% and benign recall about 99.8%.
  - Ablation of the context features: malicious recall 90.22 → 94.34 and F1 93.63 → 96.67.
  - Generalization to later weeks: the 2021 model reaches malicious recall 43.65 / 47.09 / 47.91%, with malicious precision 10.81% on Mar 22. The 2023 model reaches 69.30 / 54.07 / 9.25%.
  - The text and the table disagree on some of the 2023 numbers.

  — [arXiv HTML](https://arxiv.org/html/2509.20861v1)

### Inferences
- FlowXpert's context features are almost the same as Net-JEPA's hand-crafted P (distinct server IPs, server ports and client ports, plus new flows/s). P is therefore not new as a feature. Net-JEPA's added value is its explicit past-only window, P_valid, and the rule that identifiers may only be counted.
- The large in-distribution gain and the collapse across weeks fit a host-identity or capture shortcut. The paper does not test this.

### Gaps
- The FlowXpert paper gives no window length and no causality rule.
- No code repository was found.

## Q3. Graph-based and multi-flow methods; session / "flow bundle" app identification; flow-set-level self-supervision

### Takeaway
"An app opens a characteristic set of connections" is well established. FlowPrint (2020), MAppGraph (2021), FG-Net (2022), Rezaei et al. (2019) and MAppPrint (2026) all classify a *time window of a device's flows* as one unit. Most of them classify the whole window or graph, not each flow conditioned on the others. Many "graph" methods (TFE-GNN, GraphDApp, Huoh et al.) build graphs *inside one flow* and are not context methods at all. No prior work was found that pretrains by predicting a masked flow's *embedding* from the same host's other flows in a JEPA or EMA-target style. The closest work is GraphIDS (a masked autoencoder over windows of flow embeddings, used for intrusion detection) and a flow-graph link-prediction foundation model.

### Cited Findings
**Multi-flow and device-window classifiers (the context is the other flows)**
- **FlowPrint** (van Ede et al., NDSS 2020) **[peer-reviewed]**.
  - Semi-supervised app fingerprinting from temporal correlations between destination clusters within a time window. It uses traffic graphs and Jaccard similarity.
  - Its data was collected with apps "executed one at the time".

  — [NDSS PDF](https://www.distributed-systems.net/my-data/papers/2020.ndss.pdf); [Semantic Scholar](https://www.semanticscholar.org/paper/FlowPrint:-Semi-Supervised-Mobile-App-on-Encrypted-Ede-Bortolameotti/f9296d55d45c2ce271155f5aa818058fc24dea0b)
- **MAppGraph** (Pham et al., ACSAC 2021) **[peer-reviewed]**.
  - Graph and labelling:
    - One graph covers a device's traffic in T_window = 5 min.
    - The nodes are (server IP, port) tuples contacted by the app, and the edges are weighted by cross-correlation of communication.
    - The graph is classified with a DGCNN.
    - Collection was one app per device ("only one app … is in use. All the traffic generated from the mobile device is labeled with the in-use app"). Devices were told apart by IP.
  - Results:
    - 101 apps, more than 30 h each.
    - Graphs come from sliding 5-min windows with **3-min overlap**, then are "randomly split" into train and test.
    - It is up to 20% better than prior methods.
    - Accuracy falls by 7% when the window shrinks from 5 to 1 min.

  — [ACSAC author manuscript](https://acris.aalto.fi/ws/portalfiles/portal/68131453/ACSAC2021.pdf); [ACM DL](https://dl.acm.org/doi/10.1145/3485832.3485925)
- **FG-Net** (Computer Networks 2022, DOI 10.1016/j.comnet.2022.109309) **[peer-reviewed]**.
  - Builds a "flow relationship graph" (FRG) that embeds raw packet information and inter-flow relationships, and turns app fingerprinting into graph representation learning.
  - It claims gains on traffic with about 18% "common" (shared) flows, and +5.5% on updated app versions without retraining.
  - In MAppPrint's third-party comparison, FG-Net drops from 84.0% precision on app-specific traffic to 55.7% on shared CDN (*.cloudfront.net) traffic.

  — [GitHub](https://github.com/jmhIcoding/fgnet); [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1389128622003577); [MAppPrint](https://arxiv.org/pdf/2610.22148)
- **Rezaei, Kroencke, Liu, "Large-scale Mobile App Identification Using Deep Learning"**, IEEE Access 8 (2019) **[peer-reviewed]**.
  - 80 apps, with 84–98% accuracy from the first few packets.
  - It finds "ambiguous flows" from shared modules (ads, analytics) and adds a CNN+LSTM over *adjacent flows* to attribute them.
  - It claims robustness when "unrelated flows may appear in adjacent flows". No numbers were visible on the abstract page.
  - This is per-flow classification conditioned on neighbouring flows, the closest early analogue to Net-JEPA's context.

  — [arXiv](https://arxiv.org/abs/1910.02350)
- **MAppPrint** (Duan et al., arXiv Oct 2026, accepted to NDSS 2027) **[accepted, preprint version read]**.
  - Graph: a "Traffic Behavior Correlation Graph" whose nodes are unit behaviours (bursts of same-direction packets, 12-dimensional features). Edges are sequential (within a flow), triggering (between non-overlapping flows) or concurrent (between overlapping flows), over a window w_t of 5–60 s.
  - Classifier: supervised GAT one-vs-rest. Gains are 4.9–5.8% over MAppGraph and FG-Net on single-app datasets, and 6.9–7.6% on ambiguous (SIM-APP) traffic.

  — [arXiv abs](https://arxiv.org/abs/2610.22148); [HTML](https://arxiv.org/html/2610.22148v1)
- **HyperVision** (NDSS 2023), cited by TrafficScope as a baseline. It captures "flow interaction patterns represented by the graph's structural features" for unsupervised malicious-traffic detection. TrafficScope reports that it is not robust to IP changes. — [TrafficScope PDF App. B.2](https://ttfish.netlify.app/content/Papers/KDD25.pdf)

**Graphs inside one flow (not context)**
- **TFE-GNN** (Zhang et al., WWW 2023) **[peer-reviewed]**. Byte-level traffic graphs per flow; header and payload dual embedding; cross-gated fusion. — [arXiv 2307.16713](https://arxiv.org/abs/2307.16713v1); [dblp](https://dblp.org/rec/conf/www/ZhangYXLMLL23)
- **GraphDApp** (IEEE TIFS vol. 16, 2021) **[peer-reviewed]**. Uses Traffic Interaction Graphs and GNNs to identify decentralized apps, tested on flows of 1,300 DApps. I believe the graph is per flow (packets and bursts as nodes), but I did not verify this from the full text. — [Stevens record](https://researchwith.stevens.edu/en/publications/accurate-decentralized-application-identification-via-encrypted-t/)
- **Huoh, Luo, Li, Zhang, "Flow-based Encrypted Network Traffic Classification with GNNs"** (IEEE TNSM 2022) **[peer-reviewed]**. "Within a network traffic flow, each packet is mapped to a node"; edges follow the order of packets. — [NSF PAR PDF](https://par.nsf.gov/servlets/purl/10391441)

**Self-supervision at flow-set or graph level**
- **Van Langendonck, Castell-Uroz, Barlet-Ros, "Towards a graph-based foundation model for network traffic analysis"** (GNNet @ CoNEXT 2024 workshop) **[peer-reviewed workshop]**. Flow-level dynamic spatio-temporal graph pretrained with self-supervised **link prediction**. Few-shot fine-tuning is +6.87% on average over training from scratch, across intrusion detection, traffic classification and botnet tasks. — [arXiv 2409.08111](https://arxiv.org/abs/2409.08111)
- **GraphIDS** (arXiv 2509.16625) **[preprint]**. Trains a GNN encoder jointly with a Transformer masked autoencoder on host graphs (hosts as nodes, communications as edges). It reconstructs flow embeddings within windows, and reconstruction error flags intrusions. This is the closest found to masked flow-set modelling, but it is reconstruction for anomaly detection, not latent prediction for classification. — [arXiv 2509.16625](https://arxiv.org/pdf/2509.16625)

### Inferences
- **Not new:**
  - Using co-occurring flows of an app.
  - Multi-flow graphs per device window.
  - Attributing ambiguous helper flows through neighbouring flows (Rezaei 2019, FG-Net).
  - Cross-attention fusion of flow and context (TrafficScope).
- **New as far as found:**
  - A per-flow classifier whose context is a *causal, host-grouped set of learned flow embeddings*, each truncated at t_obs so the context carries no future information.
  - A **JEPA-style flow-level objective**: predicting a masked flow's EMA-target embedding from the host's other flows. The nearest neighbours are masked reconstruction (GraphIDS) and link prediction (GNNet 2024), and neither targets app classification or predicts in latent space.

  This should be phrased as "to our knowledge", because related work in this area moves quickly. netFound and similar foundation models were not checked here; see Gaps.
- **MAppGraph's protocol is leakage-prone.** It uses 5-min windows with 3-min overlap, then splits graphs at random, from single-app devices. Overlapping windows share flows across train and test, and the device-to-app mapping is fixed. This supports Net-JEPA's capture-level-split position (memory: 99.7% → about 75.3% after GroupShuffleSplit).

### Gaps
- App-Net (IWQoS) and ST-Graph could not be verified in searches, so they are omitted rather than described.
- Whether netFound or other multi-flow foundation models (for example, burst or flow hierarchies) use cross-flow masking was not checked in this pass.
- The FG-Net and GraphDApp full texts were not read.

## Q4. Multi-application / mixed traffic identification: datasets, construction, accuracy vs single-app

### Takeaway
Most app-ID datasets are recorded one app at a time; FlowPrint and MAppGraph both say so explicitly. The strongest recent work, MAppPrint (NDSS 2027), records *real* concurrent apps (2–5 apps, split-screen plus background). It separates them by unsupervised graph decomposition, and foreground precision falls to about 72–78%, from about 93–98% on single-app data. A real mixed-app dataset, ITC-Net-MingledApp (2026), now exists. I found no app-ID paper that trains on *synthetic* merged captures with client-address rewrite. Multi-tab website fingerprinting is the nearest analogous literature.

### Cited Findings
- **MAppPrint multi-app data (MAMF).**
  - Collection: apps ran concurrently on real devices. "Foreground apps are opened using multi-window (i.e., split-screen) mode"; background apps are kept active by playback or upload/download. Concurrency is N_a = 2–5. Above that, background apps are mostly idle and their traffic is sparse.
  - Decomposition: triggering and concurrent edges are removed to form subgraphs, the subgraphs are clustered with DBSCAN and merged, and each merged graph is classified by the single-app model.
  - Detecting multi-app traffic: a χ²-based flatness score of the prediction distribution. TPR is about 97.9–98.4% for single-app traffic, and 88.2% (N_a = 2) to 93.6% (N_a = 5) for multi-app traffic.
  - Accuracy: foreground precision on multi-app traffic is 77.9 at N_a = 2 and 72.2 at N_a = 5 (w_t = 30 s). Single-app precision at w_t = 60 s is 96.5 (FOAP), 97.8 (MAPP) and 93.1 (SAMF). Separation clustering accuracy is 73.4 → 67.8.
  - NAT: in a simulated setting (start times aligned), precision falls from 93.0 to 75.7 with four devices behind one NAT.
  - Motivation: "it is expensive to collect and label multi-app traffic traces due to combination explosion."

  — [arXiv HTML](https://arxiv.org/html/2610.22148v1); [abs](https://arxiv.org/abs/2610.22148)
- **Related multi-tab website fingerprinting, cited by MAppPrint.** These works model the task as multi-label classification and "assume users can only open a preset number of websites":
  - Yin et al., "An automated multi-tab website fingerprinting attack", IEEE TDSC 2021.
  - Deng et al., "Robust multi-tab website fingerprinting attacks in the wild", IEEE S&P 2023.
  - Jin et al., "Transformer-based model for multi-tab website fingerprinting attack", ACM CCS 2023.

  — [MAppPrint HTML refs 27, 28, 62](https://arxiv.org/html/2610.22148v1)
- **PacketPrint** (Li et al., NDSS 2022) **[peer-reviewed]**.
  - It notes that "packets generated by different apps may be strongly mixed together because mobile users may use different apps simultaneously".
  - It does not rely on gaps to split traffic. Instead it locates the time periods probably generated by the app of interest, using sequential XGBoost and a hierarchical bag-of-words model.
  - It evaluates simultaneous app use and reports "reasonable accuracy". Open-world F1 is 0.884 overall; the separate figure for simultaneous use was not retrieved.

  — [NDSS PDF](https://www.ndss-symposium.org/wp-content/uploads/2022-210-paper.pdf); [NSF PAR](https://par.nsf.gov/servlets/purl/10349225)
- **GAT mobile-app classifier** (Electronics 2023) **[peer-reviewed, MDPI]**. Apps ran one at a time, so the traffic was "pure", and the authors say the method "can only accurately classify single … traffic, not composite traffic". — [MDPI](https://doi.org/10.3390/electronics12102313)
- **Taylor et al., "Robust Smartphone App Identification Via Encrypted Network Traffic Analysis"** (IEEE TIFS 2018, AppScanner line) **[peer-reviewed]**. They filtered out traffic that came from other apps or the OS during collection. — [arXiv 1704.06099](https://arxiv.org/pdf/1704.06099); [Oxford ORA](https://ora.ox.ac.uk/objects/uuid:5cae94a2-843e-436d-98da-7a875f09d1ff/download_file?file_format=pdf&safe_filename=index.pdf&type_of_work=Journal+article)
- **ITC-Net-MingledApp** (Data in Brief, 2026) **[peer-reviewed data paper]**. A real mixed mobile-app traffic dataset: more than 21 M packets over more than 29 h, with application- and activity-level labels. It is a candidate real mixed test set for Net-JEPA. — [ResearchGate](https://www.researchgate.net/publication/403310855_ITC-Net-MingledApp_A_comprehensive_dataset_of_mixed_mobile_application_traffic_for_network_traffic_classification_in_diverse_environments)
- **Older multi-classifier fusion.** Aceto et al., "Multi-classification approaches for classifying mobile app traffic", JNCA 2017, fuses classifiers. It is not about multi-app traffic. — [PDF](https://researchgate.net/profile/Domenico-Ciuonzo/publication/321051971_Multi-Classification_Approaches_for_Classifying_Mobile_App_Traffic/links/5a0ad76a458515e482729b15/Multi-Classification-Approaches-for-Classifying-Mobile-App-Traffic.pdf)

### Inferences
- The accuracy gap between single-app and real multi-app traffic is large: about 20 points of precision in MAppPrint. This supports Net-JEPA making mixed-app results a primary metric (E5, E11), not an afterthought.
- MAppPrint *decomposes* mixed traffic and then classifies each part. Net-JEPA instead classifies every flow with mixed context and trains on mixtures. These are complementary, and MAppPrint is the natural baseline for the multi-app test.
- Synthetic mixing by timestamp alignment appears in MAppPrint only for its NAT simulation. Using merged captures with address rewrite as *training augmentation* appears new for app ID. Website-fingerprinting work may have synthesized multi-tab traces; that was not verified.

### Gaps
- PacketPrint's numbers for simultaneous apps were not retrieved.
- Whether multi-tab WF papers (Deng S&P 2023, Jin CCS 2023) build training data by merging single-tab traces was not verified. They are the most likely prior art for "synthetic mixing for training".
- No ITC-Net-MingledApp collection details (concurrency, devices, labelling method) were read beyond the abstract snippet.

## Q5. Evidence that context or host features act as shortcuts or capture fingerprints; mixing captures as augmentation

### Takeaway
There is strong recent evidence that encrypted-traffic classifiers exploit dataset, host and capture shortcuts, and that random flow- or packet-level splits inflate scores. Source-IP overlap alone is worth about 32–33 points of accuracy. None of the papers found studies *context features* specifically as a label shortcut under single-app captures. TrafficScope's same-class versus other-class context experiment is indirect evidence. No paper found mixes captures for training to break that shortcut.

### Cited Findings
- **Yu et al., "Shortcut in Generalization: Rethinking Evaluation Protocol for Encrypted Traffic Classification"** (arXiv Oct 2026, accepted IEEE CSCloud 2026) **[accepted, preprint version read]**.
  - Raising Source-IP overlap between train and test from 0% to 100% adds about 32–33 points of accuracy before identifiers are masked, and about 8 points after masking.
  - Zeroing IPs only at test time costs YaTC and NetMamba 11–13 points; matched train-test transforms recover most of that.
  - Random packet-level splits put packets of the same flow on both sides of the split.

  — [arXiv 2610.17961](https://arxiv.org/abs/2610.17961)
- **"The Sweet Danger of Sugar: Debunking Representation Learning for Encrypted Traffic Classification"** (arXiv 2507.16438; ACM DOI 10.1145/3718958.3750498, SIGCOMM '25 per the DOI prefix, not verified). Reported gains of pretrained models come largely from preprocessing artifacts correlated with labels, and performance drops once those artifacts are removed. — [arXiv](https://arxiv.org/abs/2507.16438); [ACM](https://doi.org/10.1145/3718958.3750498)
- **"Bias in the Shadows" / BiasSeeker** (arXiv 2601.10180) **[preprint]**. A model-agnostic audit of 19 public datasets for dataset-specific shortcut features. — [arXiv](https://arxiv.org/abs/2601.10180)
- **ShortcutCatcher** (ACM, DOI 10.1145/3808671; SmartData@PoliTo) **[peer-reviewed]**. Uses XAI to compare feature relevance across training and other-scenario datasets and removes unstable features. It reports up to 3× better cross-scenario generalization. — [ACM](https://dl.acm.org/doi/10.1145/3808671); [GitHub](https://github.com/SmartData-Polito/ShortcutCatcher)
- **TrafficScope Table 2 (indirect).** Same-class context added: AC +0.08. Other-class context added: AC −3.73 at κ = 5. The model's output depends on the class composition of the context. — [PDF](https://ttfish.netlify.app/content/Papers/KDD25.pdf)
- **FlowXpert.** Per-source-IP context features, a random flow split, and later-week malicious recall that falls to 9–48%. This is consistent with an untested host shortcut. — [arXiv HTML](https://arxiv.org/html/2509.20861v1)
- **MAppGraph.** Each device runs one app and the whole device's traffic is labelled with it; overlapping windows are split at random. The context (the graph) is built from the same capture as the label. — [ACSAC PDF](https://acris.aalto.fi/ws/portalfiles/portal/68131453/ACSAC2021.pdf)

### Inferences
- Net-JEPA's shortcut controls are not matched by any of the context-aware papers found: context purity, a capture probe on the context embedding, mixed training with address rewrite, and context dropout. TrafficScope, FlowXpert and MAppGraph all evaluate context with random splits on single-label captures. That framing, "context-aware but shortcut-controlled", is the most defensible novelty claim.
- Net-JEPA's own result (99.7% → about 75.3% after a capture-level split) agrees with Yu et al.'s Source-IP-overlap effect and can be cited alongside it.

### Gaps
- No paper was found that explicitly measures "context purity", or that uses capture merging as training augmentation for flow classifiers.
- Venues for "Sweet Danger of Sugar" and ShortcutCatcher were inferred from DOIs and not confirmed.

## Q6. Per-capture / per-device app-share estimation

### Takeaway
I found no app-ID paper that outputs a per-capture or per-device *distribution* of apps (shares by flows or bytes). Prior work either classifies windows (MAppGraph, MAppPrint) or flags which apps are present (MAppPrint's decomposition). Net-JEPA's report with confusion-corrected shares (quantification) appears to be a new application of known quantification methods to this domain. That claim rests on not finding counterexamples, not on proof.

### Cited Findings
- **MAppPrint.** It identifies which apps are present by labelling decomposed subgraphs. It "does not estimate traffic shares per app or per device", and it does not output the number of concurrent apps. — [arXiv HTML](https://arxiv.org/html/2610.22148v1)
- **Dataset-level composition only.** Breakdowns by size, connection count and duration per category appear as dataset descriptions, for example in "Extensible ML for Encrypted Network Traffic Application Labeling" (arXiv 2205.05628), not as model outputs. — [arXiv 2205.05628](https://arxiv.org/pdf/2205.05628)
- A targeted search on "application traffic composition share per device quantification" returned no prior work on per-capture app-share estimation. — [search performed 2026-11-25; adjacent results e.g. arXiv 2505.09929](https://arxiv.org/pdf/2505.09929)

### Inferences
- The per-pcap distribution report and the adjusted classify-and-count correction are a practical contribution, not a scientific novelty claim. Quantification is established ML (Forman 2008, still marked "verify before citing" in the proposal). Its use for per-pcap app shares appears unreported.

### Gaps
- Operator or industry reports (for example, Sandvine-style app-share reports) were not examined. They compute shares, but with DPI, not learned per-flow classifiers.
- The quantification literature itself (Forman 2008; González et al. surveys) was not re-verified here.
