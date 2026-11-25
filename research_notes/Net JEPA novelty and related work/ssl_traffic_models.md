# Self-supervised, masked and JEPA-style pretraining for network traffic: prior work and Net-JEPA novelty

Scope: self-supervised and foundation models for traffic classification, what each takes as input, how each is evaluated, the critiques, and where Net-JEPA's choices (metadata-only input, packet-level JEPA with an EMA target, VICReg, SupCon fine-tuning, kNN, flow-level JEPA over a host's flows) are already done and where they are new. Research date: 2026-11-25. About 18 search and fetch calls; most claims come from arXiv abstract or HTML pages fetched in this session. "Preprint" means the page lists no peer-reviewed venue.

## Q1. Which traffic models use masked, contrastive or generative pretraining, and on what input?

### Takeaway
Almost every well-known traffic foundation model (ET-BERT, YaTC, NetMamba, TrafficFormer, Lens, NetGPT, TrafficGPT, PERT, Flow-MAE, PacketCLIP, TrafficLLM, netFound) pretrains on **packet bytes**: header and/or payload as hex tokens or byte images. They use masked token or patch reconstruction, or next-token prediction. Only a small group, mostly CESNET-related and all from 2025-2026, pretrains on **metadata sequences only** (sizes, directions, IATs of the first about 30 packets): Luxemburk et al. (TNSM 2026) and FlowCLIP (preprint). Those groups use supervised pretext tasks (SNI domain classes) or CLIP-style alignment, not masked latent prediction.

### Cited Findings
- **ET-BERT** (WWW 2022): packet bytes as hex grouped into BURSTs, bigram BPE tokens. Pretrained with Masked BURST Modelling plus same-origin BURST prediction — [Mayhoub et al., "Talk Like a Packet", arXiv 2602.06636 (preprint, Feb 2026)](https://arxiv.org/html/2602.06636)
- **YaTC**: multi-level flow matrix of bytes (byte, packet and flow levels) treated as a grayscale image. Pretrained as an MAE with 90% masked patch reconstruction. Listed as IEEE/ACM TNET 2024 — [2602.06636](https://arxiv.org/html/2602.06636). (Unverified: I recall an AAAI 2023 version of YaTC. Check the venue before citing.)
- **PERT** (ITU Kaleidoscope 2020): payload bytes as word-like tokens, masked LM. **PEAN** (TNET 2023): raw bytes plus packet-length statistics, masked LM. **Flow-MAE** (RAID 2023): bursts as 1D byte sequences (headers and payloads), masked patch modelling. **MLETC** (IEEE Access 2025): field-level header and payload units, masked-field prediction plus same-origin flow prediction — [2602.06636](https://arxiv.org/html/2602.06636)
- **Lens** (arXiv 2024, Wang et al.): T5 over WordPiece hex of flow fields. Objectives: Masked Span Prediction, Packet Order Prediction and Homologous Traffic Prediction — [arXiv 2402.03646](https://arxiv.org/abs/2402.03646v1); [2602.06636](https://arxiv.org/html/2602.06636)
- **NetGPT** (arXiv 2023): hex of plaintext and ciphertext flows, next-token prediction over the first 3 packets. **TrafficGPT** (arXiv 2024): hex bytes plus time-interval tokens, next-token prediction. **TrafficLLM** (arXiv 2025): TShark fields plus natural-language instructions on a decoder LLM. **PacketCLIP** (arXiv 2025): payloads (ET-BERT tokens) aligned contrastively with LLM-generated text and knowledge graphs — [2602.06636](https://arxiv.org/html/2602.06636)
- **NetMamba** (arXiv 2405.11449): unidirectional Mamba with a masked-autoencoder objective that reconstructs masked strides of traffic bytes. The NetMamba paper itself groups PERT and ET-BERT as tokenised raw bytes with MLM, and YaTC and Flow-MAE as masked patch reconstruction over byte matrices. A successor, NetMamba+, appeared as arXiv 2601.21792 — [NetMamba](https://arxiv.org/html/2405.11449v4); [NetMamba+](https://arxiv.org/html/2601.21792v1)
- **TrafficFormer** (Zhou, Guo, Liu, Li, Li, Xu): pretraining adds a fine-grained multi-classification task, and fine-tuning adds traffic data augmentation. Claims up to 10% F1 gain on 6 datasets. The listing page does not give the venue; I could not confirm IEEE S&P 2025 — [author publication page](https://liuzhuotao.github.io/publications/secure_networking_and_systems_infrastructure/encrypted_traffic_analysis/1-2-7)
- **netFound** (Beltiukov, Guthula, …, Gupta, Monga; arXiv 2310.17025, v5 May 2026, still a preprint):
  - design: "protocol-aware tokenization", "operational context embedding" and burst-flow hierarchical attention; **excludes payload and IP addresses**;
  - scale: billion-token pretraining over about 5000 GPU hours, a released 4.2-billion-flow corpus, and weights in three sizes on Hugging Face;
  - claim: prior models "exploit dataset shortcuts rather than learning genuine traffic patterns".

  — [arXiv 2310.17025](https://arxiv.org/abs/2310.17025). The 2026 taxonomy paper describes netFound's objective as masked token prediction over header/payload fields plus flow metadata — [2602.06636](https://arxiv.org/html/2602.06636)
- **Pcap-Encoder** (Zhao et al., SIGCOMM 2025):
  - input: header-only, as 2-byte hex words, with payload reduced to its size;
  - training: a T5 autoencoder (mean-pooled 768-d per packet), then a question-answering phase about header fields;
  - data: about 500k packets from MAWI, UNSW-NB15 and a campus trace.

  — [arXiv 2507.16438](https://arxiv.org/html/2507.16438v1)
- **Metadata-only pretraining, CESNET line:**
  - Luxemburk, Hynek, Plný, Čejka, "Universal Embedding Function for Traffic Classification via QUIC Domain Recognition Pretraining". Input: sizes, inter-packet times and directions of the first 30 packets of CESNET-QUIC22. Training: an SNI-domain-recognition pretext (supervised by SNI labels), disjoint classes, ArcFace loss.
  - Results: v2 (IEEE TNSM 2026) fine-tuning beats SOTA on 9 of 10 downstream tasks, by +6.4% on average. v1 reported a kNN transfer method beating SOTA on 4 of 5 datasets. Code and weights are released.

  — [arXiv 2502.12930](https://arxiv.org/abs/2502.12930v2)
- **FlowCLIP** (arXiv 2606.17746 v4, Aug 2026; no authors or venue on the page):
  - input: 30×2 sequences of signed size and direction-aware IAT, into a 4-layer Transformer;
  - training: CLIP-style InfoNCE against domain-name text, with the encoder then frozen for linear probing;
  - CESNET-QUIC22 time split (train on week 1): acc/macro-F1 81.38/44.91 in W2, 70.30/40.35 in W3 and 69.55/39.15 in W4. The 1-NN baseline gets 71.17/27.56 to 68.19/25.14, and XGBoost about 50/7;
  - ablation: a supervised Transformer with the same encoder has higher macro-F1 in every week.

  — [FlowCLIP](https://arxiv.org/html/2606.17746v4)
- Other SSL work in the space (titles and abstracts only, not read in depth): M3S-UPD, multi-stage SSL with unknown-pattern discovery ([arXiv 2505.21462](https://arxiv.org/pdf/2505.21462)); ET-SSL, contrastive SSL on flow statistics such as packet length and IAT for anomaly detection ([Sci. Rep.](https://www.nature.com/articles/s41598-025-08568-0)); ETC-IMC, importance-aware masked clustering ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S2214212626000633)); a contrastive transformer IDS on raw packet sequences ([arXiv 2505.08816](https://arxiv.org/pdf/2505.08816)); FlowletFormer ([arXiv 2508.19924](https://arxiv.org/pdf/2508.19924)); "Convolutions are Competitive with Transformers for Encrypted Traffic Classification with Pre-training" ([arXiv 2508.02001](https://arxiv.org/html/2508.02001v1)).
- Contrastive learning on FlowPic (images of size and time histograms): there is a replication study of the Horowicz et al. contrastive and augmentation work — [arXiv 2309.09733](https://arxiv.org/pdf/2309.09733). A comparison of transfer, contrastive and meta-learning for few-shot encrypted traffic classification — [arXiv 2305.12432](https://arxiv.org/pdf/2305.12432)

### Inferences
- Masked pretraining is common in traffic models, but always as **reconstruction in input space** (bytes, tokens, patches). Contrastive pretraining is also present (PacketCLIP, FlowCLIP, ET-SSL, FlowPic contrastive work, Luxemburk's ArcFace).
- I found no traffic model whose pretraining target is the **latent embedding from an EMA target encoder**. That is the defining JEPA trait.
- The metadata-only pretraining that exists (Luxemburk, FlowCLIP) relies on SNI or domain labels as supervision. Net-JEPA's purely label-free objective on metadata is therefore a distinct point.

### Gaps
- I did not read the primary papers of ET-BERT, YaTC, Lens, NetGPT, TrafficGPT, PERT, Flow-MAE or PacketCLIP. Their descriptions come from a 2026 taxonomy preprint (2602.06636) and the NetMamba paper. Their pretraining datasets and headline numbers were not verified.
- Venues not confirmed this session: TrafficFormer (claimed S&P 2025), YaTC (TNET 2024 vs AAAI 2023), NetMamba (often cited as ICNP 2024).
- A systematic review on network traffic foundation models exists in Computer Networks 2026 ([ScienceDirect](https://sciencedirect.com/science/article/pii/S1389128626000101)). Not read; it may list more models.

## Q2. Has a JEPA (latent prediction with an EMA target) been applied to network traffic or packet sequences before?

### Takeaway
Three searches in different phrasings found **no published paper or repo applying JEPA to packet or flow sequences** for traffic classification, intrusion detection or traffic analysis. The only result literally named "Net-JEPA" is a YouTube video about classifying encrypted 5G traffic into 8 traffic types from flow shape. That matches this project's own description, so it is probably the project itself or a related demo. "Flow-JEPA" is an unrelated 2026 world-model paper. A packet-level JEPA on metadata looks unclaimed as of November 2026, but this is a negative search result, not proof.

### Cited Findings
- A search for JEPA with network traffic and packets returned only JEPA work in other domains:
  - Point-JEPA (point clouds), A-JEPA (audio), ACT-JEPA and DT-JEPA (policy and decision making), LaT-PFN (time-series forecasting);
  - "JEPA Guided Diffusion … Generative Traffic Forecasting", which uses a frozen V-JEPA 2.1 encoder for road-traffic-style forecasting, not packets.

  — [Point-JEPA](https://arxiv.org/pdf/2404.16432); [A-JEPA](https://arxiv.org/pdf/2311.15830); [LaT-PFN](https://arxiv.org/pdf/2405.10093); [JEPA Guided Diffusion](https://arxiv.org/pdf/2609.21379); [JEPA tutorial](https://openreview.net/pdf?id=Zr4PUe0ZNl)
- A search for JEPA with encrypted traffic or intrusion detection returned only contrastive and masked-clustering SSL work (M3S-UPD, ET-SSL, ETC-IMC, a contrastive transformer IDS). None mentions JEPA or latent prediction — [arXiv 2505.08816](https://arxiv.org/pdf/2505.08816); [Sci. Rep. ET-SSL](https://www.nature.com/articles/s41598-025-08568-0); [M3S-UPD](https://arxiv.org/pdf/2505.21462)
- The exact-name search for "Net-JEPA", "NetJEPA", "Traffic-JEPA" and "Flow-JEPA" returned:
  - a YouTube video titled "Net-JEPA" describing encrypted 5G traffic classification into 8 traffic types from flow shape, without decryption. No paper or repo was found for it — [YouTube](https://www.youtube.com/watch?v=9hg59ky33hs)
  - "Flow-JEPA: Robust Latent Dynamics for JEPA World Models via Flow Matching" (Huo, Song, Luo; arXiv 2608.29029). This is robotics/world models; "flow" means flow matching, not network flows — [arXiv 2608.29029](https://arxiv.org/abs/2608.29029); [GitHub](https://github.com/HuoYanchen/Flow-JEPA)
  - a curated awesome-jepa list, which can be used to cross-check that no networking entry exists — [awesome-jepa](https://github.com/AI-in-Transportation-Lab/awesome-jepa)
  - no results for "Traffic-JEPA".

### Inferences
- The YouTube "Net-JEPA" video's description (8 traffic types, 5G, flow shape only) closely matches this repo's taxonomy and 5G source. Before claiming novelty, the user should confirm it is their own. If it is not, it is direct prior work.
- Name collisions: "Flow-JEPA" is taken (world models). Any paper should avoid calling the flow-level objective "Flow-JEPA" without qualification.
- Closest conceptual neighbours:
  - for the packet-level objective: masked reconstruction models (YaTC/NetMamba MAE, Flow-MAE), which predict in input space;
  - for the flow-level objective over a host's flows: ET-BERT's same-origin BURST prediction and Lens's Homologous Traffic Prediction, which are discriminative, byte-based "do these belong together" tasks. netFound's burst-flow hierarchy is also related.

### Gaps
- Google Scholar and the workshop proceedings (e.g., the ACM CoNEXT/SIGCOMM workshops NetAI and GNNet, and NeurIPS ML-for-Systems) were not searched directly. A workshop JEPA-for-traffic paper could have been missed.
- Adjacent possibilities not checked: data2vec- or BYOL-style latent prediction on traffic (BYOL also uses an EMA target), and JEPA for time-series or tabular data applied to NetFlow.

## Q3. Critiques: shortcuts, replications and simple baselines

### Takeaway
Since 2025 several papers have shown that the headline results of byte-based traffic foundation models come largely from shortcuts and leakage: per-packet splits, IP/port/TCP seq-ack/timestamp fields, and duplicate flows. Under fair conditions, frozen encoders are weak, pretraining adds little, and shallow models (XGBoost/LightGBM on header features, or 1-NN on the size/direction/time of the first packets) match or beat them. This strongly supports Net-JEPA's metadata-only, capture-split, identifier-invariant design. It also means Net-JEPA must beat these same simple baselines under the same strict protocol.

### Cited Findings
- **Zhao, Dettori, Boffa, Vassio, Mellia, "The Sweet Danger of Sugar: Debunking Representation Learning for Encrypted Traffic Classification", ACM SIGCOMM 2025** (DOI 10.1145/3718958.3750498). Benchmarked ET-BERT, YaTC, NetMamba, TrafficFormer and netFound — [arXiv 2507.16438](https://arxiv.org/html/2507.16438v1); [PoliTo](https://iris.polito.it/handle/11583/3003539)
  - Per-packet splits leak packets of the same flow into train and test. TCP Seq/Ack numbers and timestamps act as implicit flow IDs: randomising them dropped unfrozen ET-BERT on TLS-120 from **97.4% to 19.5%**.
  - Randomly initialised ET-BERT (97.1%) matched the pretrained one (97.4%), so pretraining contributed little.
  - Accuracy under a per-flow split (frozen / unfrozen encoder):

    | Model | VPN-app | TLS-120 |
    |---|---|---|
    | ET-BERT | 59.2 / 82.8 | 10.9 / 28.0 |
    | YaTC | 60.9 / 79.1 | 15.5 / 36.6 |
    | NetMamba | 39.6 / 80.4 | 8.8 / 40.7 |
    | TrafficFormer | 67.7 / 73.1 | 29.7 / 43.7 |
    | netFound | 32.9 / 70.4 | 1.9 / 39.9 |
    | Pcap-Encoder | 83.5 / 85.6 | 71.0 / 77.3 |

  - Shallow models on expert header features: macro-F1 on VPN-app of RF 81.1, XGBoost 82.1, LightGBM 82.6; on TLS-120 of RF 78.0, XGBoost 82.0, LightGBM 82.4.
  - For RF, IP octets were the top features; with IPs removed, Seq/Ack numbers took over.
- **Wickramasinghe, Shaghaghi, Tsudik, Jha, "SoK: Decoding the Enigma of Encrypted Network Traffic Classifiers"** (arXiv 2503.20093; cited elsewhere as IEEE S&P 2025, pp. 1825–1843 per the search listing; the arXiv page itself does not confirm the venue):
  - 348 feature-occlusion experiments on ET-BERT and YaTC;
  - anonymising MAC/IP/ports: ET-BERT 0.96 → 0.51, YaTC 0.90 → 0.62;
  - occluding all contextual, temporal and identifier fields (IP ID, checksum, seq/ack, window, TCP timestamps, SNI): ET-BERT 0.91 → 0.59, YaTC 0.93 → 0.68;
  - encrypted payload alone: ET-BERT 0.12, YaTC 0.30;
  - many "encrypted" datasets contain unencrypted traffic or deprecated ciphers (3DES, RC4). The authors release a TLS 1.3 dataset, CipherSpectrum;
  - guidelines: avoid identifier and session-specific fields, focus on payload *length*, not content, and avoid same-session train/test overlap.

  — [arXiv 2503.20093](https://arxiv.org/html/2503.20093v4)
- **Yu, Lin, Ma, Song, Lu, Yang, Qi, "Shortcut in Generalization: Rethinking Evaluation Protocol for Encrypted Traffic Classification"** (arXiv 2610.17961, Oct 2026, preprint). Compared LinearSVC, ET-BERT, YaTC and NetMamba on CSTNET-TLS1.3, ISCXVPN and USTC-TFC — [arXiv 2610.17961](https://arxiv.org/html/2610.17961)
  - Initiator-disjoint splits lower macro-F1 by 31.4–55.1 points on ISCXVPN and about 23–24 points on USTC-TFC.
  - Source-IP grouping drops L0 macro-F1 on CSTNET to 37.58%.
  - 100% Source-IP overlap inflates accuracy by about 33 points (LinearSVC) and 32 points (ET-BERT).
  - Test-only IP zeroing costs YaTC and NetMamba 11–13 points, mostly recovered under matched train and test processing. ET-BERT on CSTNET keeps a 47.1-point residual.
  - Recommendation: report the sample unit, the grouping object and the entity overlap across splits.
  - It also cites BiasSeeker (Wang et al., IWQoS 2026) and "Is the data really noisy? Rethinking traffic filtering…" (Lin et al., TDSC 2026).
- **Beltiukov et al., "Demystifying Network Foundation Models"** (arXiv 2509.23089, preprint). Tests four NFMs (not named on the abstract page) on five datasets. Findings: significant embedding anisotropy, inconsistent feature sensitivity, inability to separate high-level context, and **payload dependency**. Fixes give up to +0.35 F1 without architecture changes — [arXiv 2509.23089](https://arxiv.org/abs/2509.23089)
- The netFound paper (UCSB PDF) reports that ET-BERT and YaTC score highly on an "Original" dataset but poorly on a "Fixed" one that removes a timing-based shortcut. This comes from a search snippet; the PDF was not read — [netFound PDF](https://sites.cs.ucsb.edu/~arpitgupta/pdfs/netfound.pdf)
- **Simple baselines:**
  - Pesek, Luxemburk, Hynek, "Lightweight Traffic Classification: A Simple Baseline Matching Deep Learning Performance" (TMA 2025 poster): 1-NN on a compact vector from the **first 10 packets** matches or beats recent DL models on 8 datasets, even with little training data — [TMA 2025 poster](https://tma.ifip.org/2025/wp-content/uploads/sites/14/2025/06/tma2025_poster4.pdf); [CTU poster](https://netmon.fit.cvut.cz/posters/2025_TMA_Lightweight_Traffic_Classification:_A_Simple_Baseline_Matching_Deep_Learning_Performance.pdf)
  - Jerabek, Luxemburk, Plný, Koumar, Pesek, Hynek, "When Simple Model Just Works: Is Network Traffic Classification in Crisis?" (arXiv 2506.08655, preprint): k-NN on packet-sequence metadata (sizes, times, directions) is on par or better across 12 datasets and 15 tasks. **Most datasets have over 50% redundant samples** (identical packet sequences), often split across train and test — [arXiv 2506.08655](https://arxiv.org/abs/2506.08655)
- Other skeptical titles not read: "The Colossus with Feet of Clay: Debunking Encrypted Traffic Classifiers under PQC Evolution" ([arXiv 2608.22683](https://arxiv.org/pdf/2608.22683)); "Less is More: Simplifying Network Traffic Classification Leveraging RFCs" ([arXiv 2502.00586](https://arxiv.org/html/2502.00586v1)); NetBench ([arXiv 2403.10319](https://arxiv.org/html/2403.10319v2)).

### Inferences
- Net-JEPA's choices answer the documented failure modes directly:
  - no IPs, ports, seq/ack, TCP timestamps or SNI as features;
  - payload *length* only, which is the SoK's guideline 6;
  - capture-level splits, stricter than flow-level splits, along the lines of the initiator-disjoint and Source-IP-grouped protocols in 2610.17961;
  - an identifier-invariance test.
- The project's own memory notes record exactly this effect: 99.7% accuracy was leakage, and the true leak-free figure is about 75.3% after splitting by source file.
- The critiques also set a high bar. 1-NN and XGBoost on the first 10–30 packets' metadata are strong baselines (Pesek 2025, Jerabek 2025, FlowCLIP's 1-NN). The kNN head in Net-JEPA makes this comparison unavoidable: reviewers will ask whether the JEPA embedding beats kNN on raw standardised metadata.
- Deduplication of identical packet sequences across splits (Jerabek 2025) is not mentioned in PREPROCESSING_V2.md. Step 3 only drops duplicate packets.

### Gaps
- I did not read the full netFound "Original vs Fixed" experiment, or the BiasSeeker and Lin et al. (TDSC 2026) papers.
- Not verified: whether any replication shows a *metadata-only* deep or SSL model clearly beating 1-NN or XGBoost under strict splits. FlowCLIP's supervised Transformer beats 1-NN on macro-F1, but that comes from the same paper.

## Q4. Evidence that metadata-only (size, direction, timing) approaches survive encryption and ECH

### Takeaway
The 2025-2026 evidence supports metadata-only classification on modern encrypted traffic (QUIC, TLS 1.3). The CESNET models on the first 30 packets' sizes, directions and IATs reach state-of-the-art transfer results. 1-NN on such metadata matches DL across many datasets. The SoK finds that payload length is the only learnable signal in TLS 1.3 ciphertext. These features do not depend on SNI and so are unaffected by ECH by construction, but none of the sources here evaluates on real ECH traffic.

### Cited Findings
- Luxemburk et al. (TNSM 2026): sizes, IPTs and directions of the first 30 QUIC packets give a "universal embedding" that beats SOTA on 9 of 10 tasks — [arXiv 2502.12930](https://arxiv.org/abs/2502.12930v2)
- CESNET-QUIC22: one month of ISP QUIC traffic, 102 labelled application services in 16 categories, as quoted in a search snippet — [ResearchGate figure page](https://www.researchgate.net/figure/The-file-structure-of-the-CESNET-QUIC22-dataset_fig1_366993557); Luxemburk & Čejka, "Encrypted traffic classification: the QUIC case" — [ResearchGate](https://www.researchgate.net/publication/372975307_Encrypted_traffic_classification_the_QUIC_case)
- FlowCLIP: side-channel-only 30×2 sequences reach 81% accuracy for 1,915 domain classes one week after training, falling to about 70% by weeks 3–4. The authors attribute the drop to temporal drift. They chose side-channel features because raw bytes "may encode session-specific artifacts that do not generalize" — [FlowCLIP](https://arxiv.org/html/2606.17746v4)
- SoK: payload length is the only learnable characteristic of TLS 1.3 ciphertext, YaTC relies on it, and encrypted-payload-only inputs collapse (ET-BERT 0.12) — [arXiv 2503.20093](https://arxiv.org/html/2503.20093v4)
- The 1-NN baseline on the first 10 packets' metadata matches DL on 8 datasets (Pesek 2025), and k-NN on sizes, times and directions holds across 12 datasets (Jerabek 2025) — [TMA poster](https://tma.ifip.org/2025/wp-content/uploads/sites/14/2025/06/tma2025_poster4.pdf); [arXiv 2506.08655](https://arxiv.org/abs/2506.08655)
- Contrastive learning on FlowPic (size and time histograms) has been replicated — [arXiv 2309.09733](https://arxiv.org/pdf/2309.09733)

### Inferences
- Metadata-only is now the community's preferred honest setting (CESNET, FlowCLIP, the SoK guidelines), so Net-JEPA's input choice is well supported but **not novel by itself**.
- The real ECH gap remains: no source here tests real ECH captures. Net-JEPA's E6 D1 (SNI bytes replaced by random bytes of the same length) is a reasonable simulation, and the proposal already labels it as one.
- FlowCLIP shows sharp temporal drift even for metadata. Net-JEPA's E9 drift protocol is therefore well motivated.

### Gaps
- Not fetched this session (from prior knowledge, URLs unverified): FS-Net (Liu et al., INFOCOM 2019), Deep Fingerprinting (Sirinam et al., CCS 2018, arXiv 1801.02265), Tik-Tok (Rahman et al., PETS 2020, arXiv 1902.06421), FlowPic (Shapira & Shavitt, INFOCOM workshops 2019) and the CESNET multi-modal PPI model (mm-CESNET). These are the classic metadata-only references cited in PREPROCESSING_V2.md. Their numbers should be verified from the primary papers before quoting.
- No evaluation on real ECH-enabled traffic was found.

## Q5. Positioning: what gap a metadata-only JEPA with SupCon and kNN fills, whether the combination is novel, and its weaknesses

### Takeaway
Each component exists separately in the traffic literature:
- metadata-only input (CESNET, FlowCLIP);
- masked pretraining, as reconstruction (YaTC, NetMamba, Flow-MAE);
- contrastive and SupCon-like supervision (Luxemburk's ArcFace, FlowCLIP);
- kNN classification (Luxemburk v1, Pesek 1-NN);
- hierarchical flow/burst modelling (netFound).

No source found combines **label-free latent prediction with an EMA target on metadata-only packet sequences**, or a **flow-level JEPA over a host's concurrent flows**. These two are the defensible novelty claims. The main weakness is that strong 1-NN and XGBoost metadata baselines, together with the "pretraining adds little" critique, may erase the JEPA gain unless it is shown under strict splits, with a frozen encoder, and in few-shot or cross-dataset settings.

### Cited Findings
- Supervised metadata pretraining with kNN transfer is already published (Luxemburk et al., v1 kNN on 4 of 5 datasets; v2 fine-tuning on 9 of 10) — [arXiv 2502.12930](https://arxiv.org/abs/2502.12930v2)
- Under fair splits, frozen byte-based encoders are weak (ET-BERT frozen 10.9% on TLS-120), and randomly initialised ET-BERT matches the pretrained one — [arXiv 2507.16438](https://arxiv.org/html/2507.16438v1)
- Network foundation models show embedding anisotropy and fail to separate high-level context — [arXiv 2509.23089](https://arxiv.org/abs/2509.23089). netFound claims lower anisotropy and 0.95 F1 on context discrimination vs below 0.62 for prior models — [arXiv 2310.17025](https://arxiv.org/abs/2310.17025)
- A supervised Transformer beats FlowCLIP's contrastive pretraining in macro-F1 in every week. Even "good" SSL on metadata may not beat supervised training when labels are plentiful — [FlowCLIP](https://arxiv.org/html/2606.17746v4)
- Same-origin and homologous-flow pretext tasks already exist on bytes (ET-BERT's same-origin BURST prediction, Lens's HTP, MLETC's same-origin flow prediction) — [2602.06636](https://arxiv.org/html/2602.06636)

### Inferences
- **Already done (not novel alone):**
  - metadata-only features (sizes, directions, IAT; first N packets);
  - capture or entity-disjoint evaluation;
  - kNN on learned embeddings;
  - contrastive, metric or SupCon-like fine-tuning (ArcFace, InfoNCE);
  - masked pretraining on traffic (reconstruction);
  - burst-level structure (ET-BERT, netFound);
  - few-shot and transfer evaluation on CESNET.
- **Apparently new (no prior source found):**
  - (a) JEPA, meaning latent prediction against an EMA target, applied to network traffic at all;
  - (b) the same on metadata-only packet sequences;
  - (c) a flow-level JEPA predicting EMA-target embeddings of masked flows from a host's other flows. This is a label-free, latent counterpart of the discriminative byte-level same-origin and homologous tasks;
  - (d) the full pipeline (JEPA, then hierarchical SupCon, then two-stage kNN with an open-set "unknown") under capture-level and leave-one-source-out protocols, with availability masks.
- **Weaknesses and risks for a reviewer:**
  1. Combination novelty: JEPA, VICReg and SupCon are each standard in vision, so the contribution must be shown empirically, not just claimed.
  2. 1-NN and XGBoost on the raw metadata of the first 10–30 packets are strong. Net-JEPA must report both, plus kNN on raw standardised X/S features, under identical splits.
  3. The "pretraining adds little" critique applies. Report a randomly initialised encoder with the same SupCon and kNN, frozen-encoder (linear or kNN) results, and label-fraction curves (the finetune_10/25/50 pools already exist).
  4. Anisotropy: VICReg's variance and covariance terms are a principled answer to the anisotropy flagged in 2509.23089. That makes a testable claim: measure embedding isotropy against the baselines.
  5. Context leakage in single-app captures. The proposal already identifies it; the flow-level JEPA must show gains on mixed traffic (E11).
  6. Datasets: the project's sources (VLC, cloud gaming, 5G) are small and lab-made. For comparability, CESNET-QUIC22 and TLS22 with their official time splits are the natural benchmark where the CESNET metadata baselines already report numbers.
  7. Deduplicate identical packet sequences across splits, following Jerabek 2025.
  8. Possible name collision with the "Net-JEPA" YouTube video (confirm it is the user's own) and with "Flow-JEPA" (world models).

### Gaps
- No ablation in the literature isolates "latent prediction vs reconstruction" on traffic, so whether JEPA beats MAE on metadata is an open empirical question for this project.
- I could not check hierarchical SupCon priors in traffic (the "label hierarchy in contrastive learning" citation the proposal wants), or TrafficScope and FlowXpert (context-aware models cited in the project docs).
