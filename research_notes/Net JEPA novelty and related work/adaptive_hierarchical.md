# Adaptive, hierarchical, open-set and early traffic classification, plus quantification: prior work vs Net-JEPA (ARCHITECTURE_PROPOSAL §4.7, §4.8, §4.10)

Scope: the Net-JEPA proposal's two-stage category→app kNN with a two-level SupCon loss; "unknown" and "category / unknown app" outputs from kNN distance thresholds; few-shot addition of apps by inserting embeddings into the index; unsupervised adaptation to a new network (re-centering, continued self-supervised pretraining, optional DANN); drift monitoring; anytime decisions at 8/16/32/64 packets; per-pcap app shares with adjusted classify-and-count.

Status labels: **[peer-reviewed]**, **[preprint]**, **[snippet-only]** (seen only in a search-result summary, full text not read in this session; check before citing).

Research budget note: about 20 tool calls. Several items below are verified only at abstract level and are marked that way.

---

## Q1. Hierarchical traffic classification (category → application): papers, methods, benefits, error propagation

### Takeaway
Hierarchical or cascaded traffic classifiers exist: smart-home service→app (2018), multi-task hierarchical labels (2021), HiGAI-Net's 3-stage gate (2026), and the class-incremental HCA-Net. None that I found uses a **two-level supervised contrastive loss plus two-stage kNN with a per-stage "unknown" output**. The loss is borrowed directly from computer vision ("Use All The Labels", CVPR 2022). The combination is therefore a plausible novelty. The general hierarchical-classification literature consistently warns that top-down cascades propagate errors. Net-JEPA's "run stage 2 for the top-2 categories and score by p(cat)·p(app|cat)" is a known kind of mitigation (probabilistic path aggregation).

### Cited Findings
- **Use All The Labels** (Zhang, Xu, Xiong, Ramaiah; CVPR 2022) **[peer-reviewed]**. A hierarchical multi-label contrastive framework that uses all labels in a hierarchy. Its "hierarchy-preserving losses" add a hierarchical penalty to the contrastive loss and enforce a hierarchy constraint. The code (Salesforce) is built on the SupCon and MoCo codebases; the example dataset is DeepFashion In-Store. Pages 16660–16669 per CVPR Open Access. — [CVPR OA](https://openaccess.thecvf.com/content/CVPR2022/html/Zhang_Use_All_the_Labels_A_Hierarchical_Multi-Label_Contrastive_Learning_Framework_CVPR_2022_paper.html); [arXiv 2204.13207](https://arxiv.org/abs/2204.13207); [GitHub](https://www.github.com/salesforce/hierarchicalContrastiveLearning). This is the natural citation for §4.8's "use the label hierarchy in contrastive learning". Note that Net-JEPA's `L_cat + λ·L_app` is a simpler weighted sum, not the paper's exact hierarchy-penalty/constraint loss, so describe it as "in the spirit of".
- **A Hierarchical Approach to Encrypted Data Packet Classification in Smart Home Gateways** (arXiv 1806.06507, 2018). A two-level scheme: a service-aware classifier at the top and application-aware classifiers below it. — [arXiv](https://arxiv.org/abs/1806.06507). Venue not verified here.
- **Multi-Task Hierarchical Learning Based Network Traffic Analytics (MTHL)** (Barut, Luo, Zhang, Li, Li; arXiv 2106.03850, 2021) **[preprint; no venue on the arXiv page]**. One model does several tasks (malware detection, application classification) with "hierarchical labeling". It claims "a dramatic reduction in training time" and releases three datasets with about 1.3M labelled flows. No hierarchy-vs-flat numbers on the abstract page. — [arXiv](https://arxiv.org/abs/2106.03850)
- **HiGAI-Net** (Kanagarathinam, Gu, Sivalingam, Dev; arXiv 2611.22373, Nov 2026; comment says "accepted in IEEE Globecom 2026") **[preprint/accepted]**. Three independently trained header-metadata classifiers: an AI/non-AI gate (98.5% weighted F1), a ChatGPT/Copilot/Gemini resolver (86.4%), and a text-vs-voice/video mode classifier (61.0%), on 44,492 flows. Gradient-boosted trees beat the deep variants. The abstract does not discuss error propagation between stages or end-to-end evaluation. — [arXiv](https://arxiv.org/abs/2611.22373)
- **HCA-Net, Hierarchical Perception for Encrypted Traffic Classification via Class Incremental Learning** (Computers & Security, 2024) **[peer-reviewed; snippet-only]**. Hierarchical perception with a contrastive loss and exemplar selection to distill old categories. — [ACM DL / Elsevier](https://dl.acm.org/doi/10.1016/j.cose.2024.104195)
- **Nethira** (arXiv 2601.22494), a "heterogeneity-aware hierarchical pre-trained model". I saw only its title and reference list, so its sense of "hierarchical" (architecture vs labels) is unverified. — [arXiv PDF](https://arxiv.org/pdf/2601.22494)
- **CESNET-QUIC22 study** (Luxemburk, Hynek, Čejka; TMA 2023) **[peer-reviewed]**. Reports both fine-grained service accuracy and *provider-level* accuracy (IP baseline 99.82% provider accuracy in week 2). "The gaps between provider accuracies and regular, fine-grained accuracies mean that the classifiers tend to make mistakes among the same provider; for example, mismatching Google Play traffic with Google Analytics." This shows empirically that coarse-level accuracy is much higher than fine-level accuracy, i.e. most errors stay inside the parent group. — [TMA 2023 PDF](https://tma.ifip.org/2023/wp-content/uploads/sites/12/2023/06/tma2023-final13.pdf)
- **Error propagation (general hierarchical classification).** With a local classifier per parent node, prediction is top-down and "an error at the top of the hierarchy always propagates to the lower levels". Global approaches avoid inference-time error propagation. Proposed mitigations include using lower-level outputs to improve the top level, probabilistic path aggregation, and fusing hierarchical with flat predictions. — [Silla & Freitas survey (ResearchGate)](https://www.researchgate.net/publication/225716424_A_survey_of_hierarchical_classification_across_different_application_domains); [arXiv 1907.01674](https://arxiv.org/pdf/1907.01674); [arXiv 2409.16956](https://arxiv.org/pdf/2409.16956). Library: [HiClass, arXiv 2112.06560](https://arxiv.org/pdf/2112.06560)

### Inferences
- Standard: cascades/gates (category then app), a shared encoder with multi-task heads, and a SupCon variant using a label hierarchy (from vision).
- Likely novel in combination: a shared self-supervised (JEPA) encoder, a two-level SupCon fine-tune where flows with only a category label still contribute, a non-parametric two-stage kNN, and an explicit "category / unknown app" output from a per-stage distance threshold. I found no traffic paper with this exact combination. That is absence of evidence, not proof (budget-limited search).
- Net-JEPA's top-2-category fallback scored by p(cat)·p(app|cat) is essentially probabilistic path aggregation. Cite the general hierarchical-classification literature for it rather than claiming it as novel.
- The TMA 2023 provider-vs-service gap supports the premise that stage 1 is much easier than stage 2. It also predicts that most stage-2 errors will be within-category, which is exactly where "category / unknown app" abstention helps.
- Pitfall: in HiGAI-Net the deepest level (mode) is only 61% F1. Evaluate end to end, reporting both per-level metrics and joint accuracy, and do not report stage-2 accuracy conditioned on a correct stage 1 alone.

### Gaps
- No traffic paper found that quantitatively compares hierarchical vs flat on the same data with error-propagation analysis. Full texts of 1806.06507, MTHL and HCA-Net were not read.
- Did not find whether any traffic paper uses hierarchical SupCon (category+app) specifically.

---

## Q2. Open-set and few-shot traffic classification (metric learning, kNN, prototypes, unknown thresholds)

### Takeaway
Distance- or prototype-based rejection of unknown apps and few-shot enrollment via embeddings are well established in traffic and website-fingerprinting work. Net-JEPA's A1 (insert embeddings) and kNN-distance "unknown" are **standard ideas**. The literature reports three main pitfalls. A single global threshold is fragile (per-class thresholds are preferred). Few-shot/meta-learners inherit dataset-specificity and often lose to a conventionally trained model within a dataset. A rigorous 2026 preprint found that removing metric (contrastive) objectives *improved* unknown rejection, which directly challenges using SupCon to make the kNN "unknown" threshold work.

### Cited Findings
- **The Split Protocol Decides the Result: Re-Evaluating Encrypted Traffic Classification** (Sharma, Saini, Behl; arXiv 2611.06290, 4 Nov 2026) **[preprint]**:
  - Same model and code: macro-F1 0.992 under the standard split vs 0.567 when each pcap stays on one side (gap 0.426 over 8 seeds).
  - A decision tree on the capture identifier alone reached 0.983 under a random split and 0.000 under a session-disjoint split.
  - Distance-based rejection of unknown apps beat softmax thresholding, "but removing all metric objectives improved rejection". Class separation correlates with rejection quality at r = −0.88.
  - A metric-trained flow embedding beat four deep baselines but not gradient-boosted trees on 20 packet sizes.
  - Few-shot enrollment was flat within a corpus. Across corpora, 5 labelled flows per class recovered 91% of the deficit left by failed zero-shot transfer.
  - Source: [arXiv](https://arxiv.org/abs/2611.06290). The abstract gives no AUROC values; the "AUROC ≈ 0.93" in one search summary was not confirmed on the abstract page.
- **Unknown-Traffic Detection, Calibration and Shortcut Reliance in Distilled Encrypted-Traffic Classifiers over One Year** (Abbasi; arXiv 2609.31141, Sep 2026; pre-registered on OSF) **[preprint]**. On CESNET-TLS-Year22, 18 test windows over 35 weeks. The unknown-detection comparison depends on the scoring rule: the teacher detects unknown traffic 0.073 AUROC better than the direct student with a feature-space detector, but 0.000 better with the energy score. Only 2 of 10 hypotheses were supported. — [arXiv](https://arxiv.org/abs/2609.31141)
- **UDFS** (arXiv 2509.11157) **[preprint; snippet-level]**. Argues that one global threshold ignores per-class separability. It learns per-class prototype boundaries and dynamic thresholds. — [arXiv](https://arxiv.org/html/2509.11157)
- **FG-SAT** (arXiv 2408.14122) **[preprint; snippet-level]**. A probability threshold of 0.975: about 85% of known flows score above it and about 70% of unknown flows fall below it. — [arXiv](https://arxiv.org/pdf/2408.14122)
- **OpenCBD** (Hu et al., Wireless Comm. & Mobile Computing 2022) **[peer-reviewed; snippet-level]**. The threshold is set from outlier scores on training data (last 1% of sorted outliers). — [Wiley](https://onlinelibrary.wiley.com/doi/10.1155/2022/1746373)
- **DSCU, data-skew-based unknown TLS app classification** (FGCS 2022) **[peer-reviewed; snippet-level]**. Per-class decision boundaries; the authors say this avoids retuning a global threshold when the unknown ratio changes. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0167739X22002655)
- **Deep Learning for Encrypted Traffic Classification and Unknown Data Detection** (Sensors 2022) **[peer-reviewed; snippet-level]**. Operating point of 0.97 DNN confidence. — [MDPI](https://www.mdpi.com/1424-8220/22/19/7643)
- **Bernaille et al., Early Application Identification** (CoNEXT 2006) **[peer-reviewed; abstract-level]**. Clustering on the first packets also flagged *new* applications as unknown "with about 60% probability". This is an early open-set result. — [Lancaster eprint](https://eprints.lancs.ac.uk/id/eprint/2603)
- **A Critical Study of Few-shot Learning for Encrypted Traffic Classification** (Akbari, Tahmid, Malekghaini, Salahuddin, Limam, Boutaba, Mathieu, Moteau, Tuffin; CNSM 2023) **[peer-reviewed]**. Six ISP-level datasets (2019–2021) and two client-side datasets, using matching networks. "The dataset-specificity of deep learners carries over to few-shot meta-learning." "A traditional classifier consistently outperforms the few-shot classifier when trained and evaluated on" the same dataset. Few-shot wins only in some cross-dataset settings. — [PDF](https://rboutaba.cs.uwaterloo.ca/Papers/Conferences/2023/AkbariCNSM23.pdf)
- **FineNet** (IEEE, 2024): a triplet network with a Transformer for few-shot mobile encrypted traffic, reported "at least 2.4%" over SOTA in few-shot settings. **POPNet**: a K-tuplet network with a kernel distance metric for few-shot ETC. Both **[snippet-level]**. — [IEEE FineNet](https://ieeexplore.ieee.org/document/10570907/); [POPNet (ResearchGate)](https://www.researchgate.net/publication/344894498_A_Glimpse_of_the_Whole_Path_Optimization_Prototypical_Network_for_Few-Shot_Encrypted_Traffic_Classification)
- **M3S-UPD** (arXiv 2505.21462) **[preprint; title-level]**. Multi-stage SSL for fine-grained ETC with "unknown pattern discovery". This is related to Net-JEPA's A3 idea of HDBSCAN on unknown embeddings. — [arXiv](https://arxiv.org/pdf/2505.21462)
- **Triplet Fingerprinting (website fingerprinting).** A search summary credits Sirinam et al. with pretraining a triplet network on non-target traffic and then identifying websites with 5 samples per site. — [snippet via FineNet/related search](https://ieeexplore.ieee.org/document/10570907/). Not verified from the primary source in this session; my prior knowledge is that it is Sirinam, Mathews, Rahman, Wright, "Triplet Fingerprinting", ACM CCS 2019. Verify before citing.
- 2026 systematic review of data-efficient/adaptive ETC under TLS 1.3/QUIC (Computers 15(5):319) **[peer-reviewed; not read]**. — [DOI](https://doi.org/10.3390/computers15050319)

### Inferences
- Standard: kNN/prototype distance for "unknown", calibrating thresholds on validation data, and few-shot enrollment by adding support embeddings (in effect matching/prototypical networks). Net-JEPA should cite these rather than claim them.
- Distinctive in Net-JEPA: abstention at two levels ("unknown" vs "category / unknown app"). I found no traffic paper with category-level open-set output. Possibly novel; claim it carefully.
- Major pitfall for the design: 2611.06290 reports that metric objectives can hurt unknown rejection (tight known-class clusters absorb unknowns). Net-JEPA should run an ablation: unknown AUROC with JEPA-only embeddings vs JEPA+SupCon. This preprint's split-protocol finding also mirrors Net-JEPA's own capture-level leakage experience (99.7% → ~75%), so it is a strong supporting citation for GroupShuffleSplit-by-capture.
- Calibrate per category (per-class thresholds, as UDFS and DSCU argue), not one global threshold. Report unknown-detection AUROC/FPR@95TPR using held-out *apps* (leave-app-out), not just held-out flows.
- Expect A1 (few-shot add-app) to be weak within a source and more useful cross-source (Akbari 2023; 2611.06290).

### Gaps
- Did not retrieve AUROC numbers or calibration protocols from full texts of UDFS, OpenCBD or DSCU.
- Triplet Fingerprinting primary source not fetched.
- No open-set results specific to 5G/cloud-gaming/metaverse traffic were found.

---

## Q3. Class-incremental / continual learning for traffic classification

### Takeaway
Class-incremental learning (CIL) for traffic is an active area (2021–2025). Nearly all methods fine-tune the network and fight catastrophic forgetting with exemplar replay, generative replay or distillation. Net-JEPA's A1 freezes the encoder and appends to a kNN index, so known classes are untouched by construction. This is closer to "frozen feature extractor plus prototype/kNN" few-shot CIL, which has a precedent in a frozen-ViT intrusion-detection method. The fallback "short fine-tune with replay" is standard.

### Cited Findings
- **A First Look at Class Incremental Learning in Deep Learning Mobile Traffic Classification** (arXiv 2107.04464, 2021). Tracks forgetting via F1 on base vs new classes over repeated updates. — [arXiv](https://arxiv.org/html/2107.04464v1)
- **Benchmarking Class Incremental Learning in Deep Learning Traffic Classification** (Bovenzi et al., IEEE TNSM 2023 per my recollection; venue not verified here) **[snippet-level]**. Bigger increments tend to produce more forgetting. — [ResearchGate](https://www.researchgate.net/publication/371599838_Benchmarking_Class_Incremental_Learning_in_Deep_Learning_Traffic_Classification)
- **ILETC** (Computer Networks 2023) **[peer-reviewed; snippet-level]**: WGAN-GP generative replay plus an exemplar set. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1389128623000476)
- **Incremental encrypted traffic classification via contrastive prototype networks** (Computer Networks 2024) **[peer-reviewed; snippet-level]**: prototype-guided replay, addressing ambiguity and imbalance. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1389128624004237)
- **HCA-Net** (Computers & Security 2024): hierarchical perception, contrastive loss and exemplar distillation. — [ACM DL](https://dl.acm.org/doi/10.1016/j.cose.2024.104195)
- **Explainable Few-Shot Class Incremental Learning for Mobile Network Traffic Classification** — [ResearchGate](https://www.researchgate.net/publication/383602363_Explainable_Few-Shot_Class_Incremental_Learning_for_Mobile_Network_Traffic_Classification). A separate few-shot intrusion-detection CIL method freezes a ViT feature extractor so features do not change during increments (per search summary; the specific paper was not pinned down).
- **GAN-based incremental learning for traffic** — [ResearchGate](https://www.researchgate.net/publication/384004680_Incremental_learning_for_network_traffic_classification_using_generative_adversarial_networks); **DRnet** for malicious-traffic small-sample incremental learning — [MDPI](https://www.mdpi.com/2079-9292/12/12/2668)
- **Drift-oriented Self-evolving Encrypted Traffic Application Classification for Actual Network Environment** (arXiv 2501.04246) **[preprint; title-level]** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2501.04246)

### Inferences
- A frozen encoder plus a non-parametric index is a legitimate and cheap CIL baseline. Its known weakness is that new classes that do not separate in the frozen embedding stay poor, which Net-JEPA already anticipates. E7 should compare against at least one replay-based CIL baseline and report old-class and new-class F1 separately (the protocol of 2107.04464).
- Novelty claim: weak. "Few-shot add-app to a kNN index" is standard. The two-level placement (a new app into one category's stage-2 index) is a small design detail.

### Gaps
- Did not verify the exact venue and numbers of the benchmarking CIL paper or the frozen-ViT IDS paper.

---

## Q4. Unsupervised domain adaptation and concept drift in traffic classification

### Takeaway
Drift in real traffic is large and can be abrupt: up to −13.5 accuracy points within a week in CESNET-QUIC22, and step changes in CESNET-TLS-Year22 caused by peering changes and even by the flow exporter software. Handshake-dependent features drift the most. UDA for traffic exists (MMD/DAN-style, GAN-style, DANN variants), but evidence that it fixes temporal or cross-network drift is thin. I found no traffic paper that uses *continued self-supervised pretraining on unlabelled target traffic* as the adaptation mechanism. That would be Net-JEPA's most defensible novelty in A2, but it is unverified as novel. Drift-detection work exists (MFWDD, CNSM 2024; a drift-based dataset stability benchmark).

### Cited Findings
- **CESNET-TLS-Year22** (Hynek, Luxemburk, Pešek, Čejka, Šiška; *Scientific Data* 2024) **[peer-reviewed]**:
  - A NN trained on week T and tested on T+1…T+8 averages 96.3% accuracy at T+1, dropping to 90.5% at T+8; average validation accuracy is 97.2%.
  - Natural drift: week 6, a peering link re-established on 7.2.2022 raised the Google share, giving a "step-change of the data and label distributions"; small drops in weeks 27, 33, 44 and 49 (holidays).
  - Artificial drift: week 10, a new ipfixprobe version on 9.3.2022 skipped retransmitted packets, giving a "steep drop in the model performance". The authors say this "cannot be considered natural".
  - They recommend using weeks 1–9 and 11–52 as separate periods.
  - Source: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11489426); [Nature](https://www.nature.com/articles/s41597-024-03927-4)
- **Encrypted traffic classification: the QUIC case** (Luxemburk, Hynek, Čejka; TMA 2023) **[peer-reviewed]**:
  - Trained on week 1 of CESNET-QUIC22 (102 services, up to 88% accuracy). Between test weeks 2 and 3, LightGBM accuracy dropped 87.34% → 77.89% (−9.45) and mm-CNN 86.27% → 72.79% (−13.48). The IP baseline stayed stable.
  - The cause is attributed to a Google TLS certificate size change (two SANs added on 1 Nov 2022). The `*.google.com` certificate size changed 8 times between 1.11.2022 and 28.2.2023.
  - Zeroing the first 8 packets (handshake) cut the drop to −3.15 (mm-CNN) and −3.59 (LightGBM), at a significant cost in recall.
  - "Substantial data drift can develop within a single week." Features: sizes, directions and IPTs of the first 30 packets.
  - Source: [TMA 2023 PDF](https://tma.ifip.org/2023/wp-content/uploads/sites/12/2023/06/tma2023-final13.pdf)
- **Malekghaini et al., "Deep learning for encrypted traffic classification in the face of data drift: An empirical study"** (Computer Networks vol. 225, 109648, 2023) **[peer-reviewed; abstract-level]**. Effect of drift on two SOTA classifiers using ISP data. The IFIP Networking 2022 precursor used five real-world datasets collected over more than 2 years from a major ISP. The associated thesis proposes AutoML4ETC. — [PDF](https://rboutaba.cs.uwaterloo.ca/Papers/Journals/2023/MalekghainiComputerNetworks2023.pdf); [IFIP'22 PDF](https://rboutaba.cs.uwaterloo.ca/Papers/Conferences/2022/MalekghainiIFIP22.pdf); [thesis](https://uwspace.uwaterloo.ca/handle/10012/19058)
- **MFWDD: Model-based Feature Weight Drift Detection** (CNSM 2024) **[peer-reviewed; not read]**. A drift detector evaluated on CESNET data; a search summary says it identifies 10 main drift events in Year22 (unverified). — [IFIP DL PDF](https://dl.ifip.org/db/conf/cnsm/cnsm2024/1571049239.pdf)
- **Drift-Based Dataset Stability Benchmark** (arXiv 2512.23762, CTU/CESNET) **[preprint; not read]** — [arXiv](https://arxiv.org/html/2512.23762)
- Snippet-only claims (unverified, do not cite without reading):
  - a "FLARE" preprint says Year22 shows no noticeable macro-F1 decline over 3 weeks, QUIC22 drops about 10.14 points, and a one-week-trained model still has 75.16% macro-F1 after about a year;
  - CAPE-Net (Research Square preprint) proposes conformal, drift-aware early-exit classification and says its maintenance loop slows degradation over 10 weeks;
  - source: [CAPE-Net](https://www.researchsquare.com/article/rs-10360175/v1).
- **2611.06290** **[preprint]**: on one month of backbone QUIC, temporal splits were statistically indistinguishable from session-disjoint, while server-disjoint cost 0.192 macro-F1. A search summary says the authors caution that a short corpus cannot show drift resistance. — [arXiv](https://arxiv.org/abs/2611.06290)
- **UDA for traffic**:
  - **Encrypted Traffic Classification Through Deep Domain Adaptation Network With Smooth Characteristic Function** (IEEE TNSM 2025) **[peer-reviewed; snippet-level]**: a DAN-style discrepancy method, up to 99% accuracy, 3 ms execution — [ACM DL](https://dl.acm.org/doi/10.1109/TNSM.2025.3534791)
  - **Cross-domain Network Traffic Classification Using Unsupervised Domain Adaptation** (Li et al., ~2020; marginal plus conditional distribution difference, reportedly beats TCA) — [ResearchGate](https://www.researchgate.net/publication/339651894_Cross-domain_Network_Traffic_Classification_Using_Unsupervised_Domain_Adaptation)
  - **Training Robust Classifiers for Classifying Encrypted Traffic under Dynamic Network Conditions** (12 months of TLS from a malware sandbox and two enterprise networks; GAN-style UDA; the summary says feature engineering was decisive; not read) — [ResearchGate](https://www.researchgate.net/publication/397881876_Training_Robust_Classifiers_for_Classifying_Encrypted_Traffic_under_Dynamic_Network_Conditions)
  - **UDAMNTD** (malicious traffic UDA across CICIDS2018, CIC-DDoS2019, BoT-IoT, MAWIFlow) — [ACM DL](https://dl.acm.org/doi/10.1145/3837765)
  - **FG-SAT**: "flow graph … under environment shifts" — [arXiv 2408.14122](https://arxiv.org/pdf/2408.14122)
  - **SEROA**: stable representation and online adaptation **[preprint, 2026, title-level]** — [arXiv 2611.07550](https://arxiv.org/pdf/2611.07550)
  - DANN background (gradient reversal layer; incremental DANN) — [arXiv 2001.04129](https://arxiv.org/pdf/2001.04129)
- **Label shift in traffic**: "Towards Label Shift Adaptation for Robust IoT Device Identification" (CPSIoTSec 2025) uses IPFIX from 12 households, treats traffic-volume changes as label shift, and finds quantification-based prior estimation helps but choosing the method "is nontrivial". — [ACM DL](https://dl.acm.org/doi/abs/10.1145/3733801.3764204); [PDF](https://www2.ee.unsw.edu.au/~hhabibi/pubs/conf/25cpsiotsec-labelshift.pdf)
- **Universal Embedding Function for Traffic Classification via QUIC Domain Recognition Pretraining** (Luxemburk & Hynek, arXiv 2502.12930) **[preprint; title-level]**: pretraining for transfer, relevant to A2 as a supervised-pretraining alternative. — [arXiv](https://arxiv.org/pdf/2502.12930)

### Inferences
- Re-centering (shifting embedding means) is a standard and cheap trick, analogous to feature-statistics or BN re-estimation test-time adaptation. Continued self-supervised pretraining on target-domain unlabelled data is standard in NLP/vision ("domain-adaptive pretraining"). In traffic I found no paper doing it with a JEPA/SSL encoder for cross-network adaptation, so it is plausibly novel *in this domain*. State this as "to our knowledge" and verify further.
- Strong pitfalls to cite in the paper:
  - drift caused by measurement tooling (an exporter update) can look like concept drift, which matters because Net-JEPA's dual-source setup (VLC vs 5G captures, different tools) may embed capture-tool artefacts;
  - handshake-packet features (certificate sizes) are the most drift-prone, and dropping them stabilises at a recall cost;
  - abrupt weekly drift means drift monitoring (A3) should operate on short windows.
- The A2 guard ("accept only if source accuracy does not drop and the unknown rate falls / nDPI agreement rises") is reasonable. The unknown rate can fall simply because thresholds become looser in a shifted space, so pair it with nDPI agreement.
- DANN for traffic exists but has thin, mostly in-lab evidence. Keeping it optional is consistent with the literature.

### Gaps
- No full-text check of MFWDD, the Drift-Based Stability Benchmark, the TNSM 2025 DAN paper, or Malekghaini 2023 results.
- No traffic-specific test-time adaptation (TENT-style) paper was found within budget.
- Whether "continued SSL pretraining on target traffic" exists in the traffic literature was not exhaustively searched. This is the key novelty check left open.

---

## Q5. Early (anytime) traffic classification

### Takeaway
Early classification from the first few packets is a 20-year-old standard (Bernaille 2006: 4–5 packets, >80–90% on known apps). Confidence-gated cascades with multiple exit points exist for encrypted traffic (ECHO, 2024; CAPE-Net, unverified). Net-JEPA's "one encoder trained on random-length windows, per-N kNN index and thresholds, stop at the first N where both stages are confident" is **standard in concept**. The two-stage stopping rule and per-N kNN thresholds calibrated for a target precision are minor variants. One pitfall: early packets are handshake-heavy, and handshakes are the most drift-prone part of the flow (Q4).

### Cited Findings
- **Bernaille, Teixeira, Akodkenou, Soule, Salamatian, "Traffic Classification on the Fly"** (ACM SIGCOMM CCR 2006) **[peer-reviewed; summary-level]**. Sizes of the first 5 data packets of a TCP connection (control packets ignored), K-means; ">80% of flows correctly identified for almost all applications" (CAIDA summary). — [CAIDA bib](https://www.caida.org/archive/networkingbib/entries/bernaille06traffic/)
- **Bernaille, Teixeira, Salamatian, "Early Application Identification"** (ACM CoNEXT 2006, Best Paper per Lancaster record) **[peer-reviewed; abstract-level]**. Traces from 8 networks; size and direction of the first few packets; K-means, GMM and spectral clustering. "The first four packets of a TCP connection are sufficient to classify known applications with an accuracy over 90%"; new applications are flagged unknown with about 60% probability. — [Lancaster eprint](https://eprints.lancs.ac.uk/id/eprint/2603); [CAIDA bib](https://caida.org/archive/networkingbib/entries/bernaille06early)
- **Bernaille & Teixeira, "Early Recognition of Encrypted Applications"** (PAM 2007): SSL apps, >85% accuracy from packet sizes (summary-level). — [CAIDA bib](https://caida.org/archive/networkingbib/entries/bernaille07early); [slides](https://www.slideshare.net/slideshow/slides-pam2007/46679567)
- **ECHO, "Non-uniformity is All You Need: Efficient and Timely Encrypted Traffic Classification"** (arXiv 2406.01852, 2024) **[preprint; abstract-level]**. A cascade of classifiers with different exit times that emits a label once confidence is high enough; "reduces the average classification latency by up to 90%"; many flows can be classified early. — [arXiv](https://arxiv.org/abs/2406.01852)
- **Early Online Classification of Encrypted Traffic Streams** (INFOCOM workshop 2019, Linköping) **[peer-reviewed; snippet-level]**. Notes early classification "can easily be combined with re-classification later in the flow". — [PDF](https://www.ida.liu.se/~nikca89/papers/iccn19infocom.pdf)
- **FastFlow: Early Yet Robust Network Flow Classification using the Minimal Number of Time-Series Packets** (arXiv 2504.02174) **[preprint; title-level only]**. Directly relevant to "minimal packets", but not read. — [arXiv](https://arxiv.org/pdf/2504.02174)
- **Early Traffic Classification With Encrypted ClientHello: A Multi-Country Study** **[not read]** — [ResearchGate](https://www.researchgate.net/publication/384426166_Early_Traffic_Classification_with_Encrypted_ClientHello_a_Multi-Country_Study)
- **CESNET practice**: the CESNET-QUIC22 and TLS models use sizes, directions and IPTs of the *first 30 packets* (TMA 2023). — [TMA 2023 PDF](https://tma.ifip.org/2023/wp-content/uploads/sites/12/2023/06/tma2023-final13.pdf)
- **Earliness vs accuracy trade-off** in early detection: raising the threshold reduces false positives but "degrades the earliness" (Early Detection of Network Attacks Using Deep Learning, arXiv 2201.11628). — [arXiv](https://arxiv.org/pdf/2201.11628)
- **Pitfalls with DL early classification**: a commercial-grade dataset study (Huawei, arXiv 2104.03182) discusses lessons with hundreds of encrypted and zero-day apps. The survey claim "first 10 to 30 packets suffice in many datasets" comes from search summaries of related surveys and is unverified. — [arXiv 2104.03182](https://arxiv.org/pdf/2104.03182)
- **Adversarial angle**: NetGuise (arXiv 2610.27456, 2026, preprint) generates adversarial traffic to evade early-stage classifiers. — [arXiv](https://arxiv.org/html/2610.27456)

### Inferences
- A5 is standard practice. Cite Bernaille 2006 and ECHO 2024 as precedent. A possibly novel element is a single SSL encoder with per-N non-parametric indices and per-N calibrated thresholds for a target precision, plus a two-level stop rule. Its novelty is incremental.
- 8/16/32/64 fits the literature. CESNET uses 30 packets; Bernaille used 4–5 TCP data packets for 2006-era apps. Modern encrypted apps (QUIC, video) likely need more, so report a full accuracy-vs-N curve.
- Pitfall: when tested on the D2 condition (handshake cut) or across drift, early-N accuracy may collapse because the first packets are the handshake (TMA 2023). Report early-N results under D2.
- Calibrating "confident at N" with conformal prediction would give a principled per-N precision guarantee. CAPE-Net reportedly does this, but it is unverified.

### Gaps
- Exact Bernaille tables (accuracy per number of packets) were not read. Numbers come from CAIDA/abstract summaries.
- ECHO's datasets and accuracy-vs-latency curves were not read.
- Did not find a published accuracy-vs-N curve on CESNET datasets within budget.

---

## Q6. Quantification (class-prevalence estimation) for traffic shares

### Takeaway
Quantification (CC, ACC, PCC/PACC, EM/SLD) is a mature ML subfield with verified canonical references: Forman 2008 (DMKD), Saerens et al. 2002 (Neural Computation), and the QuaPy library (CIKM 2021). I found almost no work applying it to network-traffic application shares. The closest is a 2025 IoT device-identification label-shift paper. Net-JEPA's per-pcap ACC-corrected app distribution therefore looks **novel as an application** in traffic classification, but the method is standard. ACC assumes prior-probability shift (P(x|y) fixed). Under the covariate or concept drift documented in Q4 this assumption breaks, and that is the main pitfall.

### Cited Findings
- **Forman, G. (2008). "Quantifying counts and costs via classification."** *Data Mining and Knowledge Discovery* 17(2): 164–206, DOI 10.1007/s10618-008-0097-y **[peer-reviewed; citation verified]**. It defines count and cost quantification, uses text benchmarks, and argues quantification has a different utility model and can be useful even when classifier accuracy is poor. The keywords include concept drift. — [Springer](https://link.springer.com/doi/10.1007/s10618-008-0097-y); [Bohrium summary](https://www.bohrium.com/paper-details/quantifying-counts-and-costs-via-classification/811916295514619904-2623). (The proposal's "verify before citing": verified.)
- **ACC** corrects the classify-and-count estimate using TPR/FPR (or, multiclass, the confusion matrix) estimated by k-fold cross-validation on training data (Forman 2008). PCC/PACC are probabilistic variants (Bella et al. 2010). — [Moreo et al., Multi-Label Quantification, arXiv 2211.08063](https://arxiv.org/pdf/2211.08063); [A Comparative Evaluation of Quantification Methods, arXiv 2103.03223](https://arxiv.org/pdf/2103.03223)
- **Saerens, Latinne, Decaestecker (2002). "Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure."** *Neural Computation* 14(1): 21–41, DOI 10.1162/089976602753284446 **[peer-reviewed; verified]**. An EM procedure that re-estimates test priors and adjusts posteriors; reported superior to the standard estimator; includes a test for whether priors changed. — [Crossref](https://api.crossref.org/works/10.1162%2F089976602753284446); [ULB PDF](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf); [mlanthology](https://mlanthology.org/neco/2002/saerens2002neco-adjusting)
- **QuaPy** (Moreo, Esuli, Sebastiani; CIKM 2021): an open-source Python framework for quantification with baselines (CC, ACC, PCC, PACC, EMQ/SLD, etc.), model selection, and evaluation protocols (e.g. APP); BSD-3; pip-installable. — [GitHub HLT-ISTI/QuaPy](https://www.github.com/HLT-ISTI/QuaPy); [PyPI](https://pypi.org/project/QuaPy/0.1.7); [paper PDF (Zenodo)](https://zenodo.org/records/5560941/files/SubmittedVersion.pdf). Related: LeQua@CLEF2022 shared task — [arXiv 2111.11249](https://arxiv.org/pdf/2111.11249)
- **Label-shift quantification in traffic**: IoT device identification from IPFIX in 12 households; quantification methods "can help adapt traffic classifiers to label shifts", but choosing one is "nontrivial". — [ACM DL](https://dl.acm.org/doi/abs/10.1145/3733801.3764204)
- **Assumption caveat**: graph quantification work reports that the prior-shift assumption behind ACC "is often not applicable" in non-i.i.d. settings. — [Adjusted Count Quantification Learning on Graphs, arXiv 2503.09395](https://arxiv.org/html/2503.09395). Also "Robust Label Shift Quantification" — [arXiv 2502.03174](https://arxiv.org/pdf/2502.03174)
- An "Extensible ML for Encrypted Network Traffic Application Labeling via Uncertainty Quantification" paper (arXiv 2205.05628) exists, but it is about *uncertainty* quantification, not prevalence. Do not confuse the two. — [arXiv](https://arxiv.org/pdf/2205.05628)

### Inferences
- Novel as an application: per-pcap two-level (category, then app-within-category) adjusted shares. I found no traffic paper doing prevalence correction of app shares. Hierarchical ACC is a simple composition but was not found in the quantification literature in this search either (QuaPy covers multi-label, not hierarchical). Verify further before claiming it.
- Pitfalls:
  1. ACC needs P(x|y) to be the same in validation and deployment. Cross-network or temporal drift (Q4) violates this, so ACC can over-correct.
  2. With an "unknown" bucket, the confusion matrix must include the abstain column, and shares should be computed over the known classes after unknowns are removed. Otherwise unknown-app flows bias the correction.
  3. Multiclass ACC can produce negative or above-1 estimates, so clip and renormalise (standard practice in QuaPy).
  4. Per-pcap sample sizes are small (tens of flows), so ACC variance will be high. Report bootstrap CIs.
  5. Flow-count shares vs byte shares: ACC corrects counts. Correcting byte shares requires cost quantification, which is Forman's "costs" variant, so cite him for that too.
- Use QuaPy as the reference implementation and test harness (APP protocol) even if the production code is custom. Compare CC, ACC, PACC and EMQ.

### Gaps
- No paper found applying ACC, EM or other quantification to application-share estimation in traffic monitoring. Possibly it exists under different terms (e.g. "traffic matrix / application mix estimation"), which was not searched within budget.
- Forman 2008 full text not read; its exact multiclass formulation was not checked here.
