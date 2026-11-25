# Datasets, labelling and evaluation pitfalls in encrypted traffic classification; ECH/DoH impact (for Net-JEPA's evaluation design)

Research date: 2026-11-25. About 23 tool calls. "Fetched" means I read the page itself. "Snippet" means the claim comes only from search-result text and should be checked before it is quoted. Peer-review status is given for each paper.

## (a) Which datasets and benchmarks a credible paper should use, and their known problems

### Takeaway
A credible paper should include at least one large, modern, per-flow-labelled backbone dataset (the CESNET family, with official DataZoo splits) and one recent TLS 1.3 benchmark (CipherSpectrum). Legacy datasets (ISCX VPN-nonVPN 2016, USTC-TFC2016) belong in E0 only, and only with caveats: the S&P 2025 SoK reports that most encrypted-traffic classifiers were actually evaluated on largely unencrypted legacy traffic. Net-JEPA's own three sources are all single-app, per-capture-labelled sets, and two of them have important documentation gaps.

### Cited Findings
**CESNET family (Czech national research network backbone)**
- CESNET-QUIC22 (Data in Brief, Feb 2023, peer-reviewed): 153M QUIC flows from 100 Gbps backbone lines, 102 service labels. Labels come from the SNI in QUIC handshakes. `servicemap.csv` includes the SNI domains used for labelling. The authors argue that few-class datasets do not transfer to deployment — [PMC9851865](https://pmc.ncbi.nlm.nih.gov/articles/PMC9851865/); [Zenodo v3](https://zenodo.org/record/7409923) (snippet).
- The CESNET-QUIC22 project page breaks the labels into 27 Google services, 9 Meta services and 3 background classes. It notes that SNI extraction is harder in QUIC than in TLS because of handshake obfuscation. The page is unfinished ("Download link to be added") — [netmon.fit.cvut.cz](https://netmon.fit.cvut.cz/datasets/cesnet-quic22/) (snippet).
- CESNET-TLS-Year22 (Hynek et al., Scientific Data, Oct 2024, peer-reviewed, DOI 10.1038/s41597-024-03927-4): one year of backbone TLS flows with packet sequences, ClientHello fields and 180 web-service labels. It is designed for time-aware evaluation (train on one period, test on later ones) and has a data-drift-analysis section. The authors recommend loading it through the CESNET DataZoo library — [PMC11489426](https://pmc.ncbi.nlm.nih.gov/articles/PMC11489426/); [Zenodo 10608607](https://zenodo.org/records/10608607) (snippet).
- Soukup et al., "Drift-Based Dataset Stability Benchmark" (arXiv 2512.23762, Dec 2025, **preprint**), applies a concept-drift-based dataset stability workflow to CESNET-TLS-Year22 — [arXiv](https://arxiv.org/abs/2512.23762v1) (snippet).
- Known issue that matters for Net-JEPA: CESNET flows are built by one flow exporter with fixed fields, so they enter as fidelity level C (first N packets) and cannot be re-extracted from pcaps. The labels are SNI-derived, so they inherit SNI limits (shared CDN names, labelling only what has an SNI). This is an inference from the dataset descriptions above.

**CipherSpectrum (2024–2025)**
- Introduced with Wickramasinghe, Shaghaghi, Tsudik and Jha, "SoK: Decoding the Enigma of Encrypted Network Traffic Classifiers", IEEE S&P 2025, pp. 1825–1843 (**peer-reviewed**). It has 40 domain classes × 1,000 sessions × 3 TLS 1.3 AEAD suites (AES-128-GCM, AES-256-GCM, CHACHA20-POLY1305), giving 120,000 sessions. Data were collected Jan–Mar 2024 with customised Chromium and Firefox. Licence CC BY-NC 4.0 — [CipherSpectrum page](https://cgi.cse.unsw.edu.au/~cspectrum/) (snippet); [arXiv 2503.20093](https://arxiv.org/abs/2503.20093) (fetched).
- The SoK finds that "most proposed encrypted-traffic classifiers actually used unencrypted traffic" because of legacy datasets. Its 348 feature-occlusion experiments show design oversights causing overfitting — [arXiv 2503.20093](https://arxiv.org/abs/2503.20093) (fetched abstract). Legacy datasets are also said to contain deprecated suites (3DES, RC4) — [arXiv html v4](https://arxiv.org/html/2503.20093v4) (snippet).
- Size inconsistency: a later paper reports CipherSpectrum as 20,500 flows and 41 labels, which does not match the 120,000 sessions above. Unresolved — [search snippet via arXiv 2606.29909 / 2611.12442](https://arxiv.org/pdf/2611.12442).
- Caveat for Net-JEPA: CipherSpectrum classes are **domains** (website-fingerprinting-like), not apps. That fits Net-JEPA's `web_browsing` category poorly, because the proposal puts site names out of scope.

**MIRAGE-2019 / 2022 (Univ. Napoli)**
- MIRAGE-2019: 40 Android apps, more than 280 experimenters, 3 devices, licence CC BY-NC-ND 4.0 — [MIRAGE site](https://traffic.comics.unina.it/mirage/mirage-2019.html) (snippet).
- Ground truth is per-socket app attribution on the device. tcbench describes the column `flow_metadata_bf_label` as netstat-based — [tcbench mirage19](https://tcbenchstack.github.io/tcbench/datasets/install/mirage19). A 2021 paper describes strace logs as the socket→app source — [arXiv 2107.04464](https://arxiv.org/pdf/2107.04464). The descriptions conflict, so check against Aceto et al. 2019.
- I did not verify MIRAGE-AppAct (action-level labels).

**UTMobileNet2021 (UT Austin)**
- Per-packet CSVs in four folders (Deterministic Automated, Randomized Automated, Wild Test, Action-Specific Wild Test). Labels are encoded in file names — [tcbench utmobilenet21](https://tcbenchstack.github.io/tcbench/datasets/install/utmobilenet21) (fetched).
- tcbench documents these problems — [same page](https://tcbenchstack.github.io/tcbench/datasets/install/utmobilenet21) (fetched):
  - some CSV rows are broken;
  - missing values and mixed-type ports;
  - flows must be reassembled from packets;
  - the median flow has 2 packets;
  - filtering at ≥10 packets and ≥100 samples per app cuts 34,378 flows to 9,460;
  - Gmail, Messenger and Skype drop out without explanation;
  - the app count is given as 17 in one place and 16 in another;
  - the "80/10/10" split is actually about 81/9/10.
- Relevance: like the 5G set it is a packet-list CSV (fidelity level B), a second use case for the planned `wireshark_csv`-style converter.

**ISCX VPN-nonVPN 2016 and USTC-TFC2016**
- Several papers note problems with ISCX's "Browser" and "VPN-Browser" classes and drop them (12 labels kept) — [Sci. Reports 2025](https://www.nature.com/articles/s41598-025-94240-6) (snippet).
- A reproducibility study could not resolve labelling problems even after emailing the dataset authors, so it left those files unlabelled — [arXiv 2203.12410, "Towards Reproducible Network Traffic Analysis"](https://arxiv.org/pdf/2203.12410) (snippet).
- Both datasets are heavily class-imbalanced — [Sci. Reports 2025](https://www.nature.com/articles/s41598-025-94240-6) (snippet).
- A 2026 provenance SoK (preprint, below) reports label-agreement scores of 0.7589 for USTC-TFC2016 and 0.8956 for MIRAGE-2019 — [ResearchGate fragment](https://www.researchgate.net/publication/413926121_SoK_Where_Do_Flow_Labels_Come_From_Auditing_Label_Provenance_in_Encrypted_Traffic_Benchmarks) (snippet only).

**CIC datasets (CICIDS2017 and others, CICFlowMeter)**
- Engelen, Rimmer and Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study", IEEE S&P Workshops (DLS) 2021 (**peer-reviewed workshop**). It traces mislabelled and artefact flows to CICFlowMeter termination and timeout bugs — [IEEE Xplore 9474286](https://ieeexplore.ieee.org/document/9474286). This URL is from prior knowledge and was not fetched this session.

**Net-JEPA's current sources**
- **5G Traffic Datasets** (Choi, Kim and Ko, Kwangwoon Univ.; IEEE DataPort, DOI 10.21227/ewhk-n061, CC BY 4.0) — [IEEE DataPort](https://ieee-dataport.org/documents/5g-traffic-datasets) (fetched):
  - Capture: on-device with **PCAPdroid** on a Samsung Galaxy A90 5G (Snapdragon X50), on a live network of a major Korean operator.
  - Collection: one app at a time, no background traffic, May–Oct 2022, 328 h in total.
  - Apps: YouTube Live (GQUIC), AfreecaTV, Naver NOW, YouTube (QUIC), Netflix, Prime Video, Zoom, Teams, Meet, Zepeto, Roblox (RakNet), TFT, Battlegrounds, GeForce Now, KT GameBox.
  - Zepeto was captured while idle in "Camping" for 15 h. Roblox was driven by an auto-clicker for 25 h.
  - **A raw PCAP archive exists (`raw_pcap.zip`, 432.23 GB, needs a DataPort login).** This bears directly on open decision #3 and on PREPROCESSING_V2 "What is left" item 1.
  - The CSV conversion method and schema, the PCAPdroid version and the Android version are not documented.
  - Related paper: "ML-Based 5G Traffic Generation for Practical Simulations Using Open Datasets", IEEE Xplore 10268859.
- **VLC Data** (Rau, Herranz, Val, Perez; Universitat de València and MaxLinear Hispania; Zenodo 10.5281/zenodo.15121418, 1 Apr 2025, CC BY 4.0) — [Zenodo](https://zenodo.org/records/15121418) (fetched):
  - 58 pcapng files, about 24.26 GB.
  - Apps: Netflix and Prime (Firefox), Roblox (Windows, not in a VM), Teams (Firefox), web (Wikipedia, BBC, Google, LinkedIn, Amazon, OWIN6G), Spotify desktop, YouTube 4K and Full HD.
  - Hosts: Linux and Windows. File names follow `<app>_<os>_<duration>m_<idx>.pcapng`.
  - **The capture tool, capture point and background-traffic handling are not documented.**
  - Some sessions include time spent in menus.
  - The record says 18.5 *hours* in one place, while the table total "18.5" appears to be in another unit. Unresolved.
  - Linked preprint: TechRxiv "A Novel Flow-Based Online Network Traffic Classification Using Machine Learning" (2025).
- **Kaggle cloud-gaming telemetry**: I could not identify the specific Kaggle dataset. Nearby alternatives exist:
  - a Stadia / GeForce Now / PSNow pcap sample from PoliTo — [IEEE DataPort](https://ieee-dataport.org/node/3525);
  - the LORIA cloud-gaming pcaps — [site](https://cloud-gaming-traces.lhs.loria.fr/);
  - an IMC 2025 paper (per its arXiv text) with 531 labelled cloud-gaming sessions and Xbox Cloud Gaming captures, whose release I have not confirmed — [arXiv 2509.19669](https://arxiv.org/pdf/2509.19669) (snippet);
  - GeForce NOW measurement traces — [arXiv 2401.06366](https://arxiv.org/pdf/2401.06366) (snippet).

### Inferences
- All three current sources use **capture-level labels on single-app sessions**. In the provenance SoK's terms this is "coarse inheritance" (below), so per-flow SNI/DNS relabelling (Step 5) is the right correction. The dominance fallback is exactly the inheritance mechanism the SoK warns about, which argues for keeping `eval_min_confidence: high`.
- The 5G raw pcaps on DataPort could move the 5G source from fidelity B to A. That would remove the CSV-converter shortcut risk for the two classes that exist only in 5G.
- A realistic E0 benchmark set:
  - CESNET-TLS-Year22 and CESNET-QUIC22 through DataZoo, for scale, per-flow labels and time-based splits;
  - CipherSpectrum, for TLS 1.3 realism;
  - MIRAGE-2019 and UTMobileNet2021, through tcbench's curated splits, for mobile-app comparisons;
  - ISCX and USTC only with explicit caveats.
- Source confound in VLC: OS and browser (Firefox vs Chrome vs the Spotify desktop app) co-vary with the class. The planned OS shortcut probe is therefore necessary.

### Gaps
- CESNET DataZoo split definitions and formats: the DataZoo docs were not fetched.
- I did not verify MIRAGE-2022 or MIRAGE-AppAct details, CIC dataset problems beyond Engelen, or duplicate-flow reports for ISCX and USTC (found none).
- The Kaggle cloud-gaming dataset is unidentified. Its capture setup and whether it has raw pcaps (the proposal assumes level A) need the actual link. The word "telemetry" suggests it may not have pcaps.
- The CipherSpectrum size discrepancy is unresolved.

## (b) Documented evaluation pitfalls and how the field addresses them

### Takeaway
2025–2026 work (SIGCOMM 2025, S&P 2025 and several preprints) shows that headline accuracies of pre-trained traffic models (ET-BERT, YaTC and similar) are largely produced by shortcuts:
- per-packet or random splits that leak flow identity;
- residual identifiers (IP, port, SNI, SII);
- label inheritance from the capture context.

Net-JEPA's capture-level splits, LOSO, identifier-invariance test and source probe directly answer these. The provenance SoK adds a risk Net-JEPA should address explicitly: same-run co-occurrence (context) features inflate accuracy.

### Cited Findings
- **"The Sweet Danger of Sugar: Debunking Representation Learning for Encrypted Traffic Classification"**, Zhao, Dettori, Boffa, Vassio and Mellia, ACM SIGCOMM 2025 (**peer-reviewed**):
  - The reported up-to-98% accuracies are "heavily influenced by data preparation problems" that create shortcuts. Without them the models "perform poorly" — [arXiv 2507.16438](https://arxiv.org/abs/2507.16438) (fetched); [ACM DL](https://dl.acm.org/doi/pdf/10.1145/3718958.3750498).
  - Prior works use a per-packet split, which lets packets of one flow appear in both train and test. Classifiers then exploit implicit flow IDs — [arXiv html](https://arxiv.org/html/2507.16438) (snippet).
  - Header handling varies by model: YaTC randomises IPs and zeroes ports; NetMamba and PacRep zero both; ET-BERT drops the IP header — (snippet, same source).
  - The paper proposes Pcap-Encoder and argues for a "more conscious test design".
- **"Bias in the Shadows: Explore Shortcuts in Encrypted Network Traffic Classification"** (arXiv 2601.10180, 2026, **preprint**, venue not checked):
  - Removing SII or SNI drops accuracy across six datasets.
  - Keeping the identifiers raises flow-level macro-F1 from 60.04 to 85.23% for ET-BERT and from 74.42 to 92.92% for YaTC — [arXiv](https://arxiv.org/pdf/2601.10180) (snippet).
- In the S&P 2025 SoK (**peer-reviewed**), randomising leakage-associated features dropped ET-BERT's accuracy by 0.32 (to 0.59) and YaTC's by 0.25 (to 0.68) — [arXiv 2503.20093](https://arxiv.org/pdf/2503.20093) (snippet; numbers not verified in the full text).
- **"SoK: Where Do Flow Labels Come From? Auditing Label Provenance in Encrypted Traffic Benchmarks"**, Huang and Yang, arXiv 2609.02140, Sep 2026 (**preprint**) — [arXiv](https://arxiv.org/abs/2609.02140) (fetched):
  - Two failure modes: "coarse inheritance" (session or run labels propagated to flows the evidence does not cover) and "overstrict filtering" (keeping only self-attesting flows).
  - None of the 14 audited benchmark entries exposes a countable pre-selection population.
  - Downstream papers' task definitions disagree with the recovered record in 8 of 23 cells.
  - With strict side-channel features, the balanced-accuracy ceiling on inherited public benchmarks is 0.56–0.76.
  - **Only 24.95% of connections in the authors' fully captured corpus carry their own observable SNI.**
  - Discarded connections raise macro accuracy from 0.44 to 0.65 through **same-run co-occurrence features**.
- Further 2026 preprints in the same vein, not read:
  - "Shortcut in Generalization: Rethinking Evaluation" — [arXiv 2610.17961](https://arxiv.org/pdf/2610.17961);
  - "Understanding Self-Supervised Representation Learning for Encrypted Traffic" — [arXiv 2611.07452](https://arxiv.org/html/2611.07452);
  - "The Colossus with Feet of Clay: Debunking Encrypted Traffic Classifiers under PQC Evolution" — [arXiv 2608.22683](https://arxiv.org/pdf/2608.22683).
- **Arp et al., "Dos and Don'ts of Machine Learning in Computer Security"**, USENIX Security 2022 (**peer-reviewed**). It catalogues pitfalls including sampling bias, label inaccuracy, data snooping, spurious correlations and inappropriate baselines — [USENIX](https://www.usenix.org/conference/usenixsecurity22/presentation/arp). URL and content summary from prior knowledge, not fetched.
- **Jacobs et al., "AI/ML for Network Security: The Emperor has no Clothes"**, ACM CCS 2022 (**peer-reviewed**). Its Trustee tool extracts decision-tree explanations from black-box models and exposes shortcut learning and out-of-distribution failures, including on CIC-IDS-style data — [ACM DOI 10.1145/3548606.3560609](https://dl.acm.org/doi/10.1145/3548606.3560609). From prior knowledge, not fetched.
- Temporal drift: CESNET-TLS-Year22 was explicitly built for evaluation on later test periods — [PMC11489426](https://pmc.ncbi.nlm.nih.gov/articles/PMC11489426/). The drift-stability benchmark is a preprint — [arXiv 2512.23762](https://arxiv.org/abs/2512.23762v1).
- Replication infrastructure: tcbench (curated MIRAGE and UTMobileNet splits plus IMC23 artefacts) — [tcbench](https://tcbenchstack.github.io/tcbench/datasets/install/utmobilenet21). I believe the IMC23 artefacts belong to Finamore et al.'s IMC 2023 replication paper on FlowPic and contrastive learning, but the page does not name the paper.

### Inferences
- Net-JEPA's choices are each backed by these findings:
  - E1 capture-level splits answer per-packet and per-flow split leakage;
  - Step 6's identifier ban and invariance test answer IP, port and SNI shortcuts;
  - E3 LOSO and the source probe answer exporter and source artefacts;
  - the Step 5 audit answers coarse inheritance.
- The provenance SoK's co-occurrence finding is direct external evidence for the §4.11 risk ("context can leak labels"). Cite it to justify training on synthetic mixtures and reporting context purity.
- Running ET-BERT and YaTC baselines on Net-JEPA's capture-level splits with identifiers stripped is now standard practice (Sweet Danger, Bias in the Shadows). Expect much lower baseline numbers than published, and report both E0 and strict results.
- The previously recorded 99.7% → 75.3% drop after the capture-level fix (project memory) matches the size of drops reported in the literature.

### Gaps
- Arp, Jacobs and Engelen were not re-fetched this session. Their URLs and summaries come from prior knowledge and should be checked before citing.
- I did not find an independent replication that reruns ET-BERT or YaTC with their original code under capture-level splits on the original datasets. The Sweet Danger paper is the closest; its exact numbers were not extracted.
- I found no dedicated paper quantifying random-flow vs capture or time splits on the 5G or VLC datasets specifically.

## (c) Do SNI/ECH/DoH trends make metadata-only classification a real gap? Also nDPI as ground truth

### Takeaway
ECH is now a standard (RFC 9849). Clients enable it by default: Chrome since 117 (Sept 2023) and Firefox since 119, both gated on DoH and HTTPS DNS records. Measured **server-side** deployment, however, is still almost entirely Cloudflare, and actual ECH use was tiny in early 2025. The gap is therefore real but growing, not dominant. The stronger present-day argument is that even without ECH most connections lack their own SNI (24.95% in one corpus). Studies that validated nDPI against ground truth are about a decade old and predate TLS 1.3, QUIC and ECH.

### Cited Findings
**Standards**
- ECH is published as RFC 9849, "TLS Encrypted Client Hello" — [RFC Editor](https://www.rfc-editor.org/info/rfc9849/); [IETF PDF](https://www.ietf.org/ietf-ftp/rfc/rfc9849.pdf). Snippets put publication in 2025–2026; the exact date is not verified.
- The RFC tells client-facing servers to maximise the anonymity set — [RFC 9849](https://www.ietf.org/ietf-ftp/rfc/rfc9849.pdf) (snippet).
- Feisty Duck reported ECH "approved for publication" — [newsletter 127](https://www.feistyduck.com/newsletter/issue_127_encrypted_client_hello_approved_for_publication).
- DoH is RFC 8484 (2018), from prior knowledge and not fetched.

**Browsers**
- Firefox: ECH arrived in 118 and has been on by default since 119. It requires DoH, because keys come from HTTPS records fetched over DoH. It is disabled under family-safety software or enterprise management — [Mozilla support: ECH](https://support.mozilla.org/kb/understand-encrypted-client-hello); [Mozilla DoH](https://support.mozilla.org/kb/firefox-dns-over-https); [Bugzilla 1856928](https://bugzilla.mozilla.org/show_bug.cgi?id=1856928).
- Chrome: the "Intent to Ship: TLS ECH" thread (11 Sep 2023) targets M117 on desktop and Android — [blink-dev](https://groups.google.com/a/chromium.org/g/blink-dev/c/CmlXjQeNWDI/m/i23s-gm5AAAJ). A blink-dev message says ECH was at 10% of stable from 2023-08-31 — [mail-archive](https://www.mail-archive.com/blink-dev@chromium.org/msg07427.html).
- Chromium 117 (Chrome, Edge, Samsung Internet, Opera) enabled ECH by default where the site publishes HTTPS records — [Wikipedia](https://www.wikipedia.org/wiki/Encrypted_SNI) (secondary).

**Cloudflare**
- Cloudflare's ECH announcement — [Cloudflare blog](https://blog.cloudflare.com/announcing-encrypted-client-hello/); [Cloudflare docs](https://developers.cloudflare.com/ssl/edge-certificates/ech).
- A third-party guide says ECH is on by default for Free zones — [systemshardening](https://www.systemshardening.com/articles/network/encrypted-client-hello/) (secondary, not verified against Cloudflare).
- Cloudflare's default configuration accounts for more than 70% of domains with HTTPS records — [arXiv 2403.15672](https://arxiv.org/html/2403.15672v2) (snippet).

**Measured deployment**
- "Encrypted Client Hello Is Coming: A View from Passive Measurements", MDPI *Network* 5(3):29, 2025 (**peer-reviewed**; authors not confirmed, as the fetch was blocked) — [DOI](https://doi.org/10.3390/network5030029) (snippet):
  - 56% of QUIC flows include an ECH extension (client support, possibly GREASE);
  - server-side adoption is "almost nonexistent", with Cloudflare the only substantial server;
  - ECH hides the SNI, "which provides ground-truth early TC".
- Niere et al. at FOCI 2025 (**peer-reviewed workshop**) — [PDF](https://www.petsymposium.org/foci/2025/foci-2025-0016.pdf) (snippet):
  - a Tranco Top 1M scan (Feb 2025) found almost no ECH support outside Cloudflare;
  - 44% of Cloudflare servers do not advertise ECH configs even though they can handshake with it;
  - Russian TSPU devices block ECH to Cloudflare using the **outer SNI**.
- IFIP Networking 2026 paper, "The Fragile Privacy of Encrypted Client Hello" (**peer-reviewed**, per its file path):
  - ECH currently gives a false sense of security without broader provider adoption;
  - adoption is driven by browser defaults and Cloudflare's free-tier rollout.
  - [PDF](https://vaibhavbajpai.com/documents/papers/proceedings/2026-ifip-nw-ech.pdf) (snippet).
- Vendor figure (Corrata, Jan–Mar 2025, **not peer-reviewed**): just under 10% of the top 1M sites support ECH, but only 0.06% of connections use it — via [Vectra explainer](https://www.vectra.ai/topics/encrypted-traffic-analysis) (secondary).
- Operator side: vendors sell ECH-mitigation products to mobile operators, which shows industry concern — [Enea](https://www.enea.com/solutions/traffic-management/encrypted-client-hello-ech-tls-1-3/) (vendor).

**SNI-less evaluation in the literature**
- Removing SNI or SII lowers ET-BERT and YaTC accuracy substantially — [arXiv 2601.10180](https://arxiv.org/pdf/2601.10180) (preprint, snippet).
- Only 24.95% of connections carry their own SNI — [arXiv 2609.02140](https://arxiv.org/abs/2609.02140) (preprint).
- A 2026 preprint targets classification "When Handshakes Go Dark" — [arXiv 2611.12442](https://arxiv.org/pdf/2611.12442) (not read).
- FlowCLIP uses domain names for contrastive pre-training on CESNET-QUIC22 — [arXiv 2606.17746](https://arxiv.org/pdf/2606.17746) (not read).

**nDPI as ground truth**
- Bujlow, Carela-Español and Barlet-Ros, "Independent comparison of popular DPI tools for traffic classification", Computer Networks 2015 (**peer-reviewed**):
  - compared PACE, NBAR, OpenDPI, L7-filter, nDPI and Libprotoident on a dataset with real ground truth;
  - PACE was best, and nDPI and Libprotoident were the most accurate open-source tools;
  - earlier comparisons validated against ports or other DPI tools, which is circular.
  - [AAU PDF](https://vbn.aau.dk/ws/files/236418984/TBu_journal_elsevier_comnet_independent_comparison.pdf); [UPC](https://upcommons.upc.edu/entities/publication/66e6c19b-d762-4775-934e-e5b8f33fb4ab/full) (snippet; exact percentages not extracted).
- "Is our ground truth for traffic classification reliable?" (PAM 2014, **peer-reviewed**): nDPI and especially Libprotoident had very high precision; L7-filter is unreliable for ground truth — [AAU](https://vbn.aau.dk/en/publications/is-our-ground-truth-for-traffic-classification-reliable) (snippet).
- Rescio, Favale, Soro and Mellia benchmarked nDPI, Libprotoident, Tstat and Zeek on newer traces. Without ground truth they could measure only agreement between tools, not accuracy — [PoliTo IRIS](https://iris.polito.it/retrieve/handle/11583/2914814/504658) (snippet).

### Inferences
- "Metadata-only classification is needed once names are gone" is defensible, with nuance:
  - the client side is ready (browsers default-on);
  - server adoption is concentrated in Cloudflare;
  - the outer SNI still leaks the client-facing provider.
- So under ECH, nDPI would mostly see "Cloudflare" rather than "no name". E6 D1, which uses same-length random SNI bytes, models a *stronger* hiding than real ECH, where the outer SNI is still visible. The paper should add a D1' condition that substitutes the provider's public name (e.g. `cloudflare-ech.com`), or at least state the difference.
- DoH is already the default in Firefox, so the "DNS packets removed" part of D1 is realistic for DoH clients today. Net-JEPA's DNS-based *labelling* then fails on such captures; new PCAPdroid captures avoid this because they provide per-app attribution.
- The strongest current motivation may be the share of flows without their own SNI (24.95%), not ECH. E6 should report it on Net-JEPA's own test sets: the share of flows with no SNI, labelled only by DNS or dominance.
- nDPI's validation evidence predates TLS 1.3, QUIC and ECH. Using it only as a second opinion, as planned, is right. Its agreement rate should be reported as agreement, not accuracy, following Rescio et al.

### Gaps
- Fetching the MDPI ECH measurement paper was blocked (403), so its authors, vantage point and the TLS-vs-QUIC split are unconfirmed.
- I found no official Chromium blog post confirming the default; only blink-dev threads and secondary sources.
- I found no 2024–2026 study measuring nDPI accuracy against independent ground truth on modern (TLS 1.3, QUIC) traffic.
- I found no peer-reviewed measurement of ECH share in mobile-app (non-browser) traffic. This matters because the 5G and PCAPdroid sources are app traffic, where ECH is likely rarer than in browsers (unverified).
- RFC 9849's exact publication date and Cloudflare's current default-on scope are unverified.
