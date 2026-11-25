# Net-JEPA: proposed architecture (draft for discussion)

Status: **proposal only, nothing here is built yet.** It describes how I suggest
taking the repository from where it is now (branch `refactor/split-prep-train`:
`netjepa_prep` with preprocessing v2, and `netjepa` with the model) to the end
goal. Decisions already made are marked ✅; open
ones are collected in [Open decisions](#10-open-decisions).

Revised after a literature check (`reports/Net JEPA novelty and related work.md`). The framing (§0) and the roadmap
(§7) are ordered by what the literature says is new and what it says reviewers
will attack first. Fixes from that check are tagged F1–F16.

---

## 0. Research framing

**Working title:** *Context without shortcuts: label-free latent prediction
over packet and host-flow structure for encrypted app classification under
mixed traffic.*

**What the paper claims**, in this order, each "to our knowledge":

| # | Claim | Evidence required |
|---|---|---|
| C1 | **Host context helps per-flow app classification on mixed traffic, but only once its label shortcut is removed.** Single-app captures make a host's other flows share the target's label. Context-aware prior work (TrafficScope, FlowXpert, MAppGraph) never controls for this. A label-provenance SoK measured the inflation: co-occurrence features raise macro accuracy from 0.44 to 0.65. | E11 (§4.12): mixture-trained vs single-app-trained context, context purity, probes, tested on same-source, cross-source and **real** mixed traffic; against TrafficScope- / FlowXpert-style context evaluated their way |
| C2 | **A host-context JEPA learns which flows co-occur without labels.** It predicts a masked flow's EMA-target embedding from the host's other flows. | beats masked flow reconstruction (GraphIDS-style) and no flow-level objective (§4.12) |
| C3 | **A packet-level JEPA on metadata alone is competitive with strong simple baselines,** most clearly in low-label, cross-source and open-set settings. | beats or matches 1-NN / kNN on raw metadata, gradient-boosted trees, a supervised Transformer and a randomly initialised encoder, under strict splits (§4.12) |

**What the paper does not claim** (established; cite instead):
* metadata-only input;
* capture-level / identifier-free evaluation (Sweet Danger of Sugar, SIGCOMM
  2025; split-protocol re-evaluations);
* SupCon + kNN, and distance-based "unknown" detection;
* few-shot enrolment;
* category → app cascades (cite "Use All The Labels", CVPR 2022, for the
  two-level loss);
* early classification (Bernaille et al. 2006; ECHO);
* drift monitoring, DANN and re-centering;
* quantification (Forman 2008; Saerens et al. 2002);
* the fact that apps open characteristic sets of flows (FlowPrint, MAppGraph,
  MAppPrint);
* cross-attention fusion (TrafficScope);
* synthetic merging of single-label traces for training (multi-tab website
  fingerprinting, e.g. TMWF). New here is only its use for app
  identification, with client-address rewrite, as a shortcut control.

**Engineering, not research claims.** The application (§4.6–4.7), two-stage
output (§4.8; the two-level abstention "category / unknown app" is a minor
novelty), the nDPI comparison (§4.9), adaptivity (§4.10), availability masks
(§4.2; novelty not checked) and the share correction are the system that makes
the method usable. They are described as careful engineering and may become a
separate systems / tool paper (F14).

**If C1 fails.** If context gains vanish once shortcuts are controlled, the
result is still publishable as a rigorous negative result: context gains in
prior work come from co-occurrence shortcuts. The app then uses the
no-context model.

---

## 1. Goals

Research goals (the paper, §0) come first: **6. context without shortcuts**,
then 2 (correct training) and 3 (benchmarks). Goals 1, 4 and 5 are system
goals built on that core.

1. **An application that identifies the app behind any pcap.** Given a pcap, it
   says which application(s) produced it, and says "unknown" when it does not
   know.
2. **A correctly trained model.** No shortcuts from capture, source or exporter;
   no test data in training or tuning.
3. **Benchmarks against earlier work** on several public datasets, including
   each paper's own protocol, so the numbers can be compared.
4. **As much training data as possible.**
5. **Adaptive.** Learn new apps from a few examples, adjust to a new network
   without labels, notice when it is going out of date, and spend more packets
   only on hard flows (§4.10).
6. **Context-aware for real.** A flow's embedding uses what else its host is
   doing, learned rather than hand-crafted. That this helps is shown by
   ablation, and it holds on mixed-app traffic (§4.11).

## 2. Principles

| # | Principle | Why |
|---|---|---|
| P1 | **The pcap is the reference format.** Every dataset is converted to the same per-packet table that pcap parsing produces, as far as its format allows. | The app receives pcaps; training data must mean what pcap data means. |
| P2 | **One feature extractor for training and inference.** The app calls the same code (`featurize_pcap`) that built the training set. | Any difference between the two paths silently costs accuracy. |
| P3 | **Missing information is explicit, never faked.** A feature a dataset cannot provide is marked unavailable, not zero-filled or guessed. | ✅ chosen: one model + availability masks. |
| P4 | **Labels are mapped, not merged blindly.** Each dataset keeps its native labels; a mapping file links them to a shared taxonomy. | Datasets name classes differently (apps vs categories). |
| P5 | **Pretrain on everything, fine-tune on what is labelled.** | JEPA pretraining needs no labels, so every flow of every dataset helps. |
| P6 | **Two kinds of evaluation:** the paper's own protocol for comparison, and a strict protocol (capture-level, cross-dataset, open-set) for the real claim. | Many published protocols split flows at random, which flatters results. |
| P7 | **Adaptation is explicit, reversible and never touches test data.** Every adaptation produces a new, versioned model bundle; a person accepts it. | An adaptive system that silently changes is impossible to evaluate or trust. |
| P8 | **Strong simple baselines first.** Every result is reported next to 1-NN / kNN on raw metadata and gradient-boosted trees on the same split, and against identical sequences removed across splits. | Simple baselines match deep traffic models on many datasets, and over half the samples in most datasets are redundant (Pesek et al., TMA 2025; Jerabek et al.). |

## 3. Where we are now

```
src/netjepa_prep/   v2/  pcap pipeline, steps 1-8 (synthetic-tested only)
src/netjepa/        datasets/v2 · adapters/v2 · model · loss · training · scripts/train_v2
```

The v1 system (CSV pipeline, published model, inference server, Signal Atlas
web UI) was removed from this branch and remains on `main`.

Gaps against the goals:

* **No application.** There is no inference path for a new pcap, no server
  and no UI. They are built from scratch on v2 (§4.6–4.7).
* v2 reads **pcaps only**. The 5G data (packet-list CSVs) and other datasets
  cannot be ingested.
* One label space (the capture's class). No per-dataset label mapping and no
  app-level labels.
* No "unknown" output, and no pcap-level answer (only per-flow).

## 4. Target architecture

```
                 ┌──────────────────────── netjepa_prep (no torch) ────────────────────────┐
 raw dataset ──► │ ingest/<format>  ──►  canonical packet table  ──►  steps 3-6 (shared)    │
 (pcap, CSV,     │  pcap · wireshark_csv · <dataset>        + fidelity profile             │
  flow records)  │                                                  │                       │
                 │                       features + availability masks (X, B, H, S, P)     │
                 │                                                  │                       │
                 │  labels: SNI/DNS/ports  ──►  native label ──► taxonomy mapping           │
                 │  step 7: splits / pools per protocol · step 8: checks                    │
                 └──────────────────────────────────────┬──────────────────────────────────┘
                                                        │  run folder (on disk)
                 ┌──────────────────────── netjepa (torch) ─────────▼──────────────────────┐
                 │ datasets/v2 (multi-dataset, availability-aware)                          │
                 │ adapters/v2 (NetJEPA + availability inputs)                              │
                 │ phase 1 pretrain on ALL flows · 2b two-level fine-tune · 3 two-stage kNN │
                 │ evaluation per protocol · export ► model bundle                          │
                 └──────────────────────────────────────┬──────────────────────────────────┘
                                                        │  model bundle
 new pcap ──► featurize_pcap (same steps 2-6) ──► model ──► per flow: category ─► app (or unknown)
                                                        ──► two-level distribution ──► app / server
```

### 4.1 Ingest layer: one converter per input format

Every converter writes the **same** Step 2 outputs (`packets/<id>.parquet`,
`handshake_meta/<id>.parquet`) and declares a **fidelity profile**: which
packet fields it really provides. Steps 3–8 stay shared.

| Level | Input | Example | Recoverable | Missing |
|---|---|---|---|---|
| A | raw pcap / pcapng | VLC, cloud gaming | everything | none |
| B | packet-level export (one row per packet) | the 5G Wireshark CSVs (checked on two files, below) | timestamps, IPs, sizes; ports/flags/seq on TCP & UDP rows | SNI; ports/seq/flags on TLS/QUIC rows (re-attached to the open connection; TCP payload estimated) |
| C | flow records carrying the first N packets (size, direction, timing) | to confirm per dataset | packet sequence up to N, bursts, histograms, summary | TCP flags, retransmission info, packets beyond N, often host context |
| D | flow statistics only | CICFlowMeter-style | — | packet sequence; **not usable** for this model (baselines only) |

What the 5G CSVs actually contain (two files inspected): columns
`No., Time, Source, Destination, Protocol, Length, Info`.
* UDP rows have `sport > dport Len=n`.
* TCP rows have ports, flags, `Seq/Ack/Win/Len`, `MSS` and `TSval`, plus
  Wireshark's `[TCP Retransmission]` markers.
* TLS rows (`Client Hello`, `Application Data`) carry no ports and no SNI.
* DNS responses list the A/AAAA/CNAME answers.
* `Length` is the IP length.

So DNS-based labelling works; SNI-based labelling does not.

**F1: the 5G raw pcaps exist.** IEEE DataPort lists `raw_pcap.zip` (432 GB,
login required) for the 5G dataset. They should be used, which moves 5G to
level A and makes the CSV converter optional for it. The converter stays
useful for other packet-CSV datasets (e.g. UTMobileNet2021). This matters
beyond fidelity: live_streaming and online_gaming exist **only** in the 5G
data, and only four apps (netflix, youtube, microsoft_teams, roblox) span
sources. For those two categories, category = source = device, so no
cross-source test can separate them. If CSV-derived 5G flows sat next to
pcap-derived VLC flows, the availability vector would become a source
fingerprint as well. Additional captures of those categories on a second
device (PCAPdroid), or another dataset covering them, are needed. Otherwise
they are reported as source-confounded.

**F15: behavioural artefacts.**
* The 5G captures include Zepeto idling for about 15 h and Roblox driven by an
  auto-clicker (dataset documentation).
* In VLC, the OS and client vary with the class.

Report per-capture accuracy, run the OS / client probe (Step 8), and label
idle-dominated segments Background or exclude them.

Planned modules: `netjepa_prep/v2/ingest/{pcap,wireshark_csv,…}.py`, selected
per source in the config (`sources.<name>.format`). The manifest records
`format` and `fidelity` for every capture.

### 4.2 Feature availability masks (✅ chosen)

Each flow carries availability vectors next to its features:

| Tensor | Availability | Granularity |
|---|---|---|
| `X` (N×15) | `X_avail` [15] | per column (e.g. PSH missing for level B, flags missing for level C) |
| `B`, `H` | `B_avail`, `H_avail` | per group |
| `S` (20) | `S_avail` [20] | per value |
| `P` (5) | `P_avail` | per group (also stays 0 when there is too little history) |

Availability comes from the converter's fidelity profile. It is never inferred
from the values.

**Model input.** Unavailable values are set to 0 *and* the availability bit is
fed alongside them (`concat(x·avail, avail)`), so "missing" and "really zero"
differ. This is a change to the v2 adapter only; the model code stays as it
is.

**Availability dropout (training).** On full-fidelity flows, features are
randomly hidden in the patterns that lower levels show. The model then cannot
use "which features exist" as a clue to the source, which correlates with the
class. It also learns to classify from whatever is present. At inference on a
pcap, everything is available.

**Risk to watch.** The availability vector is itself a source fingerprint.
Step 8's source probe will include it, and leave-one-source-out results will
show whether dropout is enough.

### 4.3 Labels and taxonomy

```
netjepa_prep/configs/taxonomy.yaml           shared classes, two levels: category (stage 1) -> app (stage 2)
netjepa_prep/configs/datasets/<name>.yaml    format, paths, native label -> taxonomy mapping,
                                             evaluation protocol of the original paper
```

* Each flow keeps `native_label`, `category` and `app` (when known). These are
  the two levels of the two-stage classifier (§4.8).
* The two levels also cover paper comparisons: some datasets label apps
  ("YouTube", "Zoom"), others only categories ("video streaming").
* A dataset that only has categories trains stage 1 only.
* Today v2's `class_map` maps a file path to a category only. It must give
  both, e.g. `netflix: {category: video_on_demand, app: netflix}`.
* Per-flow labelling (SNI / DNS / port rules / dominance → app / Background /
  uncertain) stays as it is in v2. Dataset-provided per-flow labels are used
  when a dataset has them (`label_source = dataset`).
* `domains.yaml` is still written from the discovery report and approved by
  you, not invented.

### 4.4 Training

| Phase | Data | Notes |
|---|---|---|
| 1 JEPA pretraining | **all** flows of all datasets' training captures, labelled or not, any fidelity, **plus synthetic mixed-app captures** (§4.11) | two levels: packet-level JEPA inside a flow (as today) and **flow-level JEPA across a host's flows** (§4.11); availability-aware; balanced across datasets |
| 2b SupCon fine-tuning | labelled flows mapped to the taxonomy, from single-app **and** synthetic mixed-app captures | **two-level loss** (category + app, §4.8); class-balanced; optional per-dataset heads for native-label benchmarks |
| 3 kNN | fine-tuned embeddings | two stages: category, then app within that category (§4.8); also gives the distances used for "unknown" |

Test captures of every dataset are excluded from pretraining as well.
Hyperparameters are tuned on validation captures only.

**F2: masking moves to the input (prerequisite for any JEPA result).** Today
masking is applied *after* fusion. The fused context (S, H, B) is computed over
the whole window, masked packets included, so the predictor can read summary
statistics of exactly the packets it must predict. This is our inference from
the design; it has not been measured, but it would make the pretext task leak
its own target. Fix:
* mask before the encoder (I-JEPA style, contiguous blocks);
* during pretraining, compute S / H / B from **visible packets only**, or
  leave them out of the pretraining context;
* drop the inert DBSCAN term;
* report VICReg's effect as an embedding-isotropy measurement (§4.12).

This replaces the earlier "model-side fixes later" item.

### 4.5 Evaluation protocols

| Id | Protocol | Purpose |
|---|---|---|
| E0 | **Paper's own protocol** per dataset (their split, their classes) | direct comparison with earlier work |
| E1 | capture-level split, 3 seeds | honest within-dataset accuracy |
| E2 | cross-dataset: train on A, test on B (shared classes) | does it transfer? |
| E3 | leave-one-source-out | source shortcut check |
| E4 | open-set: some apps held out entirely | does "unknown" work? |
| E5 | **pcap-level distribution**: on test pcaps (single-app and Step 8 mixed-app), compare predicted vs true per-app shares (flows and bytes). Error per app, and total variation distance = ½ Σ \|predicted − true\| | the metric the application cares about (§4.7) |
| E6 | **names visible vs hidden**: nDPI vs Net-JEPA on the same flows, original and with SNI / DNS hidden, handshake cut, or tunnelled (§4.9) | shows where the metadata-only model is needed |
| E7 | **few-shot new apps**: apps held out of training (as in E4), then added with k = 1, 5, 10 labelled flows each (from captures outside the test set) | does adding an app from a handful of examples work, without hurting the known apps? (§4.10 A1) |
| E8 | **unlabelled adaptation to a new network**: train on dataset A; adapt with *unlabelled* train captures of B; test on B's test captures. Compare no adaptation / re-centering / continued pretraining / DANN | does the model adjust to a new environment without labels? (A2) |
| E9 | **drift**: train on earlier captures, test on later ones (where a dataset has dates), plus Step 8 perturbations as simulated drift | do the drift signals fire when accuracy actually drops? (A3) |
| E10 | **early decision**: accuracy vs average packets used, against fixed N = 8 … 64 | how early can a flow be decided at a given precision? (A5) |
| E11 | **context ablation**: no context / hand-crafted P / learned context encoder / learned + host-context JEPA; × window W (10 / 60 / 300 s); × past-only vs past + concurrent; × trained on single-app vs mixed captures. Each tested on single-app, synthetic mixed and (if available) real mixed pcaps | is context the contribution, and does it survive mixed traffic? (§4.11) |

Every protocol is reported at **both levels**:
* stage-1 category accuracy and macro-F1;
* stage-2 app accuracy *given the true category*;
* end-to-end app accuracy (both stages right).

E4 has two variants: an unseen app of a known category, which should give
"*category* / unknown app", and an unseen category, which should give
"unknown".

Step 8 checks (source probe, ablation, accuracy vs N, robustness,
mixed-capture) run on every training set.

The baselines, ablations and evaluation fixes that every protocol must include
are collected in §4.12.

### 4.6 Model bundle and the application

**Bundle** (one directory, versioned). Contents:
* checkpoint, scalers, `feature_schema.json`, preprocessing config, taxonomy;
* kNN indexes per stage (and per decision point N, A5), with the **raw**
  index embeddings and the centering mean μ_source, so re-centering (A2) is
  possible;
* "unknown" thresholds per stage;
* reference statistics for drift monitoring (A3);
* a changelog of adaptations (A1–A4), each pointing to its parent version.

The app refuses a bundle whose feature schema hash does not match its
extractor.

**`featurize_pcap(path, config)`** (in `netjepa_prep.v2`) runs steps 2–6 in
memory for one pcap. It is the same code as the batch pipeline; no labels are
needed.

The application is new code on top of the inference flow in §4.7:
* `netjepa.inference`, a library function: pcap → result;
* a command line (`python -m netjepa.inference <pcap>`);
* a FastAPI service with an upload endpoint and a small report page served
  by the same process (no separate front-end build).

The v1 server and Signal Atlas UI on `main` are not reused.

### 4.7 The application's output: every flow classified, plus the app distribution

**Goal:** a pcap holds many interleaved flows. Each flow is classified, and the
result is the share of flows (and of traffic) per application.

**Pipeline for one uploaded pcap** (the same code as training, §4.6):

```
pcap ─► step 2 parse/decap ─► step 3 clean ─► step 4 flows ─► step 6 features ─► model
                                                   │                                │
                                                   └── rule check (ports, multicast) ┘
                                                                  ▼
                              per-flow result: class | Background | unknown | too short
                                                                  ▼
                                       distribution table (flows %, bytes %, duration)
```

**Every flow ends up in exactly one bucket:**

| Bucket | How it is decided | Why it is separate |
|---|---|---|
| **category / app** (e.g. video_on_demand / YouTube) | both stages confident (§4.8) | the answer |
| **category / unknown app** (e.g. online_gaming / unknown) | stage 1 confident, stage 2 not | an app of a known type that was never trained on |
| **Background** | Step 5 port / protocol / address rules (DNS, NTP, mDNS, DHCP, ICMP …), or the model's Background class | not any app's own traffic; including it would distort the shares |
| **unknown** | stage 1 not confident: kNN distance above the threshold calibrated on validation data, or neighbours disagree | an unfamiliar kind of traffic, or an ambiguous flow; better than a wrong guess |
| **too short** | fewer than `min_seq_pkts` sequence packets (e.g. < 3) | 1–2 packets carry almost no signal; reported, never guessed |

**Counting rules:**

* Flows that Step 4 split by the active timeout (`continuation = true`) belong
  to one connection. They are classified separately, then combined into one
  connection label by confidence-weighted vote, so a long video stream counts
  once and not ten times. The report also states the raw flow count.
* The model decides from metadata only (P3, §6 of PREPROCESSING_V2). SNI and
  DNS names in the uploaded pcap are **never model input**. The report may show
  them next to each flow as *evidence*, and the share of flows where the name
  agrees with the prediction is a free sanity check on real traffic.

**Distribution report**, two levels: categories, each with its apps, plus
Background / unknown / too short.

| Category / App | Flows | % of app flows | Bytes | % of bytes | Duration |
|---|---|---|---|---|---|
| **video_on_demand** | 41 | 66 % | 412 MB | 88 % | 18 min |
|   YouTube | 38 | 61 % | 405 MB | 86 % | 18 min |
|   unknown app | 3 | 5 % | 7 MB | 2 % | 2 min |
| **video_conferencing** | 9 | 15 % | 23 MB | 5 % | 12 min |
|   Google Meet | 9 | 15 % | 23 MB | 5 % | 12 min |
| **unknown** | 12 | 19 % | 31 MB | 7 % | — |
| Background *(listed separately)* | 24 | — | 0.4 MB | — | — |

(Illustrative numbers.) Shares by **flow count** answer "how many connections
per app". Shares by **bytes** answer "which app used the link". The two differ
a lot: helper and DNS flows are many but tiny. Both are reported; the headline
is flow count, as requested, with app shares computed over app flows only and
Background / unknown / too short listed separately. Outputs:
`<pcap>.flows.csv` (one row per flow: 5-tuple and times for inspection, class,
confidence, top-3 classes, evidence name) and `<pcap>.summary.json`, both
shown on the report page.

**Correcting the shares (optional).** Even a good per-flow classifier biases
the distribution, because its errors are not symmetric between classes.
Quantification methods correct the shares using the confusion matrix measured
on validation data: adjusted classify-and-count (Forman, DMKD 2008) and EM
prior re-estimation (Saerens et al., Neural Computation 2002). Report raw and
adjusted shares.

**F10: requirements of the correction.**
* Compare CC, ACC, PACC and SLD.
* Include the unknown / abstain column in the confusion matrix; clip and
  renormalise the estimates.
* Give bootstrap confidence intervals per pcap, since a pcap has only tens of
  flows.
* Correct byte shares with cost quantification (Forman), not count
  correction.
* Evaluate under induced prior shift.
* ACC assumes P(x | y) does not change, which drift violates (§4.10), so
  report its error under drift too. The correction runs
per level: categories first, then apps within each category. We implement it
ourselves (§5).

**Multi-app pcaps.** Real pcaps mix apps; most training captures do not.
This is handled in training, not only tested at the end (§4.11):
* context is learned on synthetic mixed-app captures;
* mixed-app results are a primary metric (E5, E11);
* a no-context model is kept as a baseline and fallback.

The connection merging above is post-classification *aggregation*. It is not
part of the embedding's context.

### 4.8 Two-stage classification: category, then app

**Stage 1** decides the *kind* of traffic: gaming, browsing, video on demand,
video calls, and so on. **Stage 2** decides the *specific app* within that kind.

```
flow embedding ─► stage 1: category kNN over ALL labelled training flows
                     │  confident? no ──► "unknown"
                     ▼ yes
                  stage 2: app kNN over training flows OF THAT CATEGORY only
                     │  confident? no ──► "<category> / unknown app"
                     ▼ yes
                  "<category> / <app>"
```

**Taxonomy (✅ decided).** The categories are the 5G dataset's own folder
grouping (`Game_Streaming`, `Live_Streaming`, `Metaverse`, `Online_Game`,
`Stored_Streaming`, `Video_Conferencing`) plus v1's two VLC-only additions
(audio streaming, web browsing). App IDs are one per *service*, merged across
sources. The mapping from source folders and file names goes into
`taxonomy.yaml`.

| Category (stage 1) | Apps (stage 2), one ID per service | From source labels |
|---|---|---|
| video_on_demand | netflix, prime_video, youtube | 5G `Netflix`, `YouTube`; VLC `netflix`, `prime`, `youtube` |
| video_conferencing | microsoft_teams, zoom, google_meet | 5G `MS_Teams`, `Zoom`, `Google_Meet`; VLC `teams` |
| metaverse | roblox, zepeto | 5G `Roblox`, `Zepeto`; VLC `roblox` |
| cloud_gaming | xbox_cloud, geforce_now, kt_gamebox | CG `xbox` (to confirm in the CG dataset's documentation that it is Xbox Cloud Gaming); 5G `GeForce_Now`, `KT_GameBox` |
| live_streaming | afreecatv, naver_now, youtube | 5G `AfreecaTV`, `Naver_NOW`, `YouTube_Live` |
| online_gaming | battleground, teamfight_tactics | 5G `Battleground`, `Teamfight_Tactics` |
| audio_streaming | spotify (single-app category, see below) | VLC `spotify` |
| web_browsing | none: category only | VLC `web` |
| Background | none | Step 5 rules |

Decisions behind the table:

1. **Keep these 8 categories; Roblox stays in metaverse.** Revisit if the
   stage-1 confusion matrix shows metaverse ↔ online gaming confusion that
   comes from the category definition rather than the model.
2. **One app ID per service, merged across sources** (`teams` + `MS_Teams` →
   `microsoft_teams`). Apps present in both VLC and 5G (netflix, youtube,
   microsoft_teams, roblox) are what the cross-source tests E2/E3 rely on.
3. **YouTube Live = app `youtube` under category `live_streaming`.** The app
   ID is the service; the category is the usage mode. The output reads
   "live_streaming / youtube". Stage 2 is per category, so `youtube` existing
   in two categories is fine: within live streaming it is told apart from
   afreecatv and naver_now.
4. **Single-app categories (audio_streaming → spotify).** Stage 2 cannot learn
   anything with one app. A flow is reported as `audio_streaming / spotify`
   only if it lies within the stage-2 distance threshold of the Spotify
   training flows. Otherwise it is `audio_streaming / unknown app`, with
   "closest known: Spotify" shown as a hint. The same rule applies to any
   category that has one app.
5. **Web browsing is category only.** Site names (website fingerprinting, a
   different and harder problem) and site categories (would need an external,
   approved domain-category list) are out of scope. The report still shows
   each flow's hostname as evidence. Video, calls or other apps running *in*
   a browser are labelled as that app by the Step 5 rules, so `web_browsing`
   means ordinary page loading. Revisit if a dataset with site labels is
   added.

The capture's OS (`linux` / `windows` in the VLC file names) is a capture
condition, not a class. It is recorded per capture in the manifest, checked
as a possible shortcut (Step 8 probe), and never used as a label.

Live streaming and online gaming come only from the 5G data. Stage 2 runs for
categories with two or more apps; single-app categories use rule 4; web
browsing and Background stop at stage 1.

**Design: one shared model, two levels.** Compared with the alternatives:

| Option | Verdict |
|---|---|
| **Shared encoder, two-level fine-tuning, two-stage kNN** (chosen) | one embedding serves both stages; flows with only a category label still train stage 1; app answers always belong to the predicted category; supports "category / unknown app" |
| One flat app classifier, category looked up afterwards | simpler, but cannot use category-only datasets, and cannot say "known type, unknown app" |
| Two separate models | doubles training and storage; stage 2 cannot benefit from stage 1's data |

**Training.**
* Phase 1 (JEPA pretraining) is unchanged and label-free.
* Phase 2b's SupCon loss gets two terms:
  `L = L_category + λ · L_app`. In `L_category`, positives are flows of the
  same category. In `L_app`, positives are flows of the same app.
* A flow without an app label contributes only to `L_category`. This is the
  same idea as availability masks, applied to labels.
* λ is tuned on validation captures.
* This is in the spirit of "Use All The Labels" (Zhang et al., CVPR 2022),
  a simpler weighted sum rather than that paper's hierarchy-penalty loss.
* **F9:** stage-2 accuracy given the true category is always reported next to
  end-to-end accuracy, with a flat-classifier baseline on the same embedding
  and the number of stage-1 errors passed down. Thresholds are per category,
  not one global value.

**Inference details.**
* Stage 1: k-NN vote among all training embeddings, giving a category and a
  confidence (vote share and distance).
* Stage 2: k-NN vote restricted to training flows of that category, giving an
  app and a confidence.
* If stage 1 is uncertain between two categories (small vote margin), stage 2
  runs for both. The pair with the highest `p(category) · p(app | category)`
  wins. This limits mistakes carried over from stage 1.
* There are two "unknown" thresholds, one per stage, both calibrated on
  validation data.

**Known hard pairs** to watch in the stage-1 confusion matrix:
* cloud gaming vs video streaming: both are large downstream video;
* live streaming vs video on demand;
* metaverse vs online gaming.

### 4.9 nDPI vs Net-JEPA: two ways to name a flow

Both put an app name on every flow, but they work differently and fail in
different situations.

| | **nDPI** (deep packet inspection, ntop) | **Net-JEPA** |
|---|---|---|
| Looks at | readable parts of the traffic: TLS / QUIC SNI, DNS queries, HTTP headers, certificates, protocol byte patterns, known IP ranges | behaviour only: packet sizes, directions, timing, bursts; never names or payload |
| Decides by | hand-written rules per app | a model learned from examples |
| App with no rule / never trained on | no name | "*category* / unknown app" from how the traffic behaves (§4.8) |

**Where nDPI loses its information** (Net-JEPA does not use any of it, so it is
unaffected):

* **Encrypted Client Hello (ECH):** the SNI is encrypted.
* **DNS over HTTPS / TLS:** DNS queries are not readable.
* **VPNs and tunnels:** every inner app looks like "WireGuard" / "OpenVPN".
* **Shared CDN hostnames:** many services behind the same front-ends get
  generic names.
* **Captures that start mid-connection:** no handshake to read.
* **Same service, different use:** YouTube on-demand vs YouTube Live share
  hostnames; telling them apart needs behaviour (stage 1).

**Where nDPI is better.** On ordinary traffic with a readable SNI, nDPI will
often name the app more accurately than a behaviour-only model. The proposal
therefore does not present Net-JEPA as a replacement for DPI there. Its claim
is that classification keeps working once names are gone.

**nDPI's three roles in this project** (✅ decided):

1. **Second-opinion labeller (Step 5, pcaps only).** Its app name is shown
   next to each flow in the discovery report and the audit sample, with an
   agreement rate. `domains.yaml` and the audit decide the label. If nDPI's
   labels were final, the model would learn to copy nDPI, errors included.
2. **Baseline (evaluation E6, below).** nDPI and Net-JEPA are compared on the
   same test flows with names visible and with names hidden.
3. **Side-by-side view in the application (optional).** Each flow's row shows
   "nDPI says" next to the model's answer. The summary shows three things: the
   agreement rate; flows only the model could name (no SNI, ECH, VPN, missing
   handshake); and flows where the two disagree. This is display only: the
   model's decision stays metadata-only, and the app works without nDPI
   installed.

nDPI app names are mapped to our IDs through `taxonomy.yaml`. nDPI's
"Unknown" counts as no answer.

**Evaluation E6: names visible vs names hidden.** Ground-truth labels are
taken from the original test pcaps *before* any degradation. Then both systems
run on each condition:

| Condition | How the test pcaps are changed | Expected |
|---|---|---|
| D0 names visible | unchanged | nDPI strong |
| D1 names hidden | SNI bytes in ClientHellos and QUIC Initials replaced by same-length random bytes (packet sizes unchanged, as with ECH padding); DNS packets removed | nDPI loses most app names; Net-JEPA's features are unchanged by construction (the identifier-invariance test already checks this) |
| D1′ outer SNI only (F8) | SNI replaced by the provider's public name, as real ECH leaves it (e.g. the CDN front-end), DNS removed | nDPI falls back to provider-level names; the realistic ECH condition. D1 is then an upper bound on hiding |
| D2 handshake missing | the first seconds of every connection cut (editcap time window) | both lose the handshake packets; shows how much each relies on the start of a flow |
| D3 tunnelled | real VPN / tunnel captures, only if a dataset on the list has them | nDPI sees only the tunnel protocol |

nDPI has not been validated against independent ground truth since 2014–2015,
before TLS 1.3, QUIC and ECH. Its agreement is reported as *agreement*, never
as accuracy.

Reported per condition, for nDPI, Net-JEPA, and "nDPI if it answers, else
Net-JEPA":
* per-flow accuracy and macro-F1, at both levels;
* coverage: the share of flows each system names at all;
* the E5 distribution error.

D1 is a simulation: real ECH also changes ClientHello lengths slightly, so
state it as such in the paper. D1 rewrites bytes inside the pcap, so the
D1 copies are written to the evaluation run directory and the originals are
never modified.

### 4.10 Adaptivity

As trained in §4.4 the model is **static**: the encoder, the thresholds and
the centering are fixed after training. The only adaptive piece today is
structural: the kNN stages can take new labelled embeddings without
retraining. (The v1 domain-adaptation phase, DANN / phase 2c, is on `main`
only.) This section makes "adaptive" concrete with five mechanisms. Each has an
evaluation (E7–E10) and each produces a new **versioned bundle** that a person
accepts (P7).

| # | Adapts to | Mechanism | Needs | Cost |
|---|---|---|---|---|
| A1 | **new apps** | add their embeddings to the kNN index | a few labelled flows | low |
| A2 | **a new network / environment** | re-centering, continued JEPA pretraining, optional DANN | *unlabelled* pcaps from that network | medium |
| A3 | **change over time** | drift monitoring that triggers A1 / A2 | the app's own traffic | low–medium |
| A4 | **user corrections** | reviewed corrections feed A1 | a person reviewing | low |
| A5 | **hard vs easy flows** | early (anytime) decision | nothing extra at run time | medium |

**A1 — new apps from a few examples (class-incremental, no retraining).**

`netjepa.adapt add-app --pcaps … --category … --app …` does the following:
1. Featurizes the pcaps with the same `featurize_pcap`.
2. Labels their flows with the Step 5 rules (SNI / DNS / dominance), followed
   by a review.
3. Embeds the flows and appends them to the stage-2 index of that category,
   or to the stage-1 index too for a new category.
4. Recalibrates that category's "unknown" threshold.

Effects:
* A flow previously reported as "*category* / unknown app" now gets the app's
  name.
* The encoder is untouched, so the known apps are unaffected by
  construction; E7 checks this.
* If the new app does not separate in the existing embedding (low E7
  accuracy), fall back to a short phase-2b fine-tune with replay of the old
  classes.

**A2 — a new network without labels (unsupervised domain adaptation).** The
inputs are unlabelled pcaps from the deployment network, never its test
captures. The steps go from cheapest to strongest, and each is accepted only
if it helps (guard below):
1. **Re-centering.** Recompute the α-centering mean μ on target embeddings.
   Queries are centred with μ_target, the index keeps μ_source. This removes
   a common shift of the whole embedding cloud. The bundle stores raw index
   embeddings plus μ_source so this is possible.
2. **Continued JEPA pretraining** on target flows mixed with source flows
   (replay against forgetting). This needs no labels because phase 1 is
   self-supervised, the natural fit of a JEPA model. Then a short phase-2b on
   the source labels, and the index is re-embedded.
3. **DANN (optional).** Port v1's phase 2c to v2: an adversarial domain head
   that makes source and target embeddings indistinguishable. It needs only
   domain labels (source vs target). Used only if 1–2 are not enough in E8.

**Guard.** An adapted bundle is accepted only if both hold:
* source validation accuracy does not drop by more than a set margin;
* target-side signals improve: a lower "unknown" rate, and higher agreement
  with nDPI on target flows whose names are visible.

nDPI is used here as a label-free *check*, never as training labels (§4.9).

**A3 — noticing change over time (drift monitoring).** The bundle stores
reference statistics from validation data: per-category embedding mean and
spread, the "unknown" rate, and the confidence distribution. The app keeps
rolling statistics over the pcaps it processes:
* the unknown rate;
* mean confidence;
* the shift of each predicted category's embeddings (mean distance, or an MMD
  test);
* the nDPI agreement rate when available.

When a signal crosses its threshold, the app reports what is drifting and
suggests an action:
* a growing **cluster of unknown flows** suggests a new app (A1). Clustering
  the unknown embeddings (e.g. HDBSCAN) proposes candidate groups for a person
  to name;
* a **shift of known categories** suggests A2.

Nothing retrains automatically.

**A4 — learning from corrections in the app.**
* When a user corrects a flow in the report, the flow's features, embedding,
  the corrected label, who made it and when go into a **review queue**, not
  straight into the model.
* Accepted corrections are added through A1.
* Every bundle version is kept, so a bad addition can be rolled back.
* This guards against both honest mistakes and deliberate poisoning.

**A5 — deciding early (anytime classification).**
* Decision points: after N = 8, 16, 32, 64 sequence packets. `featurize_pcap`
  computes features on the window up to each N; the window is the existing
  `step6.n_packets` mechanism.
* Training: fine-tuning sees random-length windows, so one encoder works at
  every N. Each N gets its own kNN index (training flows truncated to N) and
  its own thresholds.
* Stop rule: decide at the first N where both stages are confident. The
  thresholds per N are calibrated on validation data for a target precision
  (e.g. 95 %). Hard flows keep accumulating packets, up to "too short" or the
  last N.
* Benefits: real-time results in the app, and the report can state how many
  packets each decision used. Step 8's accuracy-vs-N check gives the starting
  curve.

**What is not adaptive, deliberately.** Labels, the taxonomy and
`domains.yaml` change only by a person's decision. Thresholds change only when
recalibrated as part of an accepted bundle.

### 4.11 Context: making "context-aware" real

**The problem as it stands.**
* **Context today is weak.** It is only P: five hand-crafted, past-only host
  counts (distinct servers and ports, new flows per second, UDP share).
  §4.7 even drops it if mixed-app accuracy falls. Connection merging (§4.7)
  happens after classification, so it is not context inside the embedding.
  No evaluation treats context as the contribution.
* **Context can leak labels.** Training captures are mostly single-app, so a
  host's earlier flows almost always share the target flow's class. P, or any
  context, then becomes a shortcut: "the host was busy with video, so this
  flow is video". On real mixed pcaps that shortcut fails, and today mixed
  traffic is only tested at the end.
* **The current mixed-capture check does not really mix context.** Step 8's
  `merge_pair` time-aligns two captures but keeps each one's own client
  address. P is per client, so each app's flows still see only their own
  history, except where both captures happen to share a client address (the
  5G captures do). This must be fixed (below) before any mixed-app result is
  trusted.

**Redesign: context is a set of flows, encoded and learned.**

*Context set of a flow f.* The other flows of the same host (client) that are
observable at f's decision time:
* **past-only** (default): flows that started in `[t_f − W, t_f)`;
* **past + concurrent** (variant): flows that started before f's decision time
  `t_obs(f)`.

Each context flow is represented only by what had been seen of it by
`t_obs(f)`: its packets up to then, capped at N. This prevents leakage from the
future of the context flows. The client address is used only to *group* flows
into a host; it is never a feature (P3 of PREPROCESSING_V2). A NAT'd pcap
(many users behind one address) mixes users into one "host", which is a known
limit; see Risks.

*Context encoder.*
* Each context flow becomes one token: its flow embedding from the
  packet-level encoder, plus its start time relative to f, its protocol class
  and its bytes / packets so far.
* A small Transformer runs over these tokens (set encoding, at most `C` most
  recent flows).
* The existing cross-attention fusion then attends from f's packet tokens to
  the context tokens, instead of to one hand-crafted vector. This is closer to
  TrafficScope's flow-in-context design.
* P is kept as one extra token, so hand-crafted vs learned context can be
  compared directly.

*Host-context JEPA (pretraining).* A second JEPA objective one level up.
It is renamed from "flow-level JEPA" because "Flow-JEPA" is an existing,
unrelated paper name (F16):
* mask the target flow, or a random subset of a host's flows;
* predict their embeddings, as produced by the EMA target encoder, from the
  remaining flows of the same host window.

This learns which flows occur together: an app opens a characteristic *set*
of connections, e.g. a video call's media stream plus signalling plus STUN.
It needs no labels. It also makes helper flows useful: Step 5's `main_only` label
scope labels them Background, but as context they help identify the app they
belong to.

**Training on mixed traffic (fixes the leak).**
1. **Synthetic mixed-app captures for training**, not only for testing:
   * merge 2–4 single-app *training* captures, shifted in time so they
     overlap;
   * **rewrite the second capture's client address to the first's** (ports
     remapped where 5-tuples would collide), so they look like one device
     running several apps;
   * mix both different classes and the same class, so "mixed" is not itself
     a class signal;
   * include Background-heavy captures.

   This is done on the Step 2 packet tables, then Steps 3–6 are rerun, as
   Step 8 already does. Equivalent pcap files can be made with
   `editcap -t` + `mergecap` (+ `tcprewrite` for addresses). Labels stay per
   flow, from Step 5 on the original captures.
2. **Split discipline:** training mixtures use only train captures, validation
   mixtures only val captures, test mixtures only test captures.
   **F6: stratify by source.** Mixtures are either same-source or
   cross-source, and E11 reports them separately. In a cross-source mixture
   the flows share a host after rewriting, but their MTU, offload, timing
   resolution and handshake style still reveal their source, and through it
   the class. The number of apps and their prevalences are randomised, so
   that a mixture's composition is not itself a signal. The capture and source
   probes run on the context embedding in each stratum.
3. **Context dropout:** randomly drop the whole context, or a subset of
   context flows, during training. The model must also work with little
   context: the start of a capture, quiet hosts, or datasets without host
   information (availability mask, §4.2).
4. **Shortcut diagnostics**, reported per run:
   * *context purity*: the share of context flows with the same label as the
     target, in training vs test;
   * the Step 8 capture probe run on the context embedding;
   * E11's single-app vs mixed gap.
5. **Real mixed pcaps** for testing: new PCAPdroid captures with several apps
   running (per-socket app labels), and the public ITC-Net-MingledApp dataset
   (Data in Brief 2026). Synthetic mixing does not reproduce
   bandwidth sharing or TCP interplay between apps. It is a training aid and
   a first test, not the final evidence.

**Fix to the existing check.** Step 8 `mixed_capture.merge_pair` gets the same
client-address rewrite (plus port remapping), so its results reflect a shared
host. Until then, its numbers for sources with different client addresses do
not test context.

**Ablation as the evidence (E11).** Context is the paper's contribution only
if E11 shows all three:
* learned context beats no context and hand-crafted P on **mixed** traffic;
* the gain is not a single-app artefact (models trained on mixed captures
  hold up on mixed tests);
* the result is stable across window sizes W.

If it fails, the report says so, and the app uses the no-context model.

### 4.12 Required baselines, ablations and evaluation fixes

These come from the literature check and apply to every protocol in §4.5.

**Baselines** (identical splits and windows; P8):

| Id | Baseline | Why |
|---|---|---|
| B1 | 1-NN / kNN on raw standardised metadata of the first 10 and 30 packets | matches deep models on many datasets (Pesek et al., TMA 2025; Jerabek et al.) |
| B2 | XGBoost / LightGBM on S + H, and on flattened X | gradient-boosted trees beat byte-based foundation models under strict splits (Sweet Danger of Sugar) |
| B3 | supervised Transformer, same encoder, no pretraining | FlowCLIP's supervised variant beat its own pretraining |
| B4 | randomly initialised encoder + SupCon + kNN | a random-init ET-BERT matched the pretrained one |
| B5 | external models under the strict protocol: TrafficScope (official code) and MAppPrint for context; the CESNET universal embedding and FlowCLIP for metadata pretraining; Pcap-Encoder, ET-BERT, YaTC, netFound for byte models | positioning |

**Ablations that carry the paper:**

| Id | Ablation | Tests claim |
|---|---|---|
| A-P1 | packet level: JEPA vs masked reconstruction (MAE) vs contrastive vs none, identical encoders; frozen kNN, linear probe and fine-tuning; label fractions 10 / 25 / 50 / 100 % | C3 |
| A-P2 | embedding isotropy with and without VICReg | C3 (answers the anisotropy critique of network foundation models) |
| A-H1 | flow level: host-context JEPA vs masked flow reconstruction (GraphIDS-style) vs no flow-level objective | C2 |
| A-C1 | E11 as in §4.11, with mixtures stratified same-source / cross-source, plus real mixed tests; context purity and probes in every cell | C1 |
| A-S1 | SupCon on vs off, for closed-set accuracy **and** unknown AUROC / FPR@95TPR on held-out apps (F5: metric objectives can hurt rejection) | engineering choice |

**Evaluation fixes:**

| Fix | Change |
|---|---|
| F4 duplicate sequences | Hash each flow's window (sizes, directions, quantised gaps); report and remove identical sequences that occur in more than one split. Step 3 removes only duplicate packets |
| F7 named-flow bias | `eval_min_confidence: high` keeps only flows named by SNI / DNS, but the claim concerns flows without names. Add a test set labelled on the device (per-socket attribution: new PCAPdroid captures, MIRAGE-2019). Report the share of test flows with their own SNI, and accuracy separately with and without SNI. DoH breaks the DNS rule for browser captures; mark them |
| F8 realistic ECH | E6 condition D1′ (§4.9) |
| F11 tooling drift | E9 on CESNET-TLS-Year22 time splits, respecting its exporter-change break. Capture-tool differences can look like concept drift. The A2 guard is checked on held-back target labels, because a lower unknown rate can come from loosened thresholds |
| F12 adaptation baselines | E8 includes a traffic UDA baseline (DANN or MMD) and a TENT-style entropy test-time baseline next to re-centering and continued pretraining |
| F13 early decision | E10 reported also under D2 (handshake cut) and on later time windows. Handshake packets drift the most (CESNET-QUIC22). Show the full accuracy-vs-N curve |

**Benchmarks for E0.**
* CESNET-QUIC22 and CESNET-TLS-Year22 through CESNET DataZoo (level C, with
  official time splits; packet-level claims only, since they have no host
  context).
* MIRAGE-2019 and UTMobileNet2021 (via tcbench) for mobile apps.
* ITC-Net-MingledApp for real mixed traffic.
* ISCX VPN-nonVPN and USTC-TFC in E0 only, with caveats about their legacy,
  largely unencrypted traffic.

## 5. External tools: what we use and what we build

A tool is adopted only where it is clearly better than our own code for this
work. The rest are built in the repository, and the reason is recorded here.

**Adopted**

| Tool | Where | Why it beats building our own |
|---|---|---|
| **tshark** (Wireshark) | Step 2 alternative parser; `crosscheck` | the reference protocol decoder; already wired in |
| **nDPI**, run through **NFStream** | Step 5 **second opinion** next to `domains.yaml` (pcaps only); **baseline** in E6; optional side-by-side column in the app (§4.9) | ntop maintains signatures for hundreds of apps, which we could never write by hand. Each flow gets an nDPI app name in the discovery report and the audit sample, plus an agreement rate. nDPI never sets the final label alone and never becomes a model feature (it reads SNI and payload). Its app names are mapped through `taxonomy.yaml`. Optional extra in `requirements-prep.txt` (LGPL) |
| **Official code of earlier models** (ET-BERT, YaTC, TrafficScope, netFound, … per your list) | E0 baselines | re-implementing baselines invites unfair comparisons; their own code on our splits is the standard |
| **CESNET DataZoo** | loading CESNET datasets with official splits | only if CESNET datasets are on your list; gives their exact protocol for E0. The data still goes through our level-C converter |
| **QuaPy** | test oracle for the share correction (F10): CC / ACC / PACC / SLD reference implementations | our per-level version must agree with it on the flat case |
| **tcbench** | loading MIRAGE-2019 / UTMobileNet2021 with documented cleaning | avoids re-deriving their known data problems |
| **mergecap / editcap** (Wireshark) | E5 test pcaps | builds *real* multi-app pcap files, so E5 tests the whole application path, file to report. Step 8's table-level merge stays for fast checks |
| **PCAPdroid** | collecting any new captures | free per-app ground truth on Android: each connection is tagged with its app. Data collection, not code |

**Built ourselves**

| Candidate tool | Why we don't use it |
|---|---|
| NFStream / ipfixprobe / Zeek as the **feature extractor** | none produces availability masks, past-only host context, retransmission / out-of-order flags or offload splitting, and none reads the CSV / record formats. Using one would break "one extractor for training, inference and every dataset" |
| CICFlowMeter | statistics only (no packet sequence), plus the termination and timeout bugs reported by Engelen et al. 2021 |
| QuaPy as the production correction | ours must work per level, with the unknown / Background / too-short buckets and connection merging; QuaPy is kept as the test oracle (above) |
| PyTorch-OOD ("unknown" detection) | the kNN stages already give distances and vote margins at both levels; a calibrated threshold is consistent with them. Revisit only if E4 shows it is not enough |
| Gradio / Streamlit | quick to start, but a second app framework next to the API. A FastAPI service with one static report page covers upload → table → download with fewer moving parts. Gradio stays an option for a throw-away demo |
| tcpreplay / tcprewrite | nothing needs live replay; mergecap / editcap cover file-level mixing |
| Hydra / MLflow | YAML configs with `--set` overrides and wandb already cover config and tracking |

## 6. Repository layout (target)

```
src/netjepa_prep/
  v2/
    ingest/               pcap.py (current reader), wireshark_csv.py, <dataset>.py ...
    featurize.py          featurize_pcap: steps 2-6 for one capture, in memory
    labelers/ndpi.py      nDPI / NFStream second-opinion labels for Step 5 (optional)
    mix.py                synthetic mixed-app captures (time shift, client-address rewrite,
                          port remap) for training / val / test, from the matching split
    step1..step8          as today; step 6 adds availability and context sets (host, window,
                          observable-at-decision-time); step 7 adds protocols and category +
                          app labels; step 8 mixed_capture gets the address rewrite
  configs/
    preprocessing_v2.yaml
    domains.yaml
    taxonomy.yaml
    datasets/<name>.yaml
src/netjepa/
  datasets/v2.py          multi-dataset, availability-aware, dataset-balanced sampling
  adapters/v2.py          availability inputs + availability dropout
  hierarchy.py            two-level SupCon loss, two-stage kNN, per-stage unknown thresholds
  context.py              context encoder over a host's flows + host-context JEPA objective
  bundle.py               export / load / validate a model bundle
  inference/              pcap -> per-flow (category / app) -> two-level distribution report,
                          early decision per N (A5);
                          optional "nDPI says" column when nfstream is installed
  app/                    FastAPI service: upload pcap -> report page / JSON / CSV
  adapt/                  index.py (A1 add-app, bundle versions), domain.py (A2 re-centering,
                          continued pretraining, optional DANN), drift.py (A3), feedback.py (A4)
  scripts/                train_v2, evaluate_v2 (per protocol), export_bundle
```

## 7. Roadmap

Reordered after the literature check. Track R (the research core) comes
before track S (the system), because R decides whether the paper's claims
hold. Each stage ends with something runnable and a test.

**Track R: research core**

| Stage | Deliverable | Done when |
|---|---|---|
| 0 ✅ | Package split + removal of v1 (`refactor/split-prep-train`) | tests green, pushed |
| R1 | **Data:** 5G raw pcaps downloaded and run through v2 (F1); real-data run of steps 1–8 on VLC, 5G, cloud gaming; `domains.yaml` approved; cross-split duplicate-sequence check (F4); artefact handling (F15) | step 1–8 reports; duplicate rate reported; source-confounded categories listed |
| R2 | **Input-level masking** (F2): mask before the encoder; S / H / B from visible packets during pretraining; DBSCAN term removed | unit test: the pretraining context depends only on visible packets |
| R3 | **Baselines B1–B4** on R1's splits (P8) | baseline table; the bar for C3 is known before any JEPA tuning |
| R4 | **Mixing and context sets:** fix Step 8 mixed-capture address rewrite; `mix.py` with same-/cross-source strata and randomised composition (F6); context sets in Step 6; context purity diagnostic | a test shows mixed flows really share a host; purity reported per split |
| R5 | **Real mixed and on-device-labelled test data** (F7): PCAPdroid captures with several apps, incl. the 5G-only categories on a second device (F1); ITC-Net-MingledApp loader | named vs unnamed flow accuracy reportable |
| R6 | **Context model:** context encoder + host-context JEPA + context dropout; ablations A-C1 (E11) and A-H1 | E11 table on single-app, same-/cross-source synthetic mixed and real mixed traffic, with purity and probes |
| R7 | **Packet-level ablations** A-P1, A-P2 and SupCon on / off A-S1 (F5) | C3 table vs B1–B4; isotropy; unknown AUROC |
| R8 | **Benchmarks:** CESNET (DataZoo), MIRAGE / UTMobileNet (tcbench) converters; E0 / E2 / E3; external models B5 | results table vs earlier work |

**Track S: the system (engineering; may become a separate paper, F14)**

| Stage | Deliverable | Done when |
|---|---|---|
| S1 | `featurize_pcap` + model bundle + `netjepa.inference` (CLI) + `netjepa.app` (FastAPI + report page) | a synthetic pcap gives the same features in batch and app paths (test) |
| S2 | Ingest layer + `wireshark_csv` converter (other packet-CSV datasets; 5G uses pcaps, F1) | a pcap and its CSV export give matching packet tables except declared-missing fields (test) |
| S3 | Availability masks + dropout | source probe including availability near chance on synthetic mixed data |
| S4 | Taxonomy (category → app), two-level SupCon + two-stage kNN, per-category thresholds (F9) | both levels and end-to-end reported; flat baseline; "category / unknown app" works on a held-out app |
| S5 | nDPI second opinion + E6 with D1′ (F8) | E6 table; nDPI reported as agreement |
| S6 | Per-flow buckets + two-level distribution report; share correction with QuaPy oracle and bootstrap CIs (F10) | E5 on single- and mixed-app test pcaps |
| S7 | Adaptivity A1–A5 with baselines F12 / F13 | E7–E10 tables |

**Before submission:** re-check the "to our knowledge" claims (packet-level
JEPA, host-context JEPA, mixture-based shortcut control) in Google Scholar,
dblp and the NetAI / GNNet / NNI workshop programs. Verify every citation the
report lists as snippet-only. Keep the project's video out of double-blind
submissions.

## 8. What stays the same

* `main` keeps v1 untouched: the reproduction path for the published results,
  and the baseline for a v1-vs-v2 comparison on the same captures.
* The v2 steps, labelling rules, splits and checks. They are extended, not
  replaced.
* The one-way dependency: `netjepa_prep` never imports `netjepa` or torch.

## 9. Risks

| Risk | Mitigation |
|---|---|
| Lower-fidelity data teaches source shortcuts | availability dropout, source probe with availability, E2/E3 |
| Label taxonomies don't line up | explicit mapping files; classes without a match stay dataset-specific |
| One large dataset dominates training | dataset-balanced sampling in pretraining and fine-tuning |
| The app sees apps never trained on | kNN-distance "unknown" (E4) |
| Real pcaps mix many apps | per-flow classification + pcap-level aggregation (E5) |
| A stage-1 mistake makes stage 2 wrong | top-2 categories when stage 1 is uncertain; stage-2 accuracy reported given the true category, to separate the two error sources |
| Some categories have one app, or none labelled (web browsing) | stage 2 only where ≥ 2 apps; the report shows category-only results there |
| nDPI names are coarse or wrong for some apps | second opinion only; `domains.yaml` decides; audit sample measures agreement |
| Continued pretraining makes the model forget the source | replay of source flows; acceptance guard on source validation accuracy (A2) |
| Feedback is wrong or malicious | review queue, provenance, versioned bundles with rollback (A4) |
| The kNN index grows without bound | cap per app; replace with prototypes (cluster centres) if it slows inference |
| Early decisions are wrong more often | thresholds per N calibrated for a target precision; E10 reports the trade-off |
| Context is a label shortcut (single-app captures) | train on synthetic mixed captures, context dropout, purity and probe diagnostics, mixed-first evaluation (§4.11) |
| Synthetic mixing is unrealistic | treated as a training aid; real mixed pcaps (PCAPdroid, several apps) as the final test |
| NAT: one address, many users | context then mixes users; report it, and fall back to the no-context model when a pcap has many concurrent hosts behind one address |
| Category = source for live_streaming / online_gaming (F1) | 5G raw pcaps; captures of those categories on a second device; otherwise report them as source-confounded |
| The JEPA pretext leaks its target via context features (F2) | input-level masking and visible-only context during pretraining (R2), before any JEPA result |
| Pretraining adds nothing over simple baselines | baselines first (R3); the claim is restricted to where JEPA wins (low-label, cross-source, open-set) |
| SupCon hurts unknown rejection (F5) | ablation A-S1; per-category thresholds |
| The model just imitates nDPI | nDPI never sets training labels alone; E6 D1 tests on flows where nDPI has no information |
| A paper's protocol can't be reproduced exactly | report E0 as "as close as possible", stating the difference |

## 10. Open decisions

1. **Dataset list and papers** to benchmark against (you'll send). For each
   one I'll check the format and documentation before writing a converter.
2. **Label granularity for the app:** app names, categories, or both (proposal:
   both, via the taxonomy).
3. **5G data:** the raw pcaps exist on IEEE DataPort (`raw_pcap.zip`,
   432 GB, login required). Proposal: download them and use level A (F1).
4. ✅ **Model-side fixes:** input-level masking and removing DBSCAN are now
   stage R2 (F2), a prerequisite for the JEPA claims.
5. **"Unknown" policy:** threshold on kNN distance (proposal), or a separate
   open-set classifier.
6. ✅ **Package split and v1 removal** (stage 0): done on
   `refactor/split-prep-train`; v1 remains on `main`.
7. **Distribution headline:** share of flows (as requested; proposal: count
   connections, merging active-timeout continuations), of bytes, or both shown.
   Also the minimum flow length below which a flow is "too short" (proposal:
   3 sequence packets).
8. ✅ **Taxonomy:** decided (§4.8). 8 categories as they are; app names
   merged across sources; YouTube Live = `live_streaming / youtube`;
   single-app categories report "unknown app" plus a hint unless close to the
   known app; web browsing is category only.
9. ✅ **nDPI:** second-opinion labeller, E6 baseline and optional side-by-side
   column in the app (§4.9); optional extra in `requirements-prep.txt`.
10. **DANN back (A2 step 3):** proposal: only if re-centering and continued
    pretraining are not enough in E8.
11. **Corrections in the app (A4):** proposal: yes, through a review queue.
12. **Early decision (A5):** decision points (proposal: 8 / 16 / 32 / 64) and
    target precision (proposal: 95 %).
13. **Who accepts an adapted bundle:** proposal: always a person; no automatic
    retraining.
14. **Context window and set:** past-only (proposal, real-time safe) or past +
    concurrent up to decision time; W (proposal: 60 s, ablated 10 / 60 /
    300 s); maximum context flows `C` (proposal: 32).
15. **Real mixed-app captures:** record some with PCAPdroid while several apps
    run (proposal: yes, a small set as the final mixed test).
16. **One paper or two:** research paper (C1–C3) plus a separate systems / tool
    paper for the application and adaptivity (proposal), or one paper (F14).
17. **Second-device captures** of live streaming and online gaming, plus real
    mixed-app captures with PCAPdroid (proposal: yes; required for C1 and
    F1).
