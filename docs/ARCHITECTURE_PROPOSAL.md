# Net-JEPA: proposed architecture (draft for discussion)

Status: **proposal only, nothing here is built yet.** It describes how I suggest
taking the repository from where it is now (branch `refactor/split-prep-train`:
`netjepa_prep` with preprocessing v2, and `netjepa` with the model) to the end
goal. Decisions already made are marked ✅; open
ones are collected in [Open decisions](#10-open-decisions).

---

## 1. Goals

1. **An application that identifies the app behind any pcap.** Given a pcap, it
   says which application(s) produced it, and says "unknown" when it does not
   know.
2. **A correctly trained model.** No shortcuts from capture, source or exporter;
   no test data in training or tuning.
3. **Benchmarks against earlier work** on several public datasets, including
   each paper's own protocol, so the numbers can be compared.
4. **As much training data as possible.**

## 2. Principles

| # | Principle | Why |
|---|---|---|
| P1 | **The pcap is the reference format.** Every dataset is converted to the same per-packet table that pcap parsing produces, as far as its format allows. | The app receives pcaps; training data must mean what pcap data means. |
| P2 | **One feature extractor for training and inference.** The app calls the same code (`featurize_pcap`) that built the training set. | Any difference between the two paths silently costs accuracy. |
| P3 | **Missing information is explicit, never faked.** A feature a dataset cannot provide is marked unavailable, not zero-filled or guessed. | ✅ chosen: one model + availability masks. |
| P4 | **Labels are mapped, not merged blindly.** Each dataset keeps its native labels; a mapping file links them to a shared taxonomy. | Datasets name classes differently (apps vs categories). |
| P5 | **Pretrain on everything, fine-tune on what is labelled.** | JEPA pretraining needs no labels, so every flow of every dataset helps. |
| P6 | **Two kinds of evaluation:** the paper's own protocol for comparison, and a strict protocol (capture-level, cross-dataset, open-set) for the real claim. | Many published protocols split flows at random, which flatters results. |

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
| 1 JEPA pretraining | **all** flows of all datasets' training captures, labelled or not, any fidelity | availability-aware; balanced across datasets so one large dataset does not dominate |
| 2b SupCon fine-tuning | labelled flows mapped to the taxonomy | **two-level loss** (category + app, §4.8); class-balanced; optional per-dataset heads for native-label benchmarks |
| 3 kNN | fine-tuned embeddings | two stages: category, then app within that category (§4.8); also gives the distances used for "unknown" |

Test captures of every dataset are excluded from pretraining as well.
Hyperparameters are tuned on validation captures only.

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

Every protocol is reported at **both levels**:
* stage-1 category accuracy and macro-F1;
* stage-2 app accuracy *given the true category*;
* end-to-end app accuracy (both stages right).

E4 has two variants: an unseen app of a known category, which should give
"*category* / unknown app", and an unseen category, which should give
"unknown".

Step 8 checks (source probe, ablation, accuracy vs N, robustness,
mixed-capture) run on every training set.

### 4.6 Model bundle and the application

**Bundle** (one directory, versioned): checkpoint, kNN index, scalers,
`feature_schema.json`, preprocessing config, taxonomy and an "unknown"
threshold. The app refuses a bundle whose feature schema hash does not match
its extractor.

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
Quantification methods such as "adjusted classify-and-count" (Forman, 2008;
verify before citing) correct the shares using the confusion matrix measured
on validation data. Report raw and adjusted shares. The correction runs
per level: categories first, then apps within each category. We implement it
ourselves (§5).

**Multi-app pcaps.** Training captures are mostly single-app, while real pcaps
mix apps. Two consequences:
* The past-only host context P sees other apps' flows in a real pcap. Step 8's
  mixed-capture test measures exactly this and is the main check for the app.
  If accuracy drops there, the app uses the model trained without P.
* Evaluation E5 is done on mixed pcaps as well as single-app ones.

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
* This follows the "use the label hierarchy in contrastive learning" line of
  work; a citation is to be chosen and verified.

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
| D2 handshake missing | the first seconds of every connection cut (editcap time window) | both lose the handshake packets; shows how much each relies on the start of a flow |
| D3 tunnelled | real VPN / tunnel captures, only if a dataset on the list has them | nDPI sees only the tunnel protocol |

Reported per condition, for nDPI, Net-JEPA, and "nDPI if it answers, else
Net-JEPA":
* per-flow accuracy and macro-F1, at both levels;
* coverage: the share of flows each system names at all;
* the E5 distribution error.

D1 is a simulation: real ECH also changes ClientHello lengths slightly, so
state it as such in the paper. D1 rewrites bytes inside the pcap, so the
D1 copies are written to the evaluation run directory and the originals are
never modified.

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
| **mergecap / editcap** (Wireshark) | E5 test pcaps | builds *real* multi-app pcap files, so E5 tests the whole application path, file to report. Step 8's table-level merge stays for fast checks |
| **PCAPdroid** | collecting any new captures | free per-app ground truth on Android: each connection is tagged with its app. Data collection, not code |

**Built ourselves**

| Candidate tool | Why we don't use it |
|---|---|
| NFStream / ipfixprobe / Zeek as the **feature extractor** | none produces availability masks, past-only host context, retransmission / out-of-order flags or offload splitting, and none reads the CSV / record formats. Using one would break "one extractor for training, inference and every dataset" |
| CICFlowMeter | statistics only (no packet sequence), plus the termination and timeout bugs reported by Engelen et al. 2021 |
| QuaPy (share correction) | the correction is a few lines (confusion-matrix inversion, optionally EM), but ours must work per level, with the unknown / Background / too-short buckets and connection merging. QuaPy is expected to need wrapping for that (to check). It may serve as a test oracle for the flat case |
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
    step1..step8          as today; step 6 adds availability; step 7 adds protocols E0-E5
                          and category + app labels
  configs/
    preprocessing_v2.yaml
    domains.yaml
    taxonomy.yaml
    datasets/<name>.yaml
src/netjepa/
  datasets/v2.py          multi-dataset, availability-aware, dataset-balanced sampling
  adapters/v2.py          availability inputs + availability dropout
  hierarchy.py            two-level SupCon loss, two-stage kNN, per-stage unknown thresholds
  bundle.py               export / load / validate a model bundle
  inference/              pcap -> per-flow (category / app) -> two-level distribution report;
                          optional "nDPI says" column when nfstream is installed
  app/                    FastAPI service: upload pcap -> report page / JSON / CSV
  scripts/                train_v2, evaluate_v2 (per protocol), export_bundle
```

## 7. Roadmap

Each stage ends with something runnable and a test.

| Stage | Deliverable | Done when |
|---|---|---|
| 0 ✅ | Package split + removal of v1 (`refactor/split-prep-train`) | tests green, pushed |
| 1 | `featurize_pcap` + model bundle + `netjepa.inference` (CLI) + `netjepa.app` (FastAPI + report page) | a synthetic pcap gives the same features in batch and app paths (test) |
| 2 | Ingest layer + `wireshark_csv` converter (5G) | a pcap and its Wireshark CSV export give matching packet tables except declared-missing fields (test) |
| 3 | Availability masks + dropout in steps 6–7 and the adapter | source probe including availability is near chance on synthetic mixed data |
| 4 | Taxonomy (category → app) + dataset configs + protocols E0–E5; nDPI second-opinion labels | each protocol reproducible from one command |
| 4b | Two-level SupCon + two-stage kNN (`netjepa/hierarchy.py`) | both levels reported for E1; "category / unknown app" works on a held-out app |
| 4c | nDPI baseline + E6 (D0–D2 on the current test pcaps; D3 if a VPN dataset is added) | E6 table for nDPI, Net-JEPA and the combination |
| 5 | Real-data run on VLC, cloud gaming and 5G; `domains.yaml` approved | reports of steps 1–8 |
| 6 | One converter per dataset on your list; benchmarks E0–E5 | results table vs earlier papers |
| 7 | Per-flow buckets + distribution report in the app; "unknown" calibration; optional share correction | E4 / E5 reported on single- and mixed-app test pcaps |
| later | Model-side fixes (masking before the encoder, VICReg on the target), only if you want them | — |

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
| The model just imitates nDPI | nDPI never sets training labels alone; E6 D1 tests on flows where nDPI has no information |
| A paper's protocol can't be reproduced exactly | report E0 as "as close as possible", stating the difference |

## 10. Open decisions

1. **Dataset list and papers** to benchmark against (you'll send). For each
   one I'll check the format and documentation before writing a converter.
2. **Label granularity for the app:** app names, categories, or both (proposal:
   both, via the taxonomy).
3. **5G data:** use it through the CSV converter (level B), or also look for
   the original pcaps.
4. **Model-side fixes** (masking after fusion, inert DBSCAN, VICReg on the
   stop-grad target): leave as they are, or schedule after stage 4.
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
