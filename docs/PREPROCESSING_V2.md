# Net-JEPA preprocessing v2

v2 turns raw `.pcap` / `.pcapng` files into per-flow tensors that describe
**application behaviour only**, using nothing that is unavailable at decision
time. It replaces the original (v1) preprocessing, which remains on the `main`
branch; v1 is described below for reference.

| | v1 | v2 |
|---|---|---|
| Code | `main` branch: `src/netjepa/data/`, `scripts/build_traffic_dataset.py` | `src/netjepa_prep/v2/` (+ `src/netjepa/datasets/v2.py`, `src/netjepa/adapters/v2.py`) |
| Input | Wireshark packet CSVs (pcaps are first converted to that CSV form) | raw pcaps only, one extractor for every source |
| Label | the capture's class, for every flow | per flow: app / Background / uncertain |
| Context | first-64-packet statistics + whole-capture host statistics | observation-window statistics + past-only host statistics |
| Split | train / test by capture | train / val / test by capture, several seeds |

Status of this document: the code is implemented and unit-tested on synthetic
captures. **It has not been run on the real datasets yet** — see
[What is left](#what-is-left-to-do).

## Running it

```bash
make install                                        # or make install-prep: preprocessing only
make test                                           # synthetic-pcap tests

# steps 1-7 -> data/processed_v2/<run_id>/
python -m netjepa_prep.v2.cli run --set paths.raw=/path/to/net_data

# build domains.yaml from the discovery report, then redo labelling and assembly
python -m netjepa_prep.v2.cli run --run-dir data/processed_v2/<run_id> --steps 5,7

python -m netjepa_prep.v2.cli check all --run-dir data/processed_v2/<run_id>
python -m netjepa.scripts.train_v2 --run-dir data/processed_v2/<run_id> --device cuda
```

`paths.raw` must contain one folder per source (`sources.*.root` in the
config). Every threshold below is a key of
`src/netjepa_prep/configs/preprocessing_v2.yaml`; override with a config file
(`--config`, deep-merged over the defaults) or `--set key=value`.

A run directory holds `run_config.yaml` (the exact config), `run_meta.json`,
`logs/run.log`, the artifacts of each step and `reports/`. Steps can be re-run
in place (`--run-dir … --steps`), or in a *derived* run (`--derive-from`) that
recomputes only the given steps and reads everything else from its parent.
Steps 1–4 and 6 process one capture per worker process.

| Step | Module | Main outputs |
|---|---|---|
| 1 | `step1_inventory.py` | `manifest.parquet`, `reports/step1_inventory.json` |
| 2 | `step2_parse.py` (`decode.py`, `handshake.py`, `pcapio.py`) | `packets/<id>.parquet`, `handshake_meta.parquet`, `reports/step2_parse.csv` |
| 3 | `step3_clean.py` | `packets_clean/<id>.parquet`, `reports/step3_cleaning*.csv` |
| 4 | `step4_flows.py` | `packets_flow/<id>.parquet`, `flows.parquet`, `reports/step4_flow_audit.csv` |
| 5 | `step5_label.py` | `flow_labels.parquet`, `reports/step5_*.csv` |
| 6 | `step6_features.py` | `features/*.npz`, `features/index.parquet`, `feature_schema.json` |
| 7 | `step7_assemble.py` | `splits.json`, `labels.json`, `pools/<seed>/…`, `dataset_stats.md` |
| 8 | `step8_checks/*.py` | `reports/step8_*.csv` |

---

## v1 as implemented (reference)

The v1 code is no longer in this branch; it is on `main` (paths below refer to
`main`).

Details the paper leaves open, read from the code.

**Packet sequence, 9 values per packet** (`data/features.py`):

| # | Value |
|---|---|
| 0 | `length / 1500` — `length` is the Wireshark frame length. For the 5G CSVs that is the IP length (no link header); for pcaps converted with `convert_vlc_pcap.py` it is `len(pkt)` **including the 14-byte Ethernet header** |
| 1 | `log1p(IAT in seconds) / 10` |
| 2 | size × direction (`+` client→server), not a bare ±1 |
| 3–6 | protocol one-hot: TCP/TLS, UDP, QUIC, other. QUIC means "Wireshark said QUIC" for the CSVs and "UDP on port 443" for pcaps |
| 7 | `min(rtt, 2 s) / 2`, the flow's RTT repeated on every packet |
| 8 | RTT-valid flag, repeated |

RTT (`src/netjepa/data/rtt.py` on `main`): SYN→SYN-ACK, else ClientHello→ServerHello, else first
client packet → first later server packet; valid if 0 < rtt < 5 s. Padding is
zeros with a boolean mask (True = real).

**Flow context, 15 values**: `proto_id/3`, `log1p(duration)/10`,
`log1p(iat_mean)/10`, `log1p(iat_std)/10`, SYN / FIN / RST counts ÷ packets,
`log1p(packets per second)/10`, `log1p(n_dst_ips)/10`, `log1p(n_dst_ports)/10`,
`log1p(n_src_ports)/10`, `log1p(conn_per_sec)/10`, `min(n,200)/200`,
`min(rtt,2)/2`, RTT-valid. The four the paper does not name are `proto_id`,
the packet count, and the RTT pair. Duration and IAT statistics cover the
first 64 packets (flows are truncated before the context is computed); the
four host statistics cover the **whole capture**.

**Other v1 behaviour worth knowing**

* `parser.py` takes ports from the Wireshark `Info` text. TLS and QUIC rows
  have no ports there (`"Client Hello"`, `"Initial, DCID=…"`), so those packets
  get port 0 → 0 and are grouped per IP pair, not per connection.
* `parse_csv` reads at most 500,000 rows per file.
* Client = sender of a SYN, else the private endpoint, else the first sender.
* 30 s idle timeout only; flows under 5 packets are dropped.

---

## Step 1 — source inventory

One row per file in `manifest.parquet`: `capture_id` (`<source>_<index>`,
index over the sorted file list), SHA-256, class prior, link type, time span,
packet count. Byte-identical files are marked `duplicate_of` and processed
once. Files with an export extension (`.csv`) get `pcap_available = false` and
are never parsed: v2 features must all come from one extractor.

* `sources.<name>.class_map` — path substring → `capture_class` (longest key
  wins). The class is a prior for Step 5 and the stratification label for
  Step 7, never a flow label by itself.
* `device`, `capture_point`, `tunnelled`, `mixed_apps` come from each
  dataset's documentation and default to `unknown` / `false`.
* `step1.use_capinfos` — `auto` uses Wireshark's `capinfos` when installed,
  otherwise a built-in single pass over the file.

*Why:* different exporters use different timeouts, direction rules and size
definitions; a class that comes mostly from one source lets a model learn the
exporter (CESNET-QUIC22 / TLS22 build every flow with one exporter; Engelen et
al. 2021 trace label errors in CICIDS2017 to exporter behaviour).

## Step 2 — packet parsing and decapsulation

`step2.extractor: python` (default) is a built-in streaming reader for pcap and
pcapng plus a byte-level decoder; `tshark` is an alternative backend with the
same output schema.

* Link layers: Ethernet, raw IP, Linux SLL / SLL2, null/loopback; 802.1Q/ad
  VLAN tags, PPPoE and MPLS are skipped over.
* Tunnels (`step2.decap`): GTP-U (UDP `gtpu_port`, with optional
  sequence / N-PDU / extension headers), GRE, VXLAN, IP-in-IP. The **inner**
  packet is kept; `tunnel_type` and `teid` record what was removed.
* IPv4 and IPv6 (extension headers walked). Fragments are flagged
  `is_fragment`; the built-in extractor does not reassemble them.
* ICMP / ICMPv6 / IGMP are kept with their protocol number.
* **Size definition:** `payload_len` = transport payload bytes (TCP: IP length
  − IP header − TCP header; UDP: UDP length − 8), taken from the header length
  fields, so a short snaplen does not change it. This is the only size used in
  features.
* Timestamps: float64 seconds. Packets are written in capture order; Step 3
  sorts them.

`handshake_meta.parquet` (labelling only): TLS ClientHello SNI (reassembled
across TCP segments, up to `sni_max_bytes`), QUIC v1/v2 Initial SNI (Initial
packets are decrypted with the keys derived from the connection ID, RFC 9001;
needs the `cryptography` package), and DNS answers (A / AAAA / CNAME, each
attributed to the queried name).

Two extra boolean columns, `is_tls_ch` and `is_quic_long`, are derived from
the first payload bytes for Step 4's protocol class. `pkt_hash` (CRC-32 of the
IP packet) exists only for duplicate detection.

*Why:* inside a GTP-U tunnel every user shares the outer 5-tuple, so without
decapsulation different apps merge into one flow. Stripping link-layer headers
follows Deep Packet (Lotfollahi et al. 2020).

## Step 3 — cleaning and flagging

Per capture, after a stable sort by timestamp:

| Flag / action | Rule | Config |
|---|---|---|
| duplicate — **dropped** | same 5-tuple, seq, ack, payload length, IP ID and packet hash within the window | `step3.dup_window_ms` (1) |
| `is_pure_ack` | TCP, no payload, ACK set, no SYN/FIN/RST | |
| `is_retx` | TCP segment whose byte range was already fully seen in that direction | |
| `is_ooo` | segment starting below the highest byte seen but carrying new bytes | |
| `is_keepalive` | 0–1 byte segment at (next expected byte − 1) | |
| `is_offload_split` | payload larger than the connection MSS is split into `ceil(len/MSS)` virtual packets with the same timestamp | `step3.offload_mode` (`split` \| `cap` \| `off`), `default_mss_v4` (1460), `default_mss_v6` (1440), `tcp_timestamp_overhead` (12) |

The MSS is the smallest value announced in the connection's SYNs, minus the
timestamp-option overhead when timestamps are in use. "Negative timestamp
gaps" cannot exist after sorting, so the report counts how many packets were
out of order in the file instead (`n_ts_disorder`).

`reports/step3_cleaning_by_source.csv` compares the rates by source; large
differences are an early sign of a source confound.

*Why:* retransmissions, reordering, ACK behaviour and offload reflect the
network, the TCP stack and the capture NIC, not the application (Rosetta, Xie
et al. 2023; TrafficScope, Zhao et al. 2025).

## Step 4 — flow construction

Key: the two (IP, port) endpoints in sorted order, plus protocol. A flow ends
at the first of:

| `end_reason` | Rule | Config |
|---|---|---|
| `idle` | no packet for the idle timeout | `step4.idle_timeout_s` (60) |
| `active` | flow older than the active timeout; the rest continues as a new flow with `continuation = true` and the same client | `step4.active_timeout_s` (300) |
| `rst`, `fin` | TCP RST, or FIN from both sides. Trailing packets within the grace period stay in the flow; a new SYN ends the grace period at once | `step4.fin_grace_s` (2) |
| `syn_reuse` | a new SYN with a different sequence number on a flow that never closed | |
| `capture_end` | capture stopped while the flow was live | |

The grace period is also applied after RST, so teardown packets do not become
tiny artifact flows. Later IP fragments (no ports) are not assigned to flows.

Client side, first rule that applies (`direction_rule`): `syn` (sender of a SYN
without ACK) → `port` (exactly one endpoint is on a known server port:
`step4.server_ports`, `server_port_ranges`) → `first_pkt`. v1's "private
address = client" rule is dropped because it fails when both ends are private.

`proto_class`: `tcp_tls` (a ClientHello was seen, or server port 443),
`tcp_other`, `udp_quic` (the first client data packet has a QUIC long header),
`udp_other`, `other`.

`n_data_pkts` counts *sequence packets*: every packet that is neither a pure
ACK nor a keepalive.

*Why:* idle + active timeouts are standard flow export practice (IPFIX);
FIN/RST termination follows CICFlowMeter / Zeek; Engelen et al. 2021 show what
termination bugs do to a dataset.

## Step 5 — flow labelling

First rule that fires wins.

1. **Background by rule** — `step5.background_ports`, `background_protocols`,
   `background_nets` (broadcast, multicast, link-local).
2. **SNI** — a ClientHello on the flow's 5-tuple inside its lifetime
   (± `sni_join_slack_s`), matched against `domains.yaml`.
3. **DNS** — for flows without SNI: the flow's server IP was named by a DNS
   answer before the flow started and within the answer's TTL (capped at
   `dns_ttl_cap_s`, 600 s), by default only if the same client asked
   (`dns_require_same_client`).
4. **ASN** — optional (`asn_db`, `asn_confirm`): can lower a name match to low
   confidence, never creates a label.
5. **Dominance fallback** — single-app captures only: the smallest set of
   *unnamed* (client, server endpoint) groups carrying `dominance.byte_share`
   (0.90) of all capture bytes, if together they span
   `dominance.duration_share` (0.50) of the capture → the capture's class with
   **low** confidence.
6. Otherwise **uncertain** (pretraining only).

A name match that contradicts the capture's class in a single-app capture is
kept but marked low confidence (`prior_mismatch`). **Planned change**
(proposal F32, F42): once `domains.yaml` is keyed by service, the check
compares the matched *service* with the capture's *app* (from `class_map`),
not its class; otherwise every YouTube_Live flow matching a YouTube domain is
either always or never a mismatch.

`domains.yaml` holds `classes.<class>.main`, `classes.<class>.helper` and
`background` glob patterns; the longest match wins. `step5.label_scope`:
`main_only` (default) turns helper matches into Background, `app_all` gives
them the class. **The file ships empty on purpose** — it is to be written from
`reports/step5_sni_dns_discovery.csv` (top names per capture class by flows
and by bytes) and reviewed, not from memory.

Reports: `step5_label_report.csv` (capture-labelled flows → app high / app low
/ background / uncertain, per class), `step5_label_sources.csv`,
`step5_audit_sample.csv` (`audit_per_class` random flows per label with
5-tuple and times; fill `audit_correct` and run `cli audit-score`).

*Why:* per-flow labels from SNI follow the CESNET datasets; label noise in
encrypted traffic is discussed by Anderson & McGrew 2017. SNI / DNS / IP / ASN
are used only to create labels — as features they would be shortcuts and would
break under Encrypted Client Hello.

## Step 6 — features

*Sequence packet*: not a pure ACK, not a keepalive (`step6.skip_pure_ack`).
*Observation window*: all packets of the flow up to and including its N-th
sequence packet (`n_packets`, 64), or the whole flow if shorter. X, B, H and S
use only the window. P uses only flows that started strictly earlier.

| Tensor | Shape | Content |
|---|---|---|
| `X`, `X_mask` | N × 15 | per sequence packet: `min(payload,1460)/1460`; direction ±1; `log1p(gap ms)/10`; first-packet flag; SYN, FIN, RST, PSH; `is_retx`; `is_ooo`; `proto_class` one-hot (5) |
| `B`, `B_mask` | K × 4 | first K (`n_bursts`, 16) bursts — runs of same-direction data packets with gaps under `burst_gap_ms` (50): `dir·log1p(bytes)`, `log1p(packets)`, `log1p(duration ms)`, `log1p(gap to next burst ms)` |
| `H` | 26 | per direction: share of sequence packets per size bin (`size_bins`) and share of same-direction gaps per IAT bin (`iat_bins_ms`) |
| `S` | 20 | window summary: log bytes and packets per direction, up-byte ratio, log duration, log packets/s, SYN/FIN/RST counts, pure-ACK share, retransmission share, log mean/std IAT per direction, mean/std payload per direction |
| `P`, `P_valid` | 5 | for the flow's client over `[start − W, start)`, W = `context_window_s` (60): log distinct server IPs, server ports, client ports, log new flows/s, UDP share. `P_valid = 0` when the capture has less than W of history before the flow |

`feature_schema.json` lists every feature with index, unit, formula and source
columns. `handshake_rtt: true` adds a flow-level handshake RTT and its
validity flag to S (22 values); there is no per-packet RTT. With
`skip_pure_ack: false` pure ACKs enter the sequence and X gains an
`is_pure_ack` column.

Values are stored after these fixed transforms and before standardisation
(Step 7). Two deliberate choices beyond the original brief: burst bytes and
packet counts are stored in log form (their raw range spans several orders of
magnitude), and the last burst's gap-to-next is 0 because the next burst lies
outside the window.

Never features: IP addresses, ports, SNI, DNS names, ASN, TTL, `capture_id`,
`source`, `flow_id`. Two tests enforce it: the schema may not read identifier
columns (P may only *count* them), and rewriting addresses, client ports, TTL,
file name and source of a capture must leave every feature bit-identical.

*Why:* packet length / direction / timing sequences — FS-Net, Deep
Fingerprinting, Tik-Tok, CESNET; bursts — netFound, ET-BERT, and the video
chunk analyses of Mazhar & Shafiq 2018 and Bronzino et al. 2020; histograms —
FlowLens, CESNET PHISTS, FlowPic; host context — FlowXpert's four source-host
features, restricted here to the past so the feature exists at decision time
and cannot identify a capture.

## Step 7 — splits, pools, normalisers

* **Split by capture**: `StratifiedGroupKFold` on `capture_class` (and on
  class × source when every stratum is large enough), ≈ 60 / 15 / 25 %
  (`step7.split`), one split per seed. If a class would be missing from a
  split, a per-class allocator is used instead (≥ 1 train; test if ≥ 2
  captures; val if ≥ 3).
* **Leave-one-source-out** assignments for classes present in ≥ 2 sources
  (`splits.json → loso`).
* **Planned change** (proposal F19, F26, F30): the single 60 / 15 / 25 split
  per seed is to be replaced by repeated grouped k-fold over captures, with the
  group being the *site* for web captures and the *game* for cloud gaming
  (files repeat them), and the `finetune_10/25/50` fractions by per-class
  capture budgets (k = 1 / 2 / 4 / all). Not implemented yet.
* **Pools** (`pools/<seed>/`):

  | Pool | Flows |
  |---|---|
  | `pretrain` | train captures, any label group, `n_data_pkts ≥ pretrain_min_pkts` (8) |
  | `finetune` | train captures: app flows of `finetune_min_confidence` (high) + Background |
  | `val`, `test` | val / test captures: app flows of `eval_min_confidence` (high) + Background |
  | `test_uncertain` | test captures: uncertain flows |
  | `finetune_10/25/50` | nested subsets of `finetune` by capture (`label_fractions`) |

* **Samplers** (`netjepa/datasets/v2.py`): pretraining balances (app vs other) ×
  length bucket (`length_buckets`); fine-tuning is class-balanced.
* **Normalisers**: per-feature mean / std fitted on the `finetune` pool only
  (`scalers.json`); X standardises size and IAT only, on real slots.
* `dataset_stats.md`: captures per source and class, the label-cleaning table,
  flows per label × pool and per class × split × source.

*Why:* Arp et al. 2022 on data snooping and sampling bias. TrafficScope and
FlowXpert split flows at random; splitting by capture is stricter.

### Model adapter

`netjepa/adapters/v2.py` wraps the unchanged Net-JEPA model (`netjepa.model.NetJEPA`): packet input 15-d with
`X_mask` as padding mask; context = `concat(S, H, P, P_valid)` plus a burst
embedding (`adapter.burst_encoder`: `none | mlp | transformer`).
`scripts/train_v2.py` runs the three phases on v2 pools and reports val and
test. Masking is still applied after fusion and the DBSCAN term is left out
(it never activated in v1 training); the dataset exposes raw X and masks so input-level
masking can be added later without touching the data code.

## Step 8 — validation checks

`python -m netjepa_prep.v2.cli check <name> --run-dir <run>`.
All checks use a tabular classifier on flattened features
(`step8.classifier`: XGBoost if installed, else scikit-learn).

| Check | What it does | Warning sign |
|---|---|---|
| `source_probe` | predict `source` with whole captures held out; overall, per shared class, per feature group | balanced accuracy near 1 |
| `capture_probe` | predict `capture_id` within a class from P and S | far above chance |
| `ablation` | drop each of X, B, H, S, P; each alone; `concat(S,H,P)` baseline | one group carries the accuracy |
| `accuracy_vs_n` | redo Steps 6–7 for N in `step8.n_values` | flat beyond the handshake |
| `sensitivity` | idle timeout (Steps 4–7), burst gap, context window (Steps 6–7) | results swing with the setting |
| `robustness` | drop / duplicate / delay data packets of the test captures, redo Steps 3–6 | sharp drop |
| `mixed_capture` | merge pairs of test captures of different classes in time, redo Steps 3–6. **Known limitation:** client addresses are not rewritten, so P only mixes when both captures share a client address; fix planned (proposal §4.11, stage R3) | large drop that disappears without P |

The label audit is the Step 5 audit sample. `cli crosscheck --capture-id <id>`
compares packet counts, payload bytes and retransmission / out-of-order counts
with tshark, and flow counts with NFStream, when those tools are installed.

---

## What was verified, and what was not

Verified by `make test` on Scapy-built captures: TLS flow with
SNI; SNI across two TCP segments; retransmission and out-of-order flags; pure
ACKs; keepalive; 20,000-byte offload → 14 virtual packets; QUIC long header and
decrypted Initial SNI (plus RFC 9001 key vectors and an out-of-order two-packet
ClientHello); GTP-U with and without optional fields; VLAN; raw-IP link type;
pcapng; RST then 5-tuple reuse; idle split; active-timeout continuation;
`first_pkt` and `port` direction rules; DNS-based label and its time ordering;
mDNS background; exact duplicate; label scope; dominance fallback; a
hand-computed 3-packet flow; past-only host context; identifier invariance;
capture-level splits, pools and scalers; every Step 8 check; the CLI with
parallel workers; and that `netjepa_prep` imports neither `netjepa` nor torch
(`tests/test_package_boundary.py`).

Not verified:

* **Nothing has been run on the real captures.**
* The `tshark` extractor backend, the `capinfos` path, the tshark / NFStream
  cross-check and the MaxMind ASN lookup — written against the tools'
  documented interfaces, never executed.
* Performance on multi-gigabyte captures. Steps 3, 4 and 6 hold one capture's
  packet table in memory per worker.
* `tests/netjepa/test_datasets_v2.py` needs PyTorch; the same assertions
  and a full `train_v2` run were executed once by hand on synthetic data.

## What is left to do

1. **5G source.** Only Wireshark packet-list CSVs exist locally, and their
   TLS / QUIC rows carry no ports, so they cannot go through v2. With the
   default config they are inventoried with `pcap_available = false` and
   skipped. Without them v2 has no live-streaming or online-gaming class.
   **The raw pcaps exist** on IEEE DataPort (`raw_pcap.zip`, 432 GB, login
   required): download them and point `sources.fiveg` at them (proposal F1).
   Note that live streaming and online gaming come only from this source, so
   class and source cannot be separated for them without further captures.
2. **Run Steps 1–4**, then read `step2_parse.csv` (tunnelled %, drops),
   `step3_cleaning_by_source.csv` and `step4_flow_audit.csv`.
   Also report **captures per class × source × split** (proposal F19). Counted
   on disk so far (proposal F26): VLC 40 files (web 14, spotify 6, teams 6,
   netflix 4, prime 4, roblox 3, youtube 3) of the **58 listed on Zenodo**, so
   re-download the full record first and verify its checksums (proposal
   F38); CG 5; and in the local 5G CSV
   tree only **one** capture each of Netflix, YouTube, Roblox and Google_Meet
   and two of MS_Teams and AfreecaTV. Recount on the raw pcaps; the split
   protocol, repeats and label budgets are fixed from that table. The local
   5G tree has no Prime Video folder (proposal F18); confirm on the raw pcaps.
   The DataPort page says the 5G set was captured with PCAPdroid; check the
   pcaps' link type, client address, handshake timing and retransmissions to
   learn whether it was VPN mode. If so, they get fidelity profile A′
   (proposal F28, F39).
3. **OS shortcut in VLC** (proposal F27): YouTube was captured only on
   Linux and Roblox only on Windows. The OS (from the file name) goes into the
   manifest as a capture condition and the Step 8 probe is reported for these
   classes.
4. **Write `domains.yaml`** from `step5_sni_dns_discovery.csv`, choose
   `label_scope`, re-run Steps 5 and 7, hand-check `step5_audit_sample.csv`.
   For the two-level taxonomy it is to be keyed by **service** (app ID), with
   the category taken from the capture's class: live and on-demand YouTube use
   the same domains, so names cannot tell the category (proposal F32). Today
   the file is keyed by class; this changes with the taxonomy (stage S4).
5. **Fill the source documentation fields** (`device`, `capture_point`,
   `tunnelled`, `mixed_apps`) from the datasets' own documentation, and check
   whether any source ships per-flow labels (none is used at present).
6. **Duplicate flow sequences across splits** (proposal F4): Step 3 removes
   duplicate packets only. Identical packet sequences (size, direction,
   quantised gaps) occurring in more than one split must be counted and
   removed before results are reported; not implemented yet.
7. **Input-level masking** (proposal F2): `train_v2` still masks after fusion,
   while S / H / B cover the whole window, so the JEPA predictor may see
   summaries of the masked packets. Fix before reporting any JEPA result. Preferred
   fix: leave S / H / B out of the packet-level JEPA and add them from
   fine-tuning on (proposal F21).
8. **Context sets in Step 6** (proposal §4.11): Background-by-rule flows
   (DNS etc.) are excluded from context tokens by default, because DNS query
   sizes follow name length (proposal F24).
9. **Mixed captures need packet provenance** (proposal F34): the merged
   Step 2 table must carry `orig_capture_id` / `orig_flow_id` through Steps
   3–4 so each merged flow takes its original label; Step 5 is not re-run on
   mixtures.
10. **New captures with PCAPdroid:** before collecting, check on one capture
   whether its VPN mode records wire-level packets (handshake time, any
   retransmissions, segment sizes); if not, use root mode or capture at the
   access point (proposal F28).
11. **Run Steps 6–8 and train** (`make train`). A v1-vs-v2 comparison can be
   run against the `main` branch with the same captures and `--label-mode capture`.
12. Optional installs: tshark / capinfos, NFStream, GeoLite2-ASN.

Decisions taken by default that you may want to change:

* `label_scope: main_only`.
* `eval_min_confidence: high` — low-confidence (dominance, prior-mismatch) app
  flows are excluded from val / test. If `domains.yaml` covers little, this
  leaves few evaluable flows; `low` includes them. It also biases the test set
  towards flows that had a name (SNI / DNS). Claims about unnamed flows need a
  test set labelled on the device (proposal F7).
* The dominance rule's reading of "together carry ≥ 90 % of bytes and last
  ≥ 50 % of the capture" (see Step 5).
* Histograms and bursts are computed on sequence packets (pure ACKs excluded),
  to match X.
* Later IP fragments are left out of flows.

## References

As in the task brief; venue and year should be re-checked before quoting.
TrafficScope (Zhao et al., KDD 2025); FlowXpert (Zha et al., arXiv
2509.20861); CESNET-QUIC22 / CESNET-TLS22 (Luxemburk et al.); Rosetta (Xie et
al., USENIX Security 2023); Deep Packet (Lotfollahi et al., Soft Computing
2020); Engelen, Rimmer, Joosen (2021); Arp et al. (USENIX Security 2022);
Jacobs et al. (CCS 2022); Anderson & McGrew (KDD 2017); FS-Net (Liu et al.,
INFOCOM 2019); Deep Fingerprinting (Sirinam et al., CCS 2018); Tik-Tok (Rahman
et al., PETS 2020); netFound (Guthula et al., 2023); ET-BERT (Lin et al., WWW
2022); FlowLens (Barradas et al., NDSS 2021); FlowPic (Shapira & Shavitt);
Mazhar & Shafiq (INFOCOM 2018); Bronzino et al. (SIGMETRICS 2020); Bernaille
et al. (CCR 2006); Horowicz, Shapira, Shavitt (IEEE TNSM 2024); RFC 9001 and
RFC 9369 (QUIC Initial protection).
