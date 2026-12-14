# Stage 0 — details

Commit for all numbers: `dd766cbe`. The outputs in `outputs/` each start with the exact command.

## Guard tests (Step 2)
`PYTHONPATH=src .venv/bin/python -m pytest tests/guards -q -rA`. Results: 4 pass, 8 fail.
Before freezing, the guards were checked against throwaway reference implementations, so they pass
correct code and fail the known bugs (see `tests/guards/README.md`).

| Test | Status | Why |
|---|---|---|
| no_identifiers: rewrite IPs/ports/TTL/file name | PASS | — |
| no_identifiers: handshake timing invariance | FAIL | Step 6 X's first gap is the handshake gap (rule-1 violation) |
| no_identifiers: schema | FAIL | X has `is_retx`, `is_ooo`; S has `retx_share` |
| no_identifiers: dataset items | FAIL | items carry `P_valid` |
| split_disjoint (3 tests) | PASS | since the folds were frozen in 0e (failed before) |
| mask_leak | FAIL | `netjepa.model.flow_jepa` does not exist yet |
| mask_terminates | FAIL | `sample_masks` does not exist yet |
| view_alignment (2 tests) | FAIL | `degrade()` packs surviving packets to the front |
| worker_rng | FAIL | every worker copies one `RandomState(seed)` |

## 0a Fidelity
**Change:** `step3.max_mss_v4/v6` (1460/1440) caps the effective MSS whatever the SYN announced
(commit `a1f988c5`, with tests). PCAPdroid announces MSS 9960, so its ~10 kB super-segments were
never split before. The pieces keep the original timestamp. Captures that announce ≤ 1460 are
unchanged.

**Measurement:** the 5G raw pcaps are login-gated, so the same rule was applied to the v1 derived
sequences (`scripts/stage0/v1_seq.py`). This is how size is defined in each v1 source (measured):

| Source | Size measured as | Evidence |
|---|---|---|
| 5G | L3 length | min 40, mode 1500, max 10000 |
| VLC | Ethernet frame | min 60 (padded), max 1506 (PPPoE MTU 1492 + 14) |
| CG | Ethernet frame | min 54, max 10022 |

**Source probe:** GBDT on the validation's per-flow stats, StratifiedGroupKFold(3) by capture,
seeds 0, 1, 2, on the 4 shared classes (15 250 flows, 63 captures).

| Variant | Acc | Bal-acc | Acc w/o timing features | Zero-gap rule, bal-acc |
|---|---|---|---|---|
| v1 as derived | 0.990±0.016 | 0.968±0.049 | 0.969±0.019 | 0.961 |
| **fix: re-segmented** | **0.990±0.014** | 0.972±0.039 | 0.980±0.009 | 0.844 |
| exploratory: + sizes at L3 | 0.992±0.009 | 0.970±0.024 | 0.984±0.010 | 0.844 |
| exploratory: + header-only packets dropped | 0.986±0.019 | 0.972±0.021 | 0.970±0.027 | 0.683 |

The acceptance test was "drops substantially from 0.99". It **did not drop**. The fix was not tuned.
The "L3>1500 share" column in the raw output counts frame sizes, so it is meaningful only for 5G and
the L3 variants.

**Top single features after the fix**, bal-acc by `probe_features.py`, seed 0:

| Feature | Bal-acc |
|---|---|
| `s_min` | 0.880 |
| `ss2` | 0.831 |
| `s_max` | 0.808 |
| `ss1` | 0.802 |
| `s_q25` | 0.737 |

## 0b VLC packet doubling
v2 Steps 1–4 were run on the 30 VLC files present (run `s0b_vlc_27f2e0ca`). Per-capture rows are in
`outputs/0b_vlc_doubling.txt`.

**Raw pcapng**
- 24–54% of frames are byte-identical repeats, and ≥ 97.9% of those come within 1 ms.
- Each file has one interface (Ethernet), so the copies are not two-interface captures.
- The copies have identical IP ID and TTL, so they are not re-transmissions.

**v1 sequences**
- In µs-timestamp captures, 98–100% of v1 flows contain a doubled pair (same size, same direction,
  zero gap).
- In the ns-timestamp Windows captures, 39–92% do.

**v2 (Step 3 dedup, window 1 ms)**
- Doubled pairs remain in 14–46% of flows in µs captures, and in 0–0.1% in ns captures.
- These pairs are not copies. In 99% of them the IP ID is +1, so they are consecutive distinct
  packets sharing a batched timestamp.

**The "any zero gap → VLC" rule (5G vs VLC)**

| VLC data | VLC flows with a zero gap | 5G flows with a zero gap | Bal-acc |
|---|---|---|---|
| v1 (as in the validation) | 0.900 | 0.000 | 0.950 |
| v2 (exact duplicates removed) | 0.334 | 0.000 | 0.667 |

Some timestamp resolutions are coarser than the gaps:

| Capture | Distinct frames sharing the previous timestamp |
|---|---|
| web_windows_3m_owin6g (µs) | 73% |
| spotify_windows_30m_01 (ns) | 0% |

**Fix:** none needed in the extractor beyond v2 Step 3. Do not use v1 VLC sequences.

## 0c Capture inventory (`data/folds/captures.csv`)

| Class | Source | App | Captures | Groups | In v1 |
|---|---|---|---|---|---|
| audio_streaming | VLC | spotify | 6 | 6 | 6 |
| cloud_gaming | 5G | GeForce_Now | 9 | 9 | 9 |
| cloud_gaming | 5G | KT_GameBox | 10 | 10 | 10 |
| cloud_gaming | CG | Xbox_Cloud | 5 | 3 (by game) | 5 |
| live_streaming | 5G | AfreecaTV / Naver_NOW / YouTube_Live | 2 / 4 / 4 | 2 / 4 / 4 | all |
| metaverse | 5G | Roblox / Zepeto | 1 / 10 | 1 / 10 | all |
| metaverse | VLC | roblox | 6 | 6 | 3 |
| online_gaming | 5G | Battleground / Teamfight_Tactics | 9 / 9 | 1 / 1 (by game) | all |
| video_conferencing | 5G | Google_Meet / MS_Teams / Zoom | 1 / 2 / 3 | same | all |
| video_conferencing | VLC | teams | 6 | 6 | 6 |
| video_on_demand | 5G | Netflix / YouTube | 1 / 1 | 1 / 1 | all |
| video_on_demand | VLC | netflix / prime / youtube | 9 / 4 / 13 | same | 4 / 4 / 3 |
| web_browsing | VLC | web | 14 | 6 (by site) | 14 |

The 5G raw pcaps are absent here (login-gated). The 5G rows are the captures present in the v1
derived CSVs.

## 0d Labels
- Step 5's discovery report is per capture class. Step 1 keeps no app name, so
  `discover_by_app.py` re-derives the app from the file name.
- The draft is `src/netjepa_prep/configs/domains.draft.yaml`. It is not referenced by any config.
- Per-rule flow counts and the ambiguous-name list are in `outputs/0d_rule_counts.txt`.

Share of named flows covered by a draft rule:

| App | Coverage |
|---|---|
| netflix | 0.90 |
| prime | 0.52 |
| roblox | 0.96 |
| spotify | 0.88 |
| teams | 0.80 |
| web | 0.34 |
| youtube | 0.81 |

Share of each app's bytes that carry any name:

| App | Bytes named |
|---|---|
| teams | 0.002 |
| prime | 0.41 |
| roblox | 0.31 |
| youtube | 0.89 |

## 0e Folds
- `netjepa_prep.v2.folds.make_folds`: StratifiedGroupKFold(3, shuffle, seed 0) on strata
  `source|app`. Validation = the first of 4 inner group folds on each training side.
- Keys are `<source>:<file stem>`.
- Test sizes per fold: 35 / 43 / 51 captures.
- Units absent from the test side of at least one fold:
  - 5G: AfreecaTV, Battleground, Google_Meet, MS_Teams, Netflix, Roblox, Teamfight_Tactics, YouTube
  - CG: Xbox_Cloud
  - VLC: prime
- `logo_small_units.json`: one entry per group for the 8 units with fewer than 3 groups.

## 0f Power
Analytic, per table: effective n = C² / Σ 1/n_c over test groups per class. The per-group SDs are
assumptions (0.10 / 0.15 / 0.20), as in the validation; Stage 1 baselines will give the empirical SD.
See `outputs/0f_power.txt`.

MDE at 80% power, in points, at α = .05 / Holm worst case:

| Table | Effective n | SD 0.10 | SD 0.15 | SD 0.20 |
|---|---|---|---|---|
| network-level | 34.7 | 4.8 / 5.5 | 7.1 / 8.2 | 9.5 / 11.0 |
| 5G | 25.5 | 5.5 / 6.4 | 8.3 / 9.6 | 11.1 / 12.8 |

A Nadeau–Bengio test on the frozen k=3, r=1 split (df = 2) is much weaker: 9.8 pts at fold SD .02.
Use the bootstrap over test groups.

## 0g New sources (`outputs/0g_ingest.txt`)

| Source | Access | Sample | Format / link | Max size vs MTU | Handshake RTT (proxy) | Host context |
|---|---|---|---|---|---|---|
| LORIA cloud gaming / VR | public, but TLS cert expired (not bypassed) | — | pcap (tar.gz) | — | — | — |
| Purdue VCA (PAM 2026) | public zip 2.6 GB, range-read | 1 Zoom experiment | packet CSV, Ethernet frame sizes, no TCP flags | 1490 ≤ 1514 | first exchange p50 21 ms (n=7) | single lab client, 1 VCA + injected background: trivial |
| Polito RTC | Google Form | — | pcap | — | — | — |
| UTMobileNet21 | manual download (tcbench can't fetch) | — | packet CSV | — | — | — |
| MIRAGE-2019/22 | request form, e-mailed link | — | JSON | — | — | — |
| CESNET-QUIC22 | public Zenodo, range-read (first 8 MB of one day) | 62 392 flows | flow CSV, first 30 packets (PPI) | 1472 ≤ 1500 | first server packet p50 6 ms | partial: SRC_IP present, QUIC only → pretraining / drift only |
| ITC-Net-MingledApp | public Mendeley, Cloudflare challenge on download; RAR | — | pcap in RAR | — | — | — |
