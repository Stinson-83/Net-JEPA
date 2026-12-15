# Stage 0b, round 2 (2026-12-15)

The reviewer's six decisions after Stage 0, carried out on the full VLC record: 58/58 files,
every checksum verified. Raw outputs, each headed by its command and commit:
- `docs/stage0/round2_before_quantum/`: commit `071ac76f`, Step 3 quantum off.
- `docs/stage0/round2/`: commit `8dcef268`, quantum 1 µs, the final run.
Every number is in `docs/results_log.md` (S0b2.*).

## 1. Link layer: sizes are IP total length for every source
Step 6 now takes `ip_len` (`size_basis: ip_total_length`, recorded in the Step 1 manifest).
Ethernet padding and link headers never reach features.

The probes run on the shared classes (metaverse, video conferencing, video on demand), VLC vs 5G
(v1, re-segmented). Setup: StratifiedGroupKFold(3) by capture, seeds 0, 1, 2; HistGradientBoosting
random_state 0. The 5G pcaps are not available, so 5G sizes are the v1 IP lengths after
re-segmentation.

| | source probe bal-acc | min-size probe (`s_min`) bal-acc |
|---|---|---|
| before (v1 VLC vs v1 5G, 39 captures) | 0.998 ± 0.001 | 0.978 ± 0.020 |
| after (v2 VLC at IP length, 38 VLC + 19 5G captures) | **0.994 ± 0.005** | **0.736 ± 0.111** |

The single-feature give-away (the 40 B vs 60 B minimum size) mostly goes away. **The source probe
does not:** it stays at 0.99 with the link layer fixed. The acceptance test still fails, so 5G stays
exploratory and in separate tables (rule 5) until the probe can be re-run on raw 5G pcaps (DataPort).

**5G note (added in round 3):**
- **Re-segmentation is a new artefact.** It splits a PCAPdroid super-segment into MSS pieces that
  share one timestamp. That is why the 5G share of flows with a zero gap goes from 0.000 (v1) to
  0.229 after re-segmentation: the zero gaps were made by the fix, not observed.
- **A high source probe is expected regardless of fidelity.** Desktop VLC (Linux / Windows
  browsers and apps on wired Ethernet / PPPoE) and Android 5G (mobile apps over a cellular link)
  differ in OS stacks, app builds and access network. So even a perfect fidelity fix would leave
  the source probe well above chance, and the probe alone cannot be the acceptance test for 5G.
  A fair test needs the same apps on both sides, or raw pcaps to compare at the packet level.

## 2. Timestamp resolution
Native resolutions:
- VLC Linux captures: 1 µs.
- VLC Windows captures: 1 ns.
- 5G (v1): 1 µs.
- CG (v1): 1 µs.

The coarsest is **1 µs**. Step 3 now floors every timestamp, for every source, to `ts_quantum_s =
1.0e-6` after dedup. The grid is aligned to whole seconds, with a quarter-tick tolerance so that
float error in epoch seconds cannot move a µs-native time to a neighbouring tick. A first version
without the tolerance failed the handshake guard by 1 µs; the code was fixed and the guard was not
touched.

The quantum was chosen from the probes only:
- **Rule v2 (used):** the smallest q whose zero-gap rule is within 0.10 of chance; otherwise the q
  with the lowest source probe.
- **Rule v1 (as first written):** the smallest q with bal-acc ≤ 0.60. It would pick 1e-4.
- **Disclosure:** rule v1 was amended to v2 after a dry run on 30 files and before the full-data
  run. v1 counts an inverted, still-informative rule (bal-acc 0.30) as passing. Both choices are
  printed in `0b_probes.txt`.

| quantum | source probe | zero-gap rule bal-acc | flows with a zero gap (5G / VLC) |
|---|---|---|---|
| before (v1 VLC vs v1 5G) | 0.998 | 0.961 | 0.000 / 0.922 |
| 1e-6 (chosen) | 0.994 | 0.592 | 0.229 / 0.412 |
| 1e-5 | 0.994 | 0.619 | 0.232 / 0.470 |
| 1e-4 | 0.994 | 0.563 | 0.360 / 0.485 |
| 1e-3 | 0.994 | 0.298 | 0.899 / 0.495 |
| 1e-2 | 0.994 | 0.307 | 0.978 / 0.593 |

The source probe is flat across quanta: timestamp batching is not what separates the sources.

On the full set, the rule "any zero gap → VLC" (v2 VLC with exact duplicates removed, vs 5G)
scores:
- before (quantum off): bal-acc 0.677;
- after (1 µs): 0.689.

Within VLC, Linux captures (µs) still show far more same-size zero-gap pairs than Windows captures
(ns, now floored to µs). This is a capture-OS difference inside one source; see `0b_doubling.txt`.

## 3. Labels (`domains.draft.yaml`, still a draft)
What changed:
- Teams media and Roblox game servers are now labelled by server address. The ranges are in
  `address_ranges.draft.yaml`:
  - Microsoft 365 endpoints, id 11, version 2026113000;
  - RIPEstat AS22697 prefixes, 2026-12-01 to 2026-12-15.
- Names shared by several apps are on an `uncertain:` list.
- Another app's name or range inside a single-app capture → uncertain (`step5.prior_mismatch`).
- The dominance fallback is off, because it labels by flow time spans relative to the host's other
  traffic.
- `youtube_windows_25m_02` is tagged `eval_tag=real_mixed` and labelled per flow by its own SNI
  only.
- Uncertain flows are excluded from fine-tuning.

Share of each app's bytes after round 2 (single-app captures, `0d_label_outcomes.txt`):

| app | own class | background | uncertain (unnamed) | uncertain (shared / mismatch / other) |
|---|---|---|---|---|
| netflix | 0.572 | 0.033 | 0.395 | 0.000 |
| prime | 0.472 | 0.001 | 0.423 | 0.104 |
| roblox | 0.292 (all ip_range) | 0.372 | 0.336 | 0.000 |
| spotify | 0.423 | 0.098 | 0.478 | 0.001 |
| teams | 0.775 (all ip_range) | 0.023 | 0.199 | 0.003 |
| web | 0.179 | 0.009 | 0.649 | 0.163 |
| youtube | 0.751 | 0.005 | 0.243 | 0.001 |

The remaining ambiguities are listed in the report to the reviewer and in the table at the end of
this file.

## 4. Rule-1 violations
The following are removed from features and dataset items:
- the handshake first gap: handshake packets keep size and direction, and their times collapse
  onto the first data packet;
- `is_retx` and `is_ooo`;
- `retx_share`;
- `P_valid`.

Augmentation no longer moves packets: a dropped packet becomes invisible, and its gap is carried
into the next kept packet. Each DataLoader worker reseeds from `torch.initial_seed()`.

Guards: **10 passed, 2 failed.** The two failures are `test_mask_leak` and `test_mask_terminates`;
both need the Stage 1 masking code (`sample_masks` and the FlowJEPA model), which does not exist
yet. Main suites: 67 passed.

## 5. Folds refrozen once (version 2)
Command: `scripts/stage0/make_folds_v2.py`, at commit `8dcef268`.
- Units with fewer than 3 groups go only to the LOGO table and are excluded from primary macro-F1.
  There are 8 such units, 26 captures, all 5G: AfreecaTV, Battleground, Google_Meet, MS_Teams,
  Netflix, Roblox, Teamfight_Tactics, YouTube.
- Every remaining unit (14) has at least one training group in every fold. Seed 0 met this on the
  first try.
- The v1 files are kept under `data/folds/superseded/v1/`.
- folds.json v2 sha256: `9f38a3490e14c360ec7cf892a1e63426a824e4be90eac9a0415ab7af2d021e14`.
- logo_small_units.json sha256: `0f949d764fcf9eaff721d505497f5dd1fd6ff1b0066c58613f88a2c655daedc6`.

The full fold and unit tables are in `round2/folds_v2.txt`.

## 6. Power (`round2/power.txt`)
- **Network level:** unchanged, since every VLC and CG unit has ≥3 groups. 63 captures, 53
  groups, n_eff 34.7, so the MDE is 4.8 points (α .05) and 5.5 points (Holm worst case) at
  per-group SD .10.
- **5G:** 40 captures (was 66), n_eff 26.2 (was 25.5), MDE 6.3 points in the Holm worst case
  (was 6.4).

## Remaining label ambiguities
| # | issue | evidence | needs |
|---|---|---|---|
| A1 | The DNS join decides a flow's name from a DNS answer seen shortly before it on the same host (TTL window). Is that "timing relative to other flows"? | 75% of YouTube's own-class bytes and 45% of Spotify's come from DNS | decision: keep the DNS join, or SNI only |
| A2 | Roblox helpers (`*.rbxcdn.com`, `*.roblox.com`) go to background under main_only | 37% of Roblox bytes are background | decision: Roblox class or background |
| A3 | The ranges are from Dec 2026 and the captures from 2024 | Teams range hits inside Spotify, Roblox and Prime captures (mostly 0-byte flows, now uncertain) | accept, or find an archived 2024 list |
| A4 | Teams UDP flows to port 50034 outside the published media ranges | 9% + 5.5% of Teams bytes, `teams_windows_20m_02` | decision: peer-to-peer media as Teams? |
| A5 | Large unnamed UDP/443 (QUIC) flows: no SNI parsed (likely a ClientHello split across packets or ECH) | web amazon 19% and 10% of web bytes; youtube_windows_20m_01 10% + 10% | parser work (Step 2), not a label rule |
| A6 | Real-mixed capture: SNI-only labels leave most of it uncertain | `youtube_windows_25m_02`: 125 MB of 191 MB uncertain, 1 googlevideo flow labelled | accept, or allow the flow's own DNS |
| A7 | `youtube_windows_20m_01` behaves like 25m_02 (78% of frames share the previous timestamp; big unnamed QUIC flows) | `0b_doubling.txt` | decision: tag as real-mixed too? |
| A8 | `www.amazon.com` and `*.wikipedia.org` match no flow | `0d_rule_counts.txt` | check the site captures by hand |
| A9 | Web is 65% unnamed | `0d_label_outcomes.txt` | more web rules, or accept a smaller labelled set |
