# Stage 0 — summary (data only, no model training)

All numbers below were re-run at commit `dd766cbe`. Raw outputs, each headed by its command, are in
`docs/stage0/outputs/`; every number is also in `docs/results_log.md`. Detail is in `details.md`.
Environment: `.venv` (Python 3.9.6), run with `PYTHONPATH=src:scripts/stage0:docs/h2_validation/scripts`.

| Step | Result | Key number | Command (output file) |
|---|---|---|---|
| Guards | 4 pass, 8 fail (expected: the model code they pin does not exist yet / v2 bugs) | split guards pass since 0e | `pytest tests/guards -rA` (`guards.txt`) |
| 0a Fidelity | **FAILED acceptance.** Re-segmenting 5G super-segments at the path MSS does not lower the source probe | source probe acc **0.990 → 0.990** (bal-acc 0.968 → 0.972), 4 shared classes, seeds 0,1,2 | `source_probe.py` (`0a_source_probe.txt`) |
| 0b VLC doubling | **Cause found: the raw pcapng files contain the duplicates.** v1 converter kept them; v2 Step 3 already removes them | 24–54% of frames per capture are byte-identical repeats ≤ 1 ms apart; "any zero gap → VLC" bal-acc **0.950 → 0.667** | `vlc_doubling.py` (`0b_vlc_doubling.txt`) |
| 0c Recount | 129 captures, 103 groups (VLC 58 = full record, 5G 66, CG 5); v1 used only 40 of the 58 VLC files | table in `details.md` | `recount.py` (`0c_recount.txt`) |
| 0d Labels | Draft written (`src/netjepa_prep/configs/domains.draft.yaml`), **not final**; rules cover 34–96% of named flows per app | Teams: 0.2% of bytes named; Roblox 31% | `discover_by_app.py`, `draft_rule_counts.py` |
| 0e Folds | Frozen: `data/folds/folds.json` sha256 `cfd70383…a97d1`, seed 0; LOGO table for 8 small units | 10 units absent from ≥1 test fold | `make_folds.py` |
| 0f Power | MDE (80% power, per-group SD 0.10, Holm worst case α=.0167): **5.5 pts** network-level, **6.4 pts** 5G | Nadeau–Bengio on the frozen k=3, r=1 split: MDE 9.8 pts at fold SD .02 | `power.py` (`0f_power.txt`) |
| 0g New sources | Samples read for 2 of 7 (Purdue VCA, CESNET-QUIC22); 5 blocked (list below) | Purdue max frame 1490 B; QUIC22 max 1472 B | `ingest_stubs.py` (`0g_ingest.txt`) |

**Partial data:** 0b and 0d used the 30 VLC files downloaded so far. The other 28 (mostly large
YouTube, Netflix, Roblox and Teams files) are still downloading from Zenodo. 0b and 0d need a
re-run when the download finishes. 0c and 0e already cover all 58.

## What looked wrong in the plan / validation (with evidence)
1. **The 5G fingerprint is not mainly super-segments.** After re-segmentation, `s_min` alone (the
   smallest packet in a flow) still separates the sources at bal-acc 0.88. Pure ACKs are 40 B in 5G
   (raw IP) and 60 B in VLC (padded Ethernet). In the exploratory variants, removing the link layer
   and header-only packets still leaves the probe at 0.986. These v1 sequences can't show what v2
   features would give; that needs the 5G raw pcaps.
2. **The VLC "doubling" is in the raw files, not the extractor.** Copies are byte-identical (same IP
   ID, TTL and checksum), so this is not a re-transmission. It looks like a mirrored or bridged
   capture. The plan said to dedup only if the raw files really contain duplicates; they do.
3. **A second timing fingerprint remains after dedup: timestamp batching.** In the 24 captures with
   µs timestamps, distinct packets (IP ID +1) share a timestamp. 14–83% of distinct frames share the
   previous frame's timestamp. In the 6 captures with ns timestamps the rate is 0.1–18%. 5G flows have
   no zero gaps at all. This is why the zero-gap rule still scores 0.667.
4. **The CG (Xbox) captures also have super-segments**, up to 10022 B in Ethernet frames. That is
   host offload, not VPN mode; Step 3's existing split handles it.
5. **Single-app captures are not single-app.** The YouTube Windows capture carries Spotify, Xbox and
   Game Pass flows, and every VLC app capture contains browser, OS telemetry and update traffic.

## Open decisions for you
1. **Fidelity: the fix fails acceptance.** Per rule 5, 5G stays in separate tables. Options:
   (a) get IEEE DataPort access to the 5G raw pcaps and re-test on v2 features;
   (b) drop 5G from primary results and keep it exploratory;
   (c) keep the re-segmentation as is. It is harmless for Ethernet sources and is needed for any VPN-mode source.
2. **Timestamp batching:** accept it, or coarsen gaps (e.g. treat gaps under 10 µs as 0 for every
   source). Coarsening would be a new preprocessing rule and needs your approval.
3. **Labels (all ambiguous):**
   - Teams and Roblox media flows carry no server name. They need a non-name rule (Step 5
     dominance, ASN, or the RTP/STUN port range).
   - `*.spotify.com` also appears in Netflix and YouTube captures.
   - `m.media-amazon.com` appears in both Prime and web captures.
   - Ad domains inside web pages: helper or background?
   - `*.wikipedia.org` matched no flow, so the Wikipedia captures need a check.
   - Web rules cover only 34% of named web flows.
4. **Folds (frozen; changing them needs your explicit OK):**
   - 5G Battleground and Teamfight Tactics are grouped by game (rule 2), so `online_gaming` has
     only 2 groups.
   - Both AfreecaTV captures landed in the same test fold.
   - VLC Prime appears in only 2 of the 3 test folds.
5. **Sources:**
   - Keep CESNET-QUIC22 for pretraining and drift only.
   - Purdue VCA: one VCA per lab capture. Useful as an extra video-conferencing evaluation, but its
     host context is trivial.
   - The blocked sources need you:
     - Polito RTC and MIRAGE need registration forms.
     - LORIA's TLS certificate has expired.
     - ITC-Net-MingledApp needs a manual browser download (bot challenge) and a RAR extractor.
     - UTMobileNet21 needs a manual download.
     - The 5G raw pcaps need an IEEE DataPort login.

## Proposed pre-registered primary comparisons (for approval)
All three use macro-F1 on the network-level table (VLC + CG), the frozen folds, and a paired
bootstrap over test groups (10 000 resamples). Holm correction is applied across P1–P3. A null result
gets a TOST equivalence test with a ±5-pt margin; 5 pts is about the MDE, so a smaller margin would
be underpowered.

- **P1 — host context helps:** Net-JEPA (flow + host context) vs the same model with the context
  branch removed, both linear-probed.
- **P2 — beats the honest baseline:** Net-JEPA (linear probe) vs GBDT on per-flow stats without host
  features (the validation's strongest honest baseline).
- **P3 — pretraining helps:** Net-JEPA pretrain + fine-tune vs the same architecture trained
  supervised from scratch on the same labels.

Everything else, including 5G tables, label-efficiency curves and transfer, is exploratory.
Source and capture probes are reported for every row (rule 3) but are diagnostics, not tests.

Stage 1 has not been started.
