# 1. Shortcut catalogue (draft)

A shortcut here is any property of the capture process or the feature pipeline that separates
sources or captures and correlates with the label. We measure each with a probe: a classifier
trained to predict the source (or the capture) from the same representation the model sees, with
capture-grouped cross-validation. A probe near chance means the representation does not carry the
artefact; a probe near 1 means a model can score by recognising where a flow came from.

| # | Shortcut | Probe before | Fix | Probe after | Log |
|---|---|---|---|---|---|
| 1 | **VPN-mode capture (5G, PCAPdroid)**: the VPN interface re-segments and re-times traffic | source probe VLC vs 5G, balanced accuracy 0.968 | re-segmentation to network-level packets (acceptance test) | 0.972 — **test failed** | [S0a.1], [S0a.2] |
| 2 | **Ethernet padding / link-layer sizes**: minimum frame sizes differ between capture setups | min-size probe (`s_min`) 0.978 | sizes as IP total length | 0.736 | [S0b2.2] |
| 3 | **VLC doubling**: byte-identical repeated packets in the VLC captures | share of repeats 0.24–0.54 per capture; rule "any zero gap → VLC" 0.950 | exact duplicates removed | rule 0.667 | [S0b.1], [S0b.2], [S0b.3] |
| 4 | **Timestamp batching**: capture timestamps quantised or batched differently per source | zero-gap rule 0.961 | one timestamp quantum (1 µs, chosen by the probe rule, not by accuracy) | 0.592 at 1 µs; VLC vs 5G zero-gap rule 0.677 → 0.689 | [S0b2.3], [S0b2.4], [S0b2.5] |
| 5 | **Host-statistic fingerprint (P)**: per-host statistics identify the capture | capture probe on stats 0.454 (chance 0.167) | P dropped as an input | with P: 0.537; GBDT loses 5.6 points with P | [S2.6], [S2.7] |

**Notes.**
- Shortcut 1 is not fixed: after the link-layer fix the source probe on the combined data is still
  0.994 [S0b2.1], and 0.978 / 0.932 on statistics / raw sequences in Stage 1 [S1.11]. 5G is therefore
  kept in separate, exploratory tables throughout (its GBDT macro-F1 of 0.944 [S1.10] is not
  comparable). Re-segmentation also gives split pieces identical timestamps, a new artefact of the
  fix itself (described in `docs/stage0/0b_round2.md`; the log holds no number for it). A high source
  probe between desktop VLC and Android 5G is expected whatever the capture fidelity, since device
  and OS differ.
- After all fixes the capture probe stays well above chance for every representation, including
  learned ones: 0.464 / 0.381 for statistics / raw sequences [S1.7], 0.398 for the Net-JEPA
  embedding [S3.5]. Capture identity is never fully removed; capture-grouped folds (§2) are what keep
  it from inflating scores.
- Pipeline fixes that removed rule-1 inputs (handshake timing, retransmission and reordering flags,
  time since capture start) are described in §2; the log holds no probe number for them.
