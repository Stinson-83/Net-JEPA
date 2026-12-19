# 6. Limitations (draft)

- **One primary source.** The primary table is VLC through one pipeline. CG and 5G exist only as
  per-flow rows (no pcaps); 5G fails the source-probe acceptance test (§1) and stays exploratory;
  Purdue is a second source but a different task (§3).
- **Three classes after the label floor.** Roblox and Spotify fall under 30 labelled training flows
  in some fold [S1L.5]. Video conferencing is Teams only, with 46 / 60 / 55 labelled training flows
  per fold [S1L.5]; video on demand is dominated by Netflix (921 / 434 / 954) [S1L.5].
- **Purdue is at ceiling.** Within-Purdue scores are 0.959–0.997 [S4.2], so its high power [S4.3]
  cannot separate methods by much; its captures hold one VCA each, so its context check is trivial
  [S4.6].
- **No real mixed traffic with flow labels.** Host context is studied on synthetic mixtures only;
  the real mixed capture in the data could only be labelled from each flow's own server name, which
  left most of its bytes uncertain (no log number).
- **Power.** Measured per-group difference SDs put the MDE at 8–10 points or more [S1.8], [S1.17],
  [S3.8]; the validation-only exploratory pools are too small to rank anything [S4.7]–[S4.9].
- **Transfer test is narrow.** One fold (fold 0) per source, 46 VLC VC training flows [S1L.5],
  and negatives that differ in kind between the sources (§5); the VLC → Purdue source probe is not
  informative because of a class-imbalance flaw [S5.6].
- **Approximations.** CESNET-QUIC22 sizes are payload + 28 bytes, an approximation of IP length
  [S4.9]; Purdue has no TCP flags or payload, so cross-source models run with those fields masked
  for both sources.
- **Hardware.** Neural models were trained on a shared GPU server; results are not bit-identical to
  a CPU run.
