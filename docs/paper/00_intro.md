# 0. Abstract and introduction (draft)

**Abstract (draft).** Metadata-only classifiers of encrypted traffic report high accuracy, and
self-supervised sequence models with "host context" are proposed to push it further. We rebuilt
one such pipeline (Net-JEPA) and evaluated it under a protocol designed to remove shortcuts:
capture-grouped frozen folds, source and capture probes on every representation, a label floor,
and three pre-registered comparisons with Holm correction and equivalence tests. Five artefacts in
the captures and features let a classifier tell sources and captures apart without learning the
application; we catalogue them with probe numbers before and after each fix. On the remaining
network-level data, a gradient-boosted tree on per-flow statistics is not beaten by Net-JEPA or by
MAE, contrastive or randomly initialised encoders of the same architecture; the pre-registered
comparisons are inconclusive, and a repeated-split robustness check widens their intervals two- to
fourfold. Hand-crafted host statistics lower accuracy and strengthen the capture fingerprint. A
label-set oracle shows some headroom for context on synthetic mixtures, but cheap context models
recover little of it. Cross-source transfer, once false positives are counted, fails for every method: between our two
sources, no model tells video conferencing from other traffic much better than calling everything
video conferencing, and a degradation-augmentation hypothesis for transfer is not supported.

**Contributions.**
1. A catalogue of five shortcuts with measured probe effects (§1).
2. An evaluation protocol for this task that we argue should be the minimum (§2).
3. A pre-registered comparison of GBDT and self-supervised encoders, with its outcomes reported as
   registered, including the inconclusive ones (§3).
4. A bounded estimate of what host context can add, and evidence that hand-crafted host statistics
   act as a capture fingerprint (§4).
5. A cross-source transfer test that counts false positives (§5).

**What we do not claim.** That self-supervised pretraining cannot help this task; that GBDT is the
best possible model; that any result holds beyond the sources and classes in §6.
