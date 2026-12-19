# 4. Host context (draft)

**Question.** Can knowing a host's other concurrent flows help classify one flow?

**Same-source mixtures.** Real mixed captures with flow-level labels are not available (§6), so we
built mixtures from VLC captures of different classes, with the client address rewritten and flows
and context recomputed by the same function; DNS and background flows are not context.

**Oracle ceiling.** A label-set oracle that knows which classes are present gains +7.0 points over
no context, 95% CI [+1.3, +14.5] [S2.9]. The pre-registered gate (≥ 3 points) passed on its point
estimate only: the CI's lower bound is below 3.

**Recipe dependence.** The ceiling moves with how mixtures are built: +7.5 [+1.9, +15.4] when
partners may share the anchor's class, +11.4 [+2.5, +21.2] with one partner only [S3.1]. The size
of the "context effect" is partly a property of the mixture recipe, not of the traffic.

**Cheap context recovers little.** Macro-F1 no context 0.825, GBDT + host statistics 0.831,
stacked GBDT 0.835, oracle 0.895 [S2.8]: about one point of the seven.

**Hand-crafted host statistics hurt.** On real (unmixed) captures adding P costs GBDT 5.6 points,
+0.056 [+0.015, +0.098] for GBDT without P [S2.6], and raises the capture probe from 0.454 to 0.537
[S2.7]; for Net-JEPA v1, P costs 1.7 points, −0.017 [−0.036, −0.002] [S2.14]. P was dropped from
every primary model.

**Purdue context check.** On Purdue's background scenarios stacked GBDT adds +0.001 and the oracle
is trivially perfect [S4.6], because each Purdue capture holds a single VCA: the check is
uninformative.

**Reading.** Context has bounded, recipe-dependent headroom on synthetic mixtures; the simple ways
of using it recover little; and the obvious hand-crafted form is a capture fingerprint.
