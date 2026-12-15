# Net-JEPA: does the model design hold up? (ML design review)

Scope: `docs/NET_JEPA_PLAN.md`, mostly "Details: the Net-JEPA Architecture Specification", checked against the v2 code (`model/*`, `adapters/v2.py`, `datasets/*`, `scripts/train_v2.py`, `netjepa_prep/v2/step6_features.py`, `step7_assemble.py`, `preprocessing_v2.yaml`).

Data facts the review relies on:
- **Flows:** X is the first ≤64 *sequence* packets (pure ACKs and keepalives skipped), so L_i = n_seq is between 5 and 64.
- **Pretrain pool:** train-split captures only, with n_data_pkts ≥ 8.
- **Finetune/val/test pools:** these include the short flows (L = 5–7).
- **H, S and B:** all three are computed from the same observation window as X. Except for pure-ACK and retransmission shares, they are deterministic summaries of X.
- **Host context:** "host" = client IP within one capture. Almost every capture is a single-app, single-device recording, so **host ≡ capture ≡ (mostly) label** unless the data is a synthetic mixture.
- **Scale:** about 29k flows and 111 captures. A 5-fold split leaves about 70 training captures. That is roughly 70 distinct real "hosts" for Level 2.

Masking arithmetic was checked by simulation (`mask_sim.py` in the same folder, 20k draws per L).

---

## Verdict up front

- **Level 1 (flow JEPA) is sound in principle.** It is I-JEPA/V-JEPA-style input masking with an EMA target, plus a BYOL/MSN-style global term and SIGReg, and it should plausibly learn a useful flow embedding once the mask sampler is fixed. Whether it beats kNN on raw sizes, IPTs and directions is an empirical question, and the design is fair enough to answer it.
- **Level 2 (host JEPA), as specified, is not sound.** Several of its own components work directly against each other:
  - SIGReg on [z;c] forces c to be independent of z, while L_host asks c to predict z.
  - The GRL on capture/source removes exactly the class signal that c exists to carry.
  - Cross-source synthetic mixtures give the classifier a source-matching shortcut.
  - The joint encoder update rewards z for encoding host/capture-constant nuisance.
  - The τ "action" never reaches the read-out.
  - The point-estimate target cannot represent a multi-app host.

  As written, Level 2 will most likely do one of two things:
  - (a) converge to a near no-op prior. Then C2 is negative, but for design reasons rather than scientific ones.
  - (b) carry capture/source identity, in which case E3 gains are shortcuts.

  Either way, the ablations could not tell (a) from (b).
- **The minimal fixes are listed at the end.** They are:
  - freeze the encoder for Level 2;
  - make the context strictly causal;
  - drop SIGReg and GRL from Level 2;
  - use same-source mixtures;
  - use a multi-hypothesis predictor and read out in z-space;
  - add non-parametric context baselines;
  - use a deterministic length-aware mask sampler;
  - drop H/S/B from the encoder.

  With these changes the design is coherent and the C2 test becomes interpretable.

---

## Issues

### 1. Level-2 objective logic (target choice; what c adds; is C2 coherent)

**1a. c_i is a learned prior. Its extra information is bounded and is a point estimate. MAJOR**
- **What the objective learns:** with L_host = d(q(c_i), sg z̄_i), the optimum is q(c_i) ≈ E[z̄_i | C_i]. c_i therefore retains only what helps predict flow i's embedding from the host's past. It is *not* redundant with z_i: it is the host prior p(z_i | past). By Bayes, p(y | z_i, C_i) ∝ p(z_i | y) · p(y | C_i), so c can help exactly when z_i is ambiguous and the past disambiguates. That covers short flows, generic TLS/QUIC flows, and flows with low kNN margin on z alone.
- **Conclusion:** the objective is not incoherent, and C2 is coherent if it is phrased as "context supplies a learned prior". Three problems remain:
  - **Point estimate vs multimodal host.** In the regime that C2 is about (mixed hosts running 2–4 apps), the predictive distribution of z_i given the past is multimodal: the next flow is from app A *or* app B. A cosine/L1 regressor converges to a blend of the modes, so c only needs to encode the blend, not which modes are present. The mixture composition is lost exactly where context matters. In pure single-app captures, the prior is the capture label, which is the shortcut.
  - **The most predictable part of z_i from the same host's past is host-constant nuisance.** This means device TCP stack, MSS/MTU, path RTT, and PCAPdroid VPN-mode artefacts. They are shared by *every* flow of the capture, whatever the app. L_host therefore rewards c (and z, see 2c) for encoding capture/source identity first.
  - **q is thrown away.** The classifier reads c_i, not q(c_i). c lives in an unconstrained space, so kNN on [z; γc] mixes two incommensurable geometries.

**Fix:**
- Use a **multi-hypothesis predictor**: q_ω(c_i) → {ẑ_i^k}, k = 1..K (K = 4), with L_host = min_k d(ẑ_i^k, z̄_i) + ε·mean_k d(ẑ_i^k, z̄_i). The ε term avoids dead heads. Now c must encode the *set* of active modes.
- **Read out in z-space:** p_i = ẑ_i^{k\*} with k\* = argmax_k cos(ẑ_i^k, z_i), so the flow picks the host mode it matches. Then h_i = [ẑ_i ; γ·p̂_i], with both parts L2-normalised.
- **Gate the claim on two non-parametric baselines:**
  - (i) *mean of past z_j* and *nearest past z_j to z_i* in place of c;
  - (ii) a *context kNN-vote prior*, p(y|z_i)·Σ_j p(y|z_j)/p(y).

  If the learned host model does not beat these, the "host-context JEPA is the right way" half of C2 is unsupported.
- **Evaluate the C2 gain binned by z-only kNN margin.** It should concentrate on ambiguous flows. If it is uniform, suspect a shortcut.

**1b. The target is acceptable, but the anchor and timing are wrong (see 6 and 12a).** Predicting the anchor flow's own embedding from past-only context is like CBOW/CPC and is the right *kind* of target. Predicting future flows instead would make τ meaningful (see 6), but it does not by itself help the read-out for flow i.

### 2. Collapse and trivial solutions

**2a. SIGReg on the concatenation [z; c] forces z ⟂ c. BLOCKER**
- SIGReg drives every 1-D random projection of the batch towards N(0,1).
- By Cramér–Wold, this means the 256-d vector [z; c] tends to N(0, I_256). For a jointly Gaussian vector with identity covariance, z and c are *independent*.
- L_host requires c to be informative about z. The two terms optimise opposite things.
- At λ_s = 0.05 the result will be partial suppression of exactly the information C2 needs.

**Fix:**
- Never apply SIGReg to the concatenation. Apply SIGReg to z only, and only in Phase 1.
- With a frozen encoder (2c), Level 2 is a regression onto fixed, non-collapsed targets. It has no collapse mode, so c needs no anti-collapse regulariser at all.

**2b. SIGReg on c fights the GRL. MAJOR**
- With only about 70 training hosts and Hb = 64 hosts per batch, a batch holds nearly the whole host population. The T ≤ 8 targets of the same host have almost identical contexts.
- The dominant source of between-sample variation in c is *which host/capture*. SIGReg tells c to spread out along that axis, while the GRL tells c to remove it. The equilibrium is arbitrary and depends on the seed.

**Fix:** remove both from Level 2 (2a and 7).

**2c. A joint encoder update from L_host amplifies the capture shortcut in z and confounds every Level-2 ablation. MAJOR**
- Phase 2 unfreezes the flow encoder after 20 epochs. If the context z_j (or the target) come from the online encoder, the L_host gradient pushes z to contain what is predictable across flows of one host, which is host-constant nuisance.
- The GRL is applied only to c, so z is unprotected.
- A0 vs A5/A6/A7 then differ in z as well as in c, so a C2 gain cannot be attributed to context.

**Fix:**
- Freeze the Level-1 encoder for all of Level 2.
- Precompute z_j = z(x_j) with the EMA branch in eval mode, no gradient. Use the same z as both input and target.
- The z-space is then identical across A0 and A5–A8.

**2d. Level 1 collapse is fine**
- L_pkt is L1 on LayerNorm'd EMA token targets with a narrow predictor. This is standard I-JEPA/data2vec and does not collapse.
- L_flow (cosine against the EMA target, with an online "proj" head) is BYOL, which is stable with the predictor head.
- SIGReg on the online pooled vector adds a second guard.
- EMA together with SIGReg is redundant but harmless; LeJEPA argues that EMA is unnecessary.
- Specify the projection head on the online side explicitly. Without it, cosine + EMA is the SimSiam-without-predictor collapse case.

**2e. SIGReg at B = 256, 128-d, 512 slices is reasonable. MINOR**
- The Epps–Pulley 1-D test on N = 256 samples is well within LeJEPA's tested regime. 512 resampled slices per step for 128-d is plenty; LeJEPA uses about 1024 for larger widths.
- Calibrate λ_s by the ratio of gradient norms, not by the raw loss value. The scale of the EP statistic depends on whether the implementation multiplies by N.
- About 50% of sequences are exact duplicates. Identical inputs under different masks make SIGReg reward mask-dependent spread while L_flow pulls them together. **Deduplicate, or down-weight duplicates, in the pretrain pool.**

**2f. SIGReg interacts with downstream SupCon, α-centering and cosine kNN. MINOR/MAJOR for frozen-kNN results**
- An isotropic Gaussian gives every direction equal variance, including nuisance directions. Cosine kNN on *frozen* z therefore weighs class directions no more than nuisance directions.
- Linear probes are unaffected, but kNN (the E6 low-label setting and A11) may underperform relative to the information content.
- α-centering is a no-op on SIGReg'd z, since the mean is ≈ 0. It is needed only after SupCon.

**Fix:** report both linear-probe and kNN results on frozen z, and do not over-interpret frozen-kNN gaps.

### 3. L_flow and the shared pool P

- **What L_flow is.** proj(P_θ(E_θ(visible))) ≈ sg P_ξ(E_ξ(full)) is BYOL/data2vec-style global alignment applied to a masked view. It is effectively MSN (Masked Siamese Networks); cite it as such. The novelty statement's "P is trained by L_flow" is ordinary BYOL. MINOR (claim wording).
- **Does it conflict with L_pkt?** Not fundamentally. Combining global and local losses (iBOT, DINOv2, data2vec 2.0) is well established. The real tension is with the augmentation:
  - The context view is time-rescaled by 0.5–1.5×, the target view is clean, and the rescale factor cannot be identified from the context.
  - Both L_flow and the timing dimensions of L_pkt therefore carry irreducible error that is minimised by **discarding absolute timing**: cadence, frame period, RTT scale. This information is class-relevant (gaming/VC cadence).
  - MAJOR (silent loss of signal). **Fix:** narrow the range to about 0.8–1.25×, or apply the same rescale to the target. Ablate it.
- **Is P well defined?** Yes. Single-query attention pooling with a key-padding mask over N_v visible tokens is well defined and permutation-invariant; position comes only through the index embeddings. There is, however, a **train/test mismatch**: P_θ is trained on about 55–70% of tokens, but downstream z is computed on 100%. **Fix:** define z(x) := P_ξ(E_ξ(x_full)), the EMA branch, which is exactly the L_flow target function and the I-JEPA evaluation practice. Use that same z for Level-2 inputs, Level-2 targets and the kNN bank. Apply SIGReg to the online pre-projection pooled vector. The spec currently leaves "which z" ambiguous in four places. MAJOR (ambiguity).
- **Ablation A3 is confounded.** "No L_flow (pooling not pretrained)" is false, because SIGReg(z) still trains P. **Fix:** A3 = no L_flow, with SIGReg on mean-pooled tokens, and P random at fine-tuning.

### 4. The masking spec is arithmetically infeasible. BLOCKER (implementation), trivial fix

The rules: span length = max(1, round(U[0.10, 0.20]·L)); M = 1/2/3 by length band; accept only if the total is in [0.25L, 0.40L]; keep ≥ 4 visible. Simulated acceptance rates:

| L | M | possible totals | P(accept) | note |
|---|---|---|---|---|
| 5, 6, 7 | 1 | {1} | **0** | 1/L ≤ 20% < 25% → **infinite resampling** |
| 8 | 1 | {1, 2} | 0.12 | only 2/8 = 25% passes |
| 9, 10, 11 | 1 | {1, 2} | **0** | 2/L ≤ 22% → **infinite resampling** |
| 12–31 | 2 | | 0.73–1.00 | fine; mean fraction ≈ 0.31 |
| 32–64 | 3 | 9–39 | **0.14–0.25** | mean of 3 spans ≈ 45% > 40%; accepted masks pile up at 36–40% |
| 64, "optionally 4" | 4 | ≥ 26 | **0** | minimum total 26 > 25.6 → infinite loop |

- **Where it bites.** Pretraining uses L ≥ 8, but n_seq ≥ n_data ≥ 8, so lengths 9–11 do occur. The finetune and adaptation pools (Phase 3 aux loss, Level 4) contain L = 5–7.
- **The ≥ 4-visible rule clashes with the 25% floor at L = 5.** Two targets leave at most 3 visible.
- **Long flows are biased.** For 64-packet flows, probably the modal length, the accepted target fraction sits near the 40% ceiling instead of being spread over 25–40%.

**Fix (deterministic, no rejection):**
- Draw r ~ U[0.25, 0.40] and set n_t = clip(round(r·L), 1, L − 4).
- Split n_t into M parts with a random composition, each part ≥ 1. Place the M spans uniformly without overlap, with gaps ≥ 1.
- Then drop ⌊u·(L − n_t)⌋ extra packets, u ~ U[0, 0.10], keeping |V| ≥ min(4, L − n_t).
- At L = 5 this gives 1 target and 4 visible. Document that short flows get 20%.
- Add a unit test over L = 5..64.

**Related MINOR points:**
- **IAT leaks timing around spans.** X[:, 2] is the gap to the *previous* sequence packet, so the first visible packet after a span carries the exact gap from the last masked packet. **Fix:** recompute IAT relative to the previous *visible* packet for the context view (what a real loss would produce), or feed a cumulative relative timestamp.
- **"Invisible drop" no longer simulates real capture loss.** At test time, real loss shifts indices. State that drops regularise and do not model loss, or add a separate index-shifting augmentation on both views consistently.

### 5. Feature tokens H/S/B: the spec contradicts itself. MAJOR

- **The contradiction.** The block diagram puts 3 feature tokens in the tokenizer, "masked as units", with p = 0.25. The masking section says "default: do not feed H/S/B into the context encoder during pretraining; only add them at fine-tuning". If they are not fed, p = 0.25 is meaningless. If they are fed, they leak.
- **The leakage reasoning is correct.** H, S and B are computed over the full window, including the target spans. For example, S.log_bytes_up minus the visible bytes gives the masked bytes, and the H bins reveal the masked size and IAT bins. Masking them 25% of the time leaves 75% leakage.
- **The default is also bad.** Fine-tune-only injection adds randomly initialised tokens into a pretrained encoder, trained only by SupCon. This creates a *supervised* side path. GBDT on S+H+B is a strong baseline, so it is exactly the path most likely to carry source/capture shortcuts. It also inflates A0 vs A11 ("does SSL matter").
- **They are redundant anyway.** H/S/B are (near-)deterministic functions of X.

**Fix:**
- Drop H/S/B from the model for paper 1; they stay in the GBDT baseline.
- If they are wanted, recompute them on the fly from the *visible* packets of each view. The online encoder gets visible-only statistics and the target gets full statistics. This removes the leak and keeps them pretrained.
- Turn A12 into "H/S/B (visible-recomputed) vs none".

### 6. Time conditioning τ is decorative as specified. MAJOR

- **τ has no defined value.** Flow i starts at t_i and the context covers [t_i − 60 s, t_i). The only "offset" is t_i − t_j, which is already in the Δt_ij Fourier features. τ is either undefined or redundant.
- **q_ω(c_i, τ) is used only inside the loss.** The read-out consumes c_i, which is computed before τ is injected. τ therefore cannot influence classification at all.
- **Nothing is controlled, so the V-JEPA 2-AC "action" analogy does not hold.** An action is an intervention that causes the future. τ is a query time.
- **"Supports early decision (N = 8/16/32)" does not follow.** Early decision is a property of z_i computed on a prefix. Level 1 has no prefix training, and Level 2 has no prefix input.

**Fix: either remove τ and the world-model/2-AC claim, or make it real.** Two ways to make it real:
- **(a) Future-flow dynamics.** Use anchor time t, context = flows observable by t, targets = flows starting in [t, t + Δ], and τ = start_k − t. This is a genuine latent forecasting model, but it does not feed the per-flow read-out.
- **(b) Early-decision JEPA (recommended if early decision matters).** Here τ = number of packets of flow i observed so far (N). Predict z̄_i(full window) from (z_i(prefix N), c_i, τ). Use the predictor output as the early-decision embedding.

Either way, train Level 1 with random prefix truncation if any early-decision result is reported.

### 7. GRL source/capture head on c with synthetic mixtures. BLOCKER as specified

- **The capture target is ill-posed in mixtures.** The context of a mixture flow contains 2–4 captures.
  - If the GRL label is the *target flow's* capture: mixtures are built from *different categories*, so within a mixture, the target's capture is a one-to-one relabelling of its category. Removing it removes the class.
  - If the label is multi-hot (context composition): removing it removes "which apps are present", which is c's entire purpose.
- **Even in pure data, an unconditional capture adversary strips class information.** Captures are nested in apps (about 111 captures / 22 apps ≈ 5 per app). A capture classifier gains by knowing the app (entropy drops from log 70 to about log 5), so the reversed gradient removes app information from c. The desirable invariance is *capture | app*, not capture.
- **The source adversary removes the class for 4 of 8 categories.** For single-source categories, source ≡ category.
- **GRL needs labels.** It needs class labels to be done correctly, which conflicts with "labels for EVAL ONLY" in the SSL phases.

**Fix:**
- Remove the GRL from Phase 2. Rely on same-source mixtures (12b), context dropout, and the *probes* (keep these: capture/source probes on z and c, plus the shuffled-context control).
- If an adversary is still wanted, put it in Phase 3 as a **conditional** adversary: predict capture *within* the true app (per-app heads or a CDAN-style conditioning). Restrict the source adversary to the shared classes (VoD, VC, metaverse).

### 8. Gate γ, context dropout and empty-context token. MAJOR (interpretability), MINOR (function)

- **γ is not identifiable.** h = [z; γc] is L2-normalised for SupCon and cosine kNN, and ‖c‖ is unconstrained. γc = (kγ)(c/k), so γ trades freely against the scale of S_ψ's output. Its learned value means nothing and must not be reported as "how much context is used". z is described as L2-normalised while c is raw, so the two halves are on different scales anyway.
- **Will the model ignore context?** It depends on the Phase-3 data, not on γ:
  - On pure single-app captures, c is a perfect label proxy, so SupCon *raises* γ. That is the shortcut.
  - On different-category mixtures with all apps active throughout (random offset), c is a near-uniform blend over 2–4 categories. Its marginal value is small, γ drifts towards small values, and the result is "context doesn't help". Again this is a design artefact (see 1a).
- **The two mechanisms overlap and are underspecified.** "Context dropout p = 0.3" and "empty-context token for 20%" overlap. It is also not said whether the empty token replaces c, or is a learned element of the set that is always present (better: it lets attention choose "nothing" and handles K = 0 cold start).

**Fix:**
- Use h = [ẑ ; γ·p̂], both unit-norm (p in z-space, see 1a).
- Make γ a scalar hyperparameter tuned on validation, or a learned scalar with normalised parts.
- Use the empty token as an always-present set element, with a single dropout mechanism (p = 0.3) that drops the whole context.
- Measure context reliance with the shuffled-context control and the purity bins, not with γ.

### 9. Phase 3: SupCon + 0.1 × JEPA, hierarchical SupCon. MAJOR

- **Same-capture positives teach capture clustering.** With about 5 captures per app and capture-balanced sampling, most same-app positives in a 256-batch come from the *same capture*. The easiest way to pull them together is capture identity: RTT, stack, session. **Fix:** cross-capture positives only (mask same-capture pairs out of the positive set, or down-weight them), for both L_cat and L_app.
- **The hierarchy itself is consistent.** App positives ⊂ category positives, and 0.5 weighting is fine.
  - Specify how "Background" flows enter SupCon. Background is a Step-5 label, and Step 5 labels from domain information. Background flows should be an explicit class or excluded, not silently mixed in.
  - The open-set threshold is also called τ; rename it τ_95 → θ_95 to avoid colliding with the time τ.
- **0.1 × (L_pkt + L_flow + L_host) has an undefined target branch.** If the EMA keeps updating (momentum reset to 0.996), the target chases the supervised encoder and the aux loss stops acting as an SSL anchor. If momentum stays at 1.0, it becomes a distillation regulariser towards the Phase-1/2 model, which is the intended behaviour. **Fix:** freeze the EMA target in Phase 3 (momentum 1.0) and say so. Calibrate the 0.1 by gradient-norm ratio: SupCon at T = 0.05 has a much larger gradient scale than L1 on LN'd targets, so 0.1 may be negligible.
- **Fine-tuning c_j inputs turns c into a direct label vote.** Fine-tuning the encoder with SupCon makes the context inputs z_j label-clustered, so c becomes a *label vote over the context*. That is the strongest form of the pure-capture shortcut. **Fix:** for the C2 claim, keep the encoder and S_ψ frozen and train only the read-out (or kNN). Report SupCon fine-tuning as a secondary result.

### 10. Level-4 adaptation (deferred, but flag now). MAJOR

- **Continuing L_pkt + L_flow + L_host + SIGReg on target-only data undoes the supervised geometry.** SIGReg on target-only batches pushes the *target* distribution to N(0, I) even under label-prior shift. If one app dominates the target pcaps, SIGReg spreads it across the space and destroys the class structure the frozen bank relies on. Because LN, P and S_ψ are shared, the source bank drifts too.
- **Re-embedding the bank is fine operationally.** It needs the labelled source flows at adaptation time, so the method is *not source-free*; say so.
- **"Label-free" is true only for target labels.**

**Fix:**
- Use mixed source+target batches.
- Continue SupCon on the source while adapting.
- Apply SIGReg only on mixed batches (or not at all).
- Use few steps, with early stopping on source-validation accuracy.
- Compare against simple re-centring first.

### 11. Hyperparameters and capacity vs data. MAJOR (Level 2), MINOR (Level 1)

- **Level 1 is fine.** Each layer has about 132k parameters (≈ 4·128² for attention + 2·128·256 for the FFN), so the 4-layer encoder is ≈ 0.53M parameters. There are about 15–20k pretrain flows per fold × ≤ 64 tokens, which is fine for SSL. Steps per epoch:
  - spec figure, all 29k flows at B = 256: ≈ 113;
  - real pretrain pool, train split with ≥ 8 data packets: more like 60–80;
  - 150 epochs ≈ 9–12k steps.

  EMA 0.996 → 1 (cosine, **per step**) over about 10k steps is reasonable. The target half-life starts at about 170 steps (about 2–3 epochs), and the target is effectively frozen in the last ~20%. The existing `ema_momentum(epoch)` is per-epoch linear 0.99 → 0.999; it must become per-step cosine. Warm-up of 10 epochs is about 700 steps, which is OK.
- **Level 2 is the bottleneck.** There are about 70 real training hosts. A 2-layer Transformer set encoder (≈ 0.27M params) over 70 hosts will memorise host identity. Mixtures multiply combinations, not constituent diversity. Hb = 64 "hosts" per batch is nearly the entire population, so batches are highly correlated. "60 epochs" of Phase 2 is undefined: an epoch over hosts is about 1 step, an epoch over target flows is about 40 steps at Hb·T = 512. **Fix:**
  - Use a tiny S_ψ: one attention-pooling layer with Δt features and an MLP, ≤ 50k params.
  - Sample host-*windows* (anchor flows), not hosts.
  - Define Phase 2 length in steps (e.g. 3–5k).
  - Add strong context subsampling.
- **Early stopping on about 17 validation captures is very noisy.** Some classes have 1–2 val captures. Per-fold early stopping plus a λ_s/α/γ grid will overfit validation. **Fix:**
  - Fix epoch budgets and hyperparameters on an inner split of fold 1.
  - Freeze them for all folds.
  - Pre-register the minimum detectable effect. With 5 × 3 capture-grouped folds, CIs of ±2–4 pts are likely.

### 12. Other failure modes and ablation interpretability

**12a. The context is not causal. MAJOR**
- **z_j looks into the future.** z_j summarises flow j's first ≤ 64 packets, up to t_obs_j. A flow that started 50 ms before t_i usually has t_obs_j > t_i, and often > t_obs_i, so the context includes host activity from *after* the decision point.
- **dur_j and log bytes_j:** if these are full-flow totals, they also leak the future.
- **Filtering the context uses labels.** "Exclude DNS/background flows from context" relies on the Step-5 Background label, which is derived from domain information (SNI/DNS). That label is unavailable at deployment, so the filter injects label-derived information into c.

**Fix:**
- Decision time d_i = t_obs_i. Include j only if t_obs_j ≤ d_i.
- Compute all per-flow context features over j's observation window. Use Δ = d_i − t_obs_j.
- Include all flows, or filter by a metadata-only rule such as "flows with < 5 sequence packets".

**12b. Cross-source mixtures create a source-matching shortcut. BLOCKER for E3 / C1–C2 evidence**
- The spec says to mix "where possible, different sources". Each constituent keeps its source/device/path fingerprint (RTT, stack, PCAPdroid artefacts), and z_i carries that fingerprint.
- c can encode "the 5G-looking part of the context is VoD-like, the VLC-looking part is VC-like". The read-out then classifies by source matching, which is near-perfect on E3 and meaningless.
- Real mixed traffic comes from one device on one path, so the mixtures are also unrealistic.

**Fix:**
- Mix only within a source, preferably same device type and similar RTT.
- Mix different *apps* (including same-category different-app mixtures, which are needed for the app level), not only different categories.
- Add mixtures with realistic temporal structure (foreground switching) as well as fully overlapped ones.
- Report E3 separately for same-source mixtures. A cross-source variant, if kept, is a shortcut *probe*, not a result.

**12c. Context window truncation reveals capture position. MINOR**
- Near the capture start, the 60-s window is partially empty, so K and the Δt values reveal "first X s of capture". That is the app-launch phase, the same shortcut as P_valid.
- **Fix:** random context truncation (already planned), and include a metric binned by K.

**12d. The availability tensor A is constant on this data.** Every field is observed for every real packet, so Lin(X·A, A) wastes capacity. It only matters for CESNET 30-packet data. MINOR. Also, X is standardised, so X·A = 0 does not mean "missing"; A carries that information. This is fine.

**12e. Ablations are confounded beyond 2c and 3.**
- **A5** (hand-crafted P stats) uses the distinct server IP/port counts, which are identifier-derived. Keep it, but also add the non-parametric baselines from 1a. Without them, "JEPA is the right way to learn context" cannot be supported.
- **A8** (supervised TrafficScope context) must be trained on the *same* same-source mixtures, or it simply learns the pure-capture shortcut.
- **A9/A10** need "equal compute" defined (steps × tokens).
- **Every Level-2 ablation needs a frozen, shared Level-1 checkpoint per fold and seed.**

**12f. Unspecified pieces that change results.**
- L_host's distance: use cosine, or L1 on LN'd targets, matching L_flow.
- Whether L_pkt averages per token or per sample. Use per-sample then batch: long flows dominate otherwise, despite the length-bucket sampler.
- The EMA momentum at the start of Phase 2 and Phase 3.
- How kNN-bank contexts are built: pure captures or mixtures. The bank must use the same context policy as the test condition; report both.

---

## Severity summary

| # | Issue | Severity |
|---|---|---|
| 4 | Mask sampler: infinite loop for L = 5–7, 9–11 and L = 64 with 4 spans; skewed for M = 3 | BLOCKER (trivial fix) |
| 2a | SIGReg on [z;c] forces z ⟂ c, the opposite of L_host | BLOCKER |
| 7 | GRL capture/source removes class signal; ill-posed in mixtures | BLOCKER |
| 12b | Cross-source mixtures give a source-matching shortcut in E3 | BLOCKER (for the claims) |
| 1a | c is a point-estimate prior: blends modes in mixtures; prefers host-constant nuisance; q discarded | MAJOR |
| 2c | L_host gradient into encoder amplifies capture shortcut and confounds ablations | MAJOR |
| 12a | Non-causal context (t_obs_j > t_i; full-flow dur/bytes; label-based DNS/background filter) | MAJOR |
| 6 | τ decorative; 2-AC analogy and early-decision claim unsupported | MAJOR |
| 5 | H/S/B spec contradictory; fine-tune-only injection creates a supervised shortcut path | MAJOR |
| 9 | Same-capture SupCon positives; EMA in Phase 3 undefined; fine-tuned z_j turn c into a label vote | MAJOR |
| 3 | "Which z" undefined (online/EMA, masked/full); timing-rescale invariance discards cadence; A3 confounded | MAJOR |
| 11 | Level 2 has about 70 real hosts: set-encoder overfitting; Phase-2 "epoch" undefined; noisy early stopping | MAJOR |
| 8 | γ non-identifiable; overlapping dropout/empty-token mechanisms | MAJOR (interpretation) |
| 10 | Adaptation: target-only SIGReg/SSL drifts away from the bank; not source-free | MAJOR (deferred) |
| 2b, 2e, 2f, 4-minor, 12c–f | SIGReg/GRL tug-of-war, λ calibration, deduplication, IAT boundary leak, A constant, naming, loss details | MINOR |

---

## Overall verdict

- **Will it work as specified?**
  - Level 1: probably yes, after the sampler fix. It is a conventional, well-founded JEPA, and the bug fixes (visible-only context, original-index targets, per-sample masks, per-worker RNG) are correct and necessary.
  - Level 2 and the read-out: no.
    - The concatenated SIGReg, the unconditional GRL and the point-estimate target together push c towards a near-uninformative blend.
    - The joint encoder update and cross-source mixtures push the system towards capture/source matching.
    - Non-causal context and the label-based context filter leak information.
    - τ does nothing.
  - The likely outcomes are a null C2 for design reasons, or an inflated E3 for shortcut reasons. The ablations as listed could not distinguish them.
- **Minimal changes that make it sound:**
  1. Use a deterministic length-aware mask sampler. Recompute the context-view IAT relative to visible packets.
  2. Define z := P_ξ(E_ξ(x_full)) and use it everywhere. Freeze it, in eval mode with no gradient, for Levels 2–3 in the main C2 experiments.
  3. Make the context causal: t_obs_j ≤ t_obs_i, window-only per-flow features, no label-based filtering.
  4. Level 2: no SIGReg, no GRL. Use a tiny S_ψ, a multi-hypothesis predictor, and z-space read-out.
  5. Mixtures within one source, across apps. Keep probes, the shuffled-context control and purity bins.
  6. Use cross-capture SupCon positives and a frozen EMA in Phase 3. Use a conditional (within-app) capture adversary only if the probes show leakage.
  7. Drop H/S/B from the encoder, or recompute them from visible packets.
  8. Drop τ, or redefine it as an early-decision prefix length (6b).
  9. Add the non-parametric context baselines (mean / nearest past z, context kNN-vote) as required comparisons for C2.

## Corrected minimal objectives

**Level 1 (Phase 1, unlabelled pretrain pool, deduplicated):**

```
sample per flow (L = n_seq):
  r ~ U[0.25,0.40];  n_t = clip(round(r·L), 1, L-4)
  M = 1 (L<12) | 2 (12≤L<32) | 3 (L≥32); split n_t into M spans (each ≥1), place non-overlapping
  D = ⌊u·(L-n_t)⌋ extra invisible drops, u~U[0,0.10], s.t. |V| ≥ min(4, L-n_t)
  V = valid \ (T ∪ D)
target:   H̄ = E_ξ(x)            (all L tokens, clean)          ȳ_t = LN(H̄_t), t∈T
online:   H = E_θ(aug(x)_V)      (visible tokens only; IAT recomputed vs previous visible;
                                  rescale ∈ [0.8,1.25])
          ŷ_T = g_φ(H, pos(T))   (64-d, 2 layers)
          u = P_θ(H),  ū = P_ξ(H̄)
L_pkt  = mean_b [ mean_{t∈T_b} |ŷ_t − ȳ_t|_1 ]
L_flow = 1 − cos( r_φ(u), sg(ū) )                      (r_φ: online-only projection head)
L1     = L_pkt + L_flow + λ_s·SIGReg(u),  λ_s ∈ {0.02,0.05,0.1}, 512 slices, B=256
EMA:     per-step cosine momentum 0.996 → 1.0
Embedding used everywhere downstream:  z(x) := P_ξ(E_ξ(x_full))   (eval mode)
```

**Level 2 (Phase 2, Level-1 frozen, z precomputed, real hosts + same-source app mixtures):**

```
anchor flow i of host h, decision time d_i = t_obs_i
C_i = { [ z_j ; Fourier(d_i − t_obs_j, dur_j^win, logbytes_j^win) ] :
        host(j)=h, j≠i, t_obs_j ≤ d_i, start_j ≥ d_i − 60 s }   (no label-based filtering;
        random truncation; whole-set dropout p=0.3; learned [EMPTY] element always present)
c_i = S_ψ(C_i)                     (1 attention-pooling layer + MLP, ≤50k params)
{ẑ_i^k}_{k=1..4} = q_ω(c_i)        (multi-hypothesis heads)
L_host = min_k (1 − cos(ẑ_i^k, z_i)) + 0.05 · mean_k (1 − cos(ẑ_i^k, z_i))
(no SIGReg, no GRL: targets are fixed, so there is no collapse mode; capture/source handled by data + probes)
```

**Read-out (Phase 3, main C2 result with Level 1/2 frozen):**

```
p_i = ẑ_i^{k*},  k* = argmax_k cos(ẑ_i^k, z_i)          (host mode this flow matches)
h_i = [ z_i/‖z_i‖ ; γ · p_i/‖p_i‖ ]   (γ tuned on validation captures)
kNN / prototype / linear read-out on h_i; optional SupCon fine-tune (cross-capture positives,
EMA frozen, aux 0.1·(L_pkt+L_flow+L_host) calibrated by grad-norm) reported as secondary.
Required comparators: z only; h with p := mean past z; p := nearest past z to z_i;
context kNN-vote prior; hand-crafted P stats; shuffled-context control; purity and z-margin bins.
```
