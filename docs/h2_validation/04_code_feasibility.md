# 04 — Code feasibility of Net-JEPA on the v2 codebase (branch H2-JEPA)

Reviewed on 2026-12-14. The repo was not modified. Python here has no numpy, torch or sklearn, so all findings come from reading the code. Two throwaway scripts were run:
- `scratchpad/h2_validation/mask_feasibility.py`: checks whether the plan's masking rule can be satisfied for each flow length.
- `scratchpad/h2_validation/bench_loop.py`: times a pure-Python copy of the Step 4 per-packet loop, about 0.5 µs per packet.

Paths below are relative to `the repository root`.

## 0. Headline

1. **All four bugs and the path mismatch are real.**
2. **The plan misses a more serious bug: the fusion block collapses (M1).** Because of it, the JEPA predictor loss gives the packet encoder no gradient at all. In Phase 1 the packet encoder is trained only by the auxiliary "align" term. The code says it was "taken over unchanged" from v1, so this likely applies to v1's reported numbers as well.
3. **The v2 pipeline has never run on real captures** (docs/PREPROCESSING_V2.md "Not verified").
   - `domains.yaml` is empty, so there are no high-confidence flow labels. The finetune pool would contain only Background flows.
   - The 5G pcaps (432 GB) are not downloaded. Without them v2 has no live_streaming or online_gaming classes.
   - The plan's "~29k flows / 111 captures" are v1 numbers. Data is therefore the critical path, not code.
4. **Host-level data plumbing is mostly present but needs some additions.**
   - Present: `flows.parquet` has client_ip, start_ts, duration, bytes and capture_id, and joins on flow_id.
   - Missing: Step 6 throws away `t_obs`, and nothing produces an availability tensor `A`.
5. **Synthetic mixtures do not need Steps 3–6 re-run for each mixture.**
   - Steps 3 and 4 work on each (ip,port) endpoint key separately.
   - X, B, H and S are tested to be invariant to addresses and ports.
   - So, once client addresses are rewritten and 5-tuple collisions avoided, a mixture equals the union of the original flows with a time offset. Only the host context changes, and it can be built in the data loader ("virtual mixtures").
   - Labels carry over exactly from the original flows.
   - A one-off packet-level merge can serve as an equivalence test. The plan's "rerun Steps 3–6 at train and test" would cost hours of CPU and tens of GB per fold for no gain.
6. **Timeline verdict:**
   - The Week 1–2 code fixes are feasible, about 9–10 person-days.
   - The "honest baseline" re-run in Week 1–2 is blocked by data and labels.
   - Week 4–6 (mixtures + Phase 2) is feasible only with virtual mixtures, at about 14–16 person-days. With packet-level re-runs, add about a week.

---

## 1. Plan bug claims checked against the code

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| Bug 1 | The encoder attends over masked packets, then selects the visible ones | **Confirmed** | `src/netjepa/scripts/train_v2.py:69-70`: `fused = model.forward_online(batch, degraded=True)` runs the encoder over the whole `X_deg`, and only then is `fused[:, visible, :]` sliced. The encoder sees every valid slot (`model/encoders.py:30-42`; `adapters/v2.py:57-59`; `model/netjepa.py:63-69`). `adapters/v2.py:11-13` and the docstring at `train_v2.py:12-14` acknowledge this. |
| Bug 2 | The degraded view shifts packets relative to the clean target indices | **Confirmed** | `datasets/augment_v2.py:37-42` compacts the surviving rows to the front (`x[:len(rows)] = rows`) and rewrites the mask. `train_v2.py:70-71` then reads the online view at `visible` indices in the degraded frame and the target at `masked` indices in the clean frame (`forward_target(batch)` uses `batch['X']`). After a drop, every index past the drop points at a different packet. The IAT rescale (`augment_v2.py:20-21`) also leaves the online and target timings different at the same index; that part is intended. |
| Bug 3 | Mask length comes from the batch median | **Confirmed** | `train_v2.py:66`: `true_len = max(median(X_deg_mask.sum(1)), 2)`. One mask is drawn for the whole batch (`train_v2.py:67`, `training/masking.py:10-21`). For any flow shorter than the median, the masked and visible positions fall on padding. The target is then the EMA encoder's output at a padded slot (`train_v2.py:71`): sinusoidal PE plus attention over the real keys, which is meaningless. |
| Bug 4 | All DataLoader workers use the same RNG | **Confirmed, and worse than the plan says** | `datasets/v2.py:56` creates `self.rng = np.random.RandomState(seed)` in `__init__`, and `degrade` uses it at `v2.py:83-84`. The DataLoaders at `train_v2.py:54-55` have `num_workers=2` (`configs/v2_model_adapter.yaml:26`), no `worker_init_fn`, and `persistent_workers=False`. Each worker gets a pickled copy of the same state, so both workers draw the same random stream. Workers are re-spawned every epoch from the main-process copy, which never advances, so **the stream also repeats every epoch**. PyTorch's default per-worker seeding does not reach a numpy `RandomState` instance. |
| Path mismatch | `forward_downstream` ignores fusion and the context encoder and concatenates raw S/H/P/B | **Confirmed** | `model/netjepa.py:80-91`: `temporal_encoder → pooling_b → cat([flow_vec, flow_ctx]) → embed_head`. `flow_ctx` is the raw concatenation `S,H,P,P_valid[,burst]` (`adapters/v2.py:51-55, 65-66`). `context_encoder` and `fusion_a`, which Phase 1 trains, are never used downstream. **Also:** `pooling_b` is never trained in Phase 1, because the align term uses `masked_mean` (`train_v2.py:77`). Pooling, `embed_head` and `BurstEncoder` start from random weights in Phase 2b (`train_v2.py:96`). |

Note on the plan's fix for bug 4: `default_rng(base_seed + worker_id + epoch*1000)` needs the epoch inside the worker. With non-persistent workers, the simplest fix is `worker_init_fn` seeding from `torch.initial_seed()`, which already differs per worker and per epoch. Masking on the GPU in the training step avoids the problem entirely.

## 2. Bugs the plan missed

| ID | Severity | Finding | Evidence |
|---|---|---|---|
| **M1** | **Critical** | **The fusion collapses: `fused` is the same vector at every position and does not depend on the packets.** `CrossAttentionFusionA` takes the 64 packet latents as queries and **one** context token as key and value. Softmax over a single key is 1, so every output is `out_proj(v_proj(ctx))`. There is no residual, so the packet latents are discarded. Consequences: (a) the main JEPA loss (`vicreg(pred, target)`) gives **zero gradient** to `temporal_encoder`; (b) the target is the EMA copy of the same context-MLP vector, so the predictor only learns roughly an identity map from visible tokens that are identical copies; (c) the only thing training the packet encoder in Phase 1 is the `align` term (`train_v2.py:73-79`). Any "v1 JEPA vs no-pretrain" comparison is suspect, and the plan's reading of v1's "+5 pts from aligning with the pooled output" probably means "the align term is the only SSL signal". | `model/fusion.py:17-23`, used at `model/netjepa.py:68,77`. `tests/netjepa/test_datasets_v2.py` only checks shapes, so it cannot catch this. |
| M2 | High | **The predictor has no padding mask, no learnable mask token, and one mask per batch.** Mask tokens are pure sinusoidal PE (no `mask_token` parameter). The transformer runs without `src_key_padding_mask`, so it attends to padded "visible" slots. `masked_indices` is a single Python list shared by the whole batch. | `model/predictor.py:19-33`; `train_v2.py:67,70` |
| M3 | High | **The EMA target runs in train mode, so dropout is applied to targets.** `model.train()` (`train_v2.py:62`) puts the `EMAEncoder` copies in train mode, so dropout 0.1 is active on both the target and the align target. | `train_v2.py:62,71,76`; `model/ema.py` |
| M4 | Med | **The EMA schedule is per epoch and hard-coded** to `ema_momentum(epoch)` with defaults 0.99→0.999 over 100 epochs; the config is not used. The plan wants 0.996→1.0 cosine, per step. The EMA copies parameters only (no buffers); this is harmless today because there is no BatchNorm in the encoders. | `training/scheduler.py:4-8`; `train_v2.py:63`; `model/ema.py:14-17` |
| M5 | Med | **VICReg's anti-collapse terms act only on the predictions**, and are computed over the flattened (B×n_masked) tokens. Positional variance alone can satisfy the variance term, so nothing directly stops the encoder from collapsing. The target is stop-grad, which is correct for the invariance term, but the regulariser does not protect the representation the classifier uses. | `loss/vicreg.py:9-27` |
| M6 | High | **The clean, whole-window context leaks into the online view.** `forward_online(degraded=True)` still feeds the clean S/H/B/P (`adapters/v2.py:51-59`). Those are computed from the full 64-packet window (`step6_features.py:193-229`), so the online view sees summaries of the masked packets and the clean timing. Together with M1, this means the "JEPA" task in Phase 1 is effectively "copy a summary of the full flow". | `adapters/v2.py:57-63` |
| M7 | Med | **P_valid means "≥60 s since capture start"**, not "has history" (`valid = (start - cap_start) >= W`), and it is a model input. It encodes the flow's position in the capture, which is a capture shortcut. P also counts DNS/background flows and active-timeout continuation flows as "new flows/s". | `netjepa_prep/v2/step6_features.py:242-258`; `adapters/v2.py:52`; `step8_checks/common.py:23` |
| M8 | High (blocks everything) | **There are no high-confidence app labels.** `configs/domains.yaml` is deliberately empty (`classes: {}`), so Step 5 can only label through the dominance fallback (confidence `low`, `step5_label.py:228-233`). `finetune` requires `high` (`step7_assemble.py:170,188`), so finetune, val and test contain **only Background** flows. Scalers are fitted on Background only (`step7:210-215`), and Phase 2b SupCon is degenerate. | `src/netjepa_prep/configs/domains.yaml`; `step7_assemble.py:170-171,188-190` |
| M9 | Med | **Step 6 computes `t_obs` and then throws it away.** `flow_features` returns it (`step6:231`), but `extract_capture` only keeps `X,X_mask,B,B_mask,H,S` (`step6:279`). The host level needs it for past-only context. | `step6_features.py:231,279-303` |
| M10 | Med | **`merge_pair` does not do what its docstring says.** It overwrites `capture_id` and resets `pkt_idx` (`mixed_capture.py:35-36`), so provenance is lost. The docstring's claim that it "keeps the exact flow-to-original-capture mapping" (lines 11-12) is false. It also aligns the two starts exactly with no random offset (line 32), does not rewrite client addresses (acknowledged in `docs/PREPROCESSING_V2.md:357`), does not remap ports, pairs only 2 test captures, and re-labels through Step 5 with dominance off. With dominance off and empty domains, mixed flows get no app labels. A merged DNS log can also label the other capture's flows (cross-capture DNS join). | `step8_checks/mixed_capture.py:29-44, 47-71` |
| M11 | Low | **The pretrain sampler uses Step 5 labels** (`label_group` app vs other), so the SSL stage sees label-derived information. This is mild, and only on train captures. | `datasets/v2.py:48,101-103` |
| M12 | Low | **Scalers are fitted on the finetune pool and applied to the pretrain pool**, which has a different distribution, especially the share of Background. H, S and P are standardised over all flows, including P rows where P_valid=0 (zeros). | `step7_assemble.py:122-137`; `datasets/v2.py:50-53` |
| M13 | Info | **The tests that would catch M1–M3 are skipped in this environment** (no torch), and they only check shapes. `test_package_boundary.py` forbids torch in `netjepa_prep`, so the host loader must live in `netjepa/`. | `tests/netjepa/test_datasets_v2.py:7`; `tests/test_package_boundary.py` |

Items the task asked about that are fine as they are:
- The sinusoidal PE of masked tokens has the same values as the encoder's PE (`predictor.py:27-28` uses the same function, and the PE is added after `proj` in both). The problem is that there is no learnable mask embedding (M2).
- The EMA excludes `target` params from the optimiser correctly (`train_v2.py:56`).
- Label ids map Background to the last class correctly (`step7:164`).
- Capture-level splits never leak test captures into pretraining (`step7:187`).

## 3. Data plumbing for the host level (Level 2)

**What already exists (enough to build C_i):**

| Need | Where | Status |
|---|---|---|
| host / client id | `flows/<cid>.parquet` and `flows.parquet`: `client_ip`, `client_port` (`step4_flows.py:32-37,207-221`) | ✅ Joinable on `flow_id`. The host key must be `(capture_id or mixture_id, client_ip)`, because client IPs repeat across captures (e.g. PCAPdroid VPN-mode 10.215.x on every 5G capture). |
| flow start time | `flows.start_ts` | ✅ |
| duration, bytes | `flows.duration_s`, `bytes_up/down`, `pkts_up/down` | ⚠ These are **whole-flow** values and leak the future: a context flow that started at t−5 s and runs 10 min reports its final bytes. Use observation-window values instead (S has log bytes up/down and log duration up to `t_obs`), or recompute them up to the anchor time. |
| capture id, source | `features/index.parquet` (`flow_id, capture_id, source, shard, row, n_seq`, `step6:320-321`) | ✅ |
| decision time `t_obs` | computed in Step 6 but **not stored** (M9) | ❌ Must be added |
| all flows of a host (not only pool flows) | `FeatureStore.load()` with no ids loads every Step-6 flow (`store.py:21-43`) | ✅ But `FlowDatasetV2` loads pool flows only (`datasets/v2.py:42-45`). Flows with no sequence packet are dropped by Step 6 (`step6:287`) and have no z. |
| label-free background flag (to exclude DNS/background from context at test time) | `flow_labels.parquet.label_source` (rule-based background, `step5_label.py` rule 1) | ⚠ Usable, but it should be a separate label-free column, e.g. `is_infra_rule`, so the test-time context does not depend on the labelling step. |
| **availability tensor A[64×15]** | **Nowhere.** `grep avail` finds only `pcap_available`. | ❌ It can be derived in the Dataset for free. Real slots come from `X_mask`. TCP flag columns 4-7 and retx/ooo columns 8-9 are N/A for non-TCP (flags are zeroed for non-TCP at `step6:269`, and Step 3 analysis is TCP-only). The proto one-hot (10-14) is always available. A real "fidelity" availability (PCAPdroid VPN mode) would need a per-capture flag from Step 1 or 2. As specified, A is mostly redundant with `X_mask` and the proto one-hot. |

**What must be added:**

1. **Step 6** (about 1 pd): persist `start_ts`, `t_obs` (and optionally `end_ts`) per flow, in the shards or index. Drop `P_valid` from the model inputs, or keep it only for ablation. Bump the schema. Add tests: `t_obs ≥ start_ts`, past-only.
2. **Store** (0.5 pd): `load_flow_meta(ctx)` that joins the index, `flows.parquet` (client_ip, start_ts) and `flow_labels` (rule flag, label, confidence) into one table sorted by host and time.
3. **Host index** (1 pd): for each host, flows sorted by time, plus a CSR neighbour list of candidate context flows for every anchor. The rule must use the target's **decision time**, not its start: take context flow j if `t_i − W ≤ start_j` and `t_obs_j ≤ anchor_i`. Otherwise z_j contains packets from after the decision. This is not in the plan (see §5).
4. **HostBatchDataset + sampler** (2–3 pd), in `netjepa/datasets/`:
   - Sample **(host, time-window) anchors**, not hosts. With roughly 1–2 clients per single-app capture there are only about 50–100 train hosts, so the plan's Hb=64 is close to "every host in every batch".
   - Return K≤32 context flows, T≤8 targets and a `[T,K]` past-only attention mask.
   - Return Fourier(Δt, dur, log bytes) inputs.
   - Implement context dropout, random truncation (cold start) and the empty-context token.
   - Balance by source and capture.
5. **Virtual mixtures in the loader** (2 pd; see §4).

**Can the same z function be used at train and test?** Yes.
- At test time: embed every flow of the test captures (or mixtures) once with `embed(flow)=P(E(flow))`, then gather each C_i. This costs one encoder pass per flow.
- At train time: each step needs Hb·(K+T) flows. With 64·40 = 2,560 flows × 64 tokens × 4 layers × d=128, that is about 1.4e11 FLOPs forward, or about 4e11 with backward. That is roughly 0.1 s per step on a T4-class GPU, and an epoch of about 2–3k anchors is around 40 steps, so seconds per epoch.
- On CPU, which may matter here because this is a Mac and `train_v2.py:177` falls back to CPU (no MPS), the same work is about 10 s per step, or hours per Phase-2 run.
- Cheaper option: compute context z_j with stop-grad, or from a periodically refreshed embedding bank.
- To keep train and test "the same function", context z must come from the **same encoder in eval mode** at both times. Using the EMA encoder for context at train time and the online encoder at test time would create a train/test mismatch. Fix this in the spec.

## 4. Synthetic mixtures: what exists and what is needed

| Plan needs | Exists (`step8_checks/mixed_capture.py`) | Gap |
|---|---|---|
| 2–4 captures, different categories and sources | Pairs of 2, test split only, different class only (lines 47-61) | Needs k-way mixing, a source constraint, a train split, and several mixtures per capture. |
| Common relative start + random offset | Exact start alignment (line 32) | Add a random offset. |
| Client-address rewrite | **None** (known limitation, `PREPROCESSING_V2.md:357`). Step 6 P groups by `client_ip` (`step6:247`), so if the clients differ the "mixture" is just two hosts side by side. | Required. |
| Port remap / collision avoidance | None | Needed if two captures share a (server ip:port, client port) key. Steps 3 and 4 key on (ip,port) endpoints (`step3_clean.py:28-34`, `step4_flows.py:69-70`). |
| Provenance | Lost (capture_id and pkt_idx overwritten, lines 35-36) | Add `orig_capture_id`, `orig_pkt_idx`, and from those `orig_flow_id`. |
| Labels from originals | Re-derived by Step 5, no dominance; DNS can cross-contaminate | Carry original flow labels over through provenance. |
| Re-run Steps 3–6 at train and test | `run_steps(child, [3,4,5,6])` (line 71) | Works per mixture today, since the derived RunContext reads Step-2 packets from the parent. Not needed, as argued below. |

**Key point: virtual mixtures are exact.**
- Step 3's TCP state and duplicate detection, and Step 4's flow state machine, are computed per (src endpoint, dst endpoint) key.
- If client addresses are rewritten to one common value and 5-tuples do not collide, every flow, its packets, flags, X/B/H/S and its label are **identical** to the original. The identifier-invariance test (`tests/netjepa_prep/v2/test_step6.py:101`) already asserts this for X/B/H/S.
- The only thing that changes is the host context: P, which the plan deletes anyway, and the C_i sets.
- So a mixture is: concatenate the flow-meta tables of k captures, add a per-capture time offset, and assign one host key. This costs microseconds in the sampler, can be redrawn every epoch, provenance and labels are free, and the same builder runs at test time.
- One-off validation: extend `merge_pair` with client rewrite, port remap and provenance columns, re-run Steps 3–6 on about 10 mixtures, and assert flow-level equality. About 2 pd.

**Cost of the plan's packet-level approach**, for comparison:
- Steps 3 and 4 are per-packet Python loops. The Step 4 loop core alone measures about 0.5 µs per packet; with Step 3, pandas and parquet, expect about 3–5 µs per packet per core.
- A 2–4-capture mixture of a few million packets (video or cloud gaming) takes about 10–30 s per core.
- 100 mixtures × 5 folds × (train+test) ≈ 1,000 mixtures ≈ 3–8 core-hours, plus about 20–40 GB of duplicated `packets_flow` parquet.
- That is feasible, but it rules out redrawing mixtures each epoch, and Step 4/5 still need the provenance and label carry-over added.

## 5. Plan statements that do not match the code's data or are internally inconsistent

1. **The masking rule cannot be satisfied for many lengths** (checked with `mask_feasibility.py`).
   - The rule: M=1 span for L<12, span = round(U[0.1,0.2]·L), total 25–40%, "resample if outside".
   - For **L ∈ {5,6,7,9,10,11}** the acceptance probability is **0**, so the resample loop never ends. L=8 accepts about 12%.
   - For L ≥ 32 (M=3) acceptance is only about 13–24%. The optional M=4 at L=64 almost never passes.
   - Fix: set span length from the target fraction, e.g. draw the total fraction, then split it into M spans.
2. **"L_i (5–64)" is wrong.**
   - Step 6 keeps flows with ≥1 sequence packet (`step6:147-149`).
   - Only the pretrain pool has a floor (`n_data_pkts ≥ 8`, `step7:187`).
   - Finetune, val and test include L = 1–4, so "≥4 visible tokens" and the L_pkt auxiliary loss in Phase 3 need an L ≥ 8 guard.
3. **X[64×15] is correct**:
   - 10 base columns plus a 5-way `proto_class` one-hot (`step6:157`, `step4:31`), with pure ACKs excluded by default (`preprocessing_v2.yaml:122`).
   - Five of the 15 columns are flow-level constants repeated on every packet.
   - TCP flags and retx/ooo are structurally 0 for UDP.
   - So "A = field observed" is mostly derivable, and `Lin(30→128)` doubles input width for little new information. **A does not exist anywhere**; it must be built in the Dataset.
4. **The other shapes match**: S[20] (22 only with `step6.handshake_rtt: true`), H[26], B[16×4], P[5].
   - The plan never mentions `P_valid`, which today is a model input.
   - The "3 feature tokens from H,S,B" also conflict with the plan's own default of "do not feed H/S/B during pretraining".
   - A single B token needs a sub-encoder over 16 bursts (`BurstEncoder` exists, `adapters/v2.py:22-38`).
5. **The time anchor is undefined.** C_i uses `start ∈ [t_i−60s, t_i)`. But the flow's decision time is `t_obs_i`, and z_j is computed from packets up to `t_obs_j`, which can be later than t_i. The past-only rule must compare `t_obs_j` with the anchor, and `t_obs` is not stored (M9).
6. **The host-batch shapes do not fit the data.**
   - Hb=64 hosts per batch is about the whole training set of hosts.
   - `c: [Hb, T≤8, 128]` from a single set-encoder pass is only past-only if a per-target time mask `[T,K]` is applied. The spec should say so, or define the shape as `[Hb·T, K, 144]`.
7. **"Hierarchical SupCon L_cat + 0.5·L_app": no app-level labels exist.**
   - `labels.json` has categories only (`step7:160-166`).
   - `class_map` keys (netflix, prime, …) are thrown away by Step 1 (`step1_inventory.py:36-39`).
   - Step 1 needs an `app` column. With 1–6 captures per app, L_app is close to a capture-ID objective.
8. **"Delete the raw concat… or turn them into feature tokens."** The plan's own Phase-1 default (no H/S/B) makes the classifier input `[z; γc]` only. This is a big change from v1's best configuration, which leaned on S/H/P. Re-running "v1's best config" in Week 1–2 is a different model from the one the plan builds, so record both.
9. **Mixture recomputation "at train and test with one shared function" fits a loader-side builder**, not repeated pipeline re-runs (§4).
10. **Dataset size assumptions are out of date.** The plan's "~29k flows / 111 captures" and per-class F1 numbers (e.g. online gaming 0.974) are v1 numbers. Locally, v2 has VLC (40 of the 58 Zenodo files) and CG (5) only. The 5G pcaps (432 GB) are needed for live_streaming and online_gaming.

## 6. Work breakdown (person-days, one ML engineer)

| # | Work item | Files | PD | Depends on |
|---|---|---|---|---|
| D0 | Get data: download 5G raw pcaps (432 GB, login), re-download the full VLC record (58 files), run Steps 1–5, write `domains.yaml` from the discovery report, re-run Steps 5 and 7; plan's Week-0 checks | configs, `domains.yaml` | 4–7 (+ download time) | — |
| D1 | Add an `app` column to the manifest (keep the matched class_map key) | `step1_inventory.py`, tests | 0.5 | — |
| F1 | Per-sample span mask sampler (a version that can always be satisfied), index tensors and pad masks, collate function, GPU option | new `netjepa/training/masking_v3.py` | 1.5 | — |
| F2 | Encoder that gathers visible tokens after per-index PE; tokenizer with A; feature tokens (optional) | `model/encoders.py` (new class), `datasets/v2.py` (A) | 1.5 | F1 |
| F3 | Narrow predictor (64-d, 2 layers), learnable mask token, pad masks, per-sample target positions | `model/predictor.py` (new class) | 1 | F1 |
| F4 | "Invisible drop" plus timing augmentation on the context view only; `worker_init_fn` | `datasets/augment_v2.py`, `datasets/v2.py`, train script | 0.75 | F1 |
| F5 | Shared attention pool P, L_flow, SIGReg, VICReg/EMA-only ablations; EMA target in eval mode; per-step cosine momentum | `model/h2_flow.py` (new), `loss/sigreg.py` (new), `training/scheduler.py` | 2 | F2, F3 |
| F6 | Phase-1 trainer and config; remove fusion, context encoder and raw concat from the embedding path; `embed()` API | `scripts/train_h2.py` (new), `configs/h2.yaml` | 1.5 | F5 |
| F7 | Unit tests: perturbing masked packets leaves the context output bit-identical; target ids match across views; `tgt_idx < L_i`; workers differ; fusion/pool gradient reaches the encoder (catches M1); torch CI environment | `tests/netjepa/` | 1.5 | F2–F6 |
| F8 | Honest baseline: (a) v1 config with M1–M3 fixed, (b) as-is, on v2 data | — | 1–2 | D0, F6 |
| H1 | Step 6: store `start_ts`, `t_obs`, label-free infra flag; drop or ablate P_valid; schema and tests | `step6_features.py`, `store.py`, tests | 1 | — |
| H2 | Flow-meta loader and host index (CSR past-only neighbours by `t_obs`) | `netjepa_prep/v2/store.py` (numpy only), new `netjepa/datasets/host_index.py` | 1.5 | H1 |
| H3 | HostBatchDataset and anchor sampler (K, T, time masks, Fourier inputs, dropout, truncation, empty token, source/capture balancing) | new `netjepa/datasets/host_v3.py` | 2.5 | H2 |
| H4 | Virtual mixtures (k=2–4, category/source constraints, offsets, host rewrite, provenance, label carry-over, purity per target) for train and test | `host_v3.py`, new `mixtures.py` | 2 | H3 |
| H5 | Packet-level equivalence check: extend `merge_pair` (client rewrite, port remap, provenance), run Steps 3–6 on about 10 mixtures, assert flow equality; fix M10 | `step8_checks/mixed_capture.py`, tests | 2 | H1 |
| L1 | Set encoder S_ψ (time-masked), host predictor q_ω(c, Fourier τ), GRL source/capture heads, gate γ | new `model/h2_host.py` | 2 | F5 |
| L2 | Phase-2 trainer (flow encoder frozen for 20 epochs, then joint; L_host; SIGReg on [z;c]) | `scripts/train_h2.py` | 2 | L1, H3 |
| L3 | Test-time pipeline: embed all flows, build contexts, output `[z; γc]`, purity bins, capture/source probes on embeddings | `scripts/eval_h2.py` | 1.5 | L2, H4 |
| P3 | (Beyond Week 6) Hierarchical SupCon, kNN plus prototypes, open set τ95, ACC/EMQ quantification, external ITC set ingest | — | 8–12 | L3, D1 |

Subtotals: data 4.5–7.5 pd; flow-level fixes (F1–F8) about 11–12 pd; host plumbing and mixtures (H1–H5) about 9 pd; host model and training (L1–L3) about 5.5 pd.
**Through the end of Phase 2: about 30–34 pd**, i.e. 6–7 working weeks for one person, not counting debugging of training dynamics.

**Critical path:**
1. D0 (labels and 5G data) → F8 baseline. Nothing can be evaluated without labelled flows.
2. In parallel: H1 → H2 → H3 → H4 → L2 → L3. This is the longest code chain, about 12 pd.
3. In parallel: F1 → F2/F3 → F5 → F6, which feeds L1 and L2.
The code tracks can overlap. D0 cannot be skipped: until `domains.yaml` is filled and verified, every flow-label metric is undefined.

## 7. Timeline verdict

- **"Week 1–2: fix bugs 1–4 and the path mismatch, record the honest baseline."**
  - The code part is realistic (F1–F7, about 10 pd), provided M1–M3 are included, which the plan does not list.
  - The baseline part is **not realistic in Week 1–2**. It depends on D0: v2 has never been run on real captures, `domains.yaml` is empty, and the 5G pcaps (432 GB, login required) are missing. A real baseline lands around Week 2–3 if downloading and labelling start on day 1.
- **"Week 4–6: mixture generator + Phase 2."**
  - Realistic **only with loader-side virtual mixtures** (H3–H4, L1–L3, about 10–12 pd) plus the Step-6 metadata (H1–H2).
  - Following the plan literally, with packet-level merges re-run through Steps 3–6 at train and test, adds the M10 provenance, address and port work, label carry-over, compute and storage, and loses per-epoch redraws. That is about 1 extra week, so Week 4–7.
  - Expect 1–2 more weeks of tuning before the host-context results are trustworthy.
- **Overall:** about 6–7 person-weeks of engineering to reach the end of Phase 2, against the plan's 6 calendar weeks. That only works for a single engineer if data acquisition runs fully in parallel from day 1 and nothing slips. Plan for 8 weeks to the end of Phase 2, and 11–12 weeks to the paper-1 grid, not 10.

## 8. Top risks

1. **Labels and data (blocks everything).** Empty `domains.yaml` means no high-confidence app flows. The 5G source is missing, so 2 of the 8 classes are missing, and the source confound grows. The flow-label quality from SNI/DNS rules has never been audited on real data.
2. **The v1 conclusions behind the plan may not hold (M1).** The v1 JEPA loss never trained the packet encoder, so "JEPA helps" and "aligning with the pool gives +5" need re-checking before Phase 1 is framed against v1.
3. **Host context is a shortcut by construction.** The number of context flows, flow rate and empty-context frequency differ strongly by class (web: many flows; VoD and gaming: few). Mixtures, context dropout and GRL reduce this but do not remove it. Context-size and purity bins must be reported.
4. **Too few hosts.** About 1–2 clients per capture and roughly 50–100 train hosts make Phase 2 statistically thin. The GRL capture head has as many classes as there are captures. With single-app captures and no mixtures, the context carries the label.
5. **Future leakage in context features.** Whole-flow bytes and duration from `flows.parquet`, and z_j computed past the anchor time, leak the future unless the `t_obs`-based rule (H1–H2) is enforced and tested.
6. **Compute and environment.** There is no torch in this environment and the tests skip. The Mac has no MPS path, and CPU training of Phase 2 takes hours per run. The ablation grid is only cheap on a GPU.
7. **Masking spec bug.** Implemented as written, the sampler hangs on L ∈ {5–7, 9–11} (pretrain flows of length 8–11 are common).
