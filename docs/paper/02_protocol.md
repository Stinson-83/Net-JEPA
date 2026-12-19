# 2. Evaluation protocol (draft)

**Inputs.** Models see packet sizes (IP total length), directions, inter-arrival gaps, TCP flags and
a protocol class per packet, plus per-flow statistics. Never: addresses, ports, server names, DNS,
payload bytes, TTL, retransmission or handshake timing, time since capture start, or any capture or
source identifier. Labels may use server names and DNS answers; features may not.

**Splits.** Three folds grouped by capture (web site, game), stratified by app × source, generated
once and frozen with a hash before any model was trained [S0e.1]; regenerated once after the round-2
label fixes, again before any model [S0b2.8]. App units with fewer than three groups go to a
leave-one-group-out table instead [S0b2.9].

**Label floor.** An app unit with fewer than 30 labelled training flows in some fold is reported
but left out of primary macro-F1. This removed Roblox (0 / 29 / 29) and Spotify (13 / 7 / 15)
[S1L.5], leaving three primary classes: video conferencing, video on demand, web browsing. Decided
before any model was trained.

**Probes on every table.** Source probe (which dataset), capture probe (which capture, within a
class) and OS probe, each on the representation being evaluated, with GBDT and kNN on the same
folds as reference rows.

**Pre-registration.** Three primary comparisons, Holm-corrected, two-sided paired bootstrap over
test groups (10 000 resamples), TOST equivalence with a ±5-point margin for nulls:
P1 cheap (learned) context vs none on same-source mixtures; P2 Net-JEPA kNN vs GBDT; P3 Net-JEPA
pretrain + fine-tune vs the same architecture from scratch. Changes after registration are dated
in `docs/preregistration.md` with reasons (label floor, robustness check, P dropped, P1 restricted
to learned context).

**Power, stated up front.** Assuming a per-group SD of 0.10 the minimum detectable effect was 5.5
points (Holm worst case) [S0b2.10]. The measured per-group difference SDs were larger, 0.148–0.182
in Stage 1 [S1.16] and 0.225 / 0.354 for Net-JEPA kNN / fine-tune vs GBDT in Stage 3 [S3.8], which
raises the MDE to 8–10 points [S1.8], [S1.17]. Most nulls are therefore expected to be inconclusive.

**Two kinds of interval.** The primary test bootstraps test groups of the frozen folds, so it
ignores the variance from which captures were in the training set. The pre-registered robustness
check reruns P2 and P3 on 5 split seeds × 3 folds with the Nadeau–Bengio corrected t-test (df 14),
which includes it. For P2 the frozen-fold CI is [−0.203, +0.016] [S3.6]; the corrected CI is
[−0.286, +0.221] [S4.1]. For P3, [+0.000, +0.051] [S3.7] against [−0.081, +0.105] [S4.1].

**Exploratory work** touches only validation pools and is pre-declared in the log before running
(Stage 4 grid; Stage 5 transfer).
