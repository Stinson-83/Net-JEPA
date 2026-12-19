# Context without shortcuts: an honest evaluation of metadata-only encrypted app classification

Working draft of a measurement paper. **Every number cites its id in `docs/results_log.md`**
(e.g. [S3.6]); no number appears here that the log does not hold. Where the log has no number for
something, the text says so in words, with no figure.

## Outline

0. **Abstract and introduction** (`00_intro.md`): claim, contributions, what we do not claim.
1. **(a) Shortcut catalogue** (`01_shortcuts.md`): five capture and feature artefacts that let a
   classifier score without learning the application, each with its probe before and after the fix.
2. **(b) Evaluation protocol** (`02_protocol.md`): capture-grouped frozen folds, source / capture /
   OS probes, label floor, pre-registration with Holm and TOST, power, frozen-fold bootstrap vs
   Nadeau–Bengio.
3. **(c) Results: GBDT vs self-supervised methods** (`03_results.md`): Stage 3 table, P1–P3 as
   registered and their outcomes, robustness check, Purdue within-source, exploratory arms.
4. **(d) Host context** (`04_context.md`): label-set oracle ceiling and its dependence on the
   mixture recipe, what cheap context recovers, and host statistics P costing accuracy.
5. **(e) Cross-source transfer** (`05_transfer.md`): VC-vs-other between VLC and Purdue with false
   positives counted; the degradation-invariance test.
6. **(f) Limitations** (`06_limitations.md`).

## Status
Drafts of all sections (0, a–f); (e) uses the Stage 5 transfer table [S5.1–S5.6]. Figures are not drawn yet.
