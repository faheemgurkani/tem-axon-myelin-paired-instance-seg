# 07 — Research plan: hypotheses, decisions, next tasks, log (plan v2, updated 15 Nov 2026)

**Rules for this file:**
- Every decision (D-xx) and task (T-xx) has an ID.
- When an outcome differs from its expectation, write it in the **Log** and update the decision. Never silently edit an expectation.
- Cite the IDs in commit messages.
- Time budget: 10 working days. Days 0–5 are done.
- From 15 Nov, the order of work, the gates and the to-do list live in the owner's local `PLAN.md` (not committed). This file keeps the record: hypotheses, decisions, task definitions, risks and the log.







<!-- toc -->
**Contents**

- [1. Question and contributions](#1-question-and-contributions)
- [2. Hypotheses](#2-hypotheses)
- [3. Decision register (compact)](#3-decision-register-compact)
- [4. Tasks](#4-tasks)
- [5. Risks and open questions](#5-risks-and-open-questions)
- [6. Log (condensed; the full history is in git)](#6-log-condensed-the-full-history-is-in-git)
- [7. Decision records (full rationale; Phase 0, 15 Nov 2026)](#7-decision-records-full-rationale-phase-0-15-nov-2026)
  - [7.1 D-28: GPU budget, released in tranches](#71-d-28-gpu-budget-released-in-tranches)
  - [7.2 D-29: H5 adopted and pre-registered](#72-d-29-h5-adopted-and-pre-registered)
  - [7.3 C4: TEM2 label completeness, checked](#73-c4-tem2-label-completeness-checked)
  - [7.4 Phase 0b decisions (15 Nov 2026)](#74-phase-0b-decisions-15-nov-2026)
  - [7.5 D-34: H7 and H8 rules, and the design checks behind them (15 Nov 2026)](#75-d-34-h7-and-h8-rules-and-the-design-checks-behind-them-15-nov-2026)
  - [7.6 D-35 and D-36: C3 methods route, H9 rule, budget and compute map (15 Nov 2026)](#76-d-35-and-d-36-c3-methods-route-h9-rule-budget-and-compute-map-15-nov-2026)
<!-- /toc -->

## 1. Question and contributions

**Question:** in paired axon–myelin instance segmentation of TEM, how much fiber-level error comes from each source, once annotation noise is accounted for?
- **(a) selection:** which fibers count;
- **(b) separation/pairing;**
- **(c) boundary placement.**

And does a decoder that is nested by construction remove (b)?

| ID | Contribution | Status |
|---|---|---|
| **C1** | Error-decomposition evaluation: pairing-correctness metric, FP/FN taxonomy, oracles, repeat-annotation agreement from overlapping tiles, recall-vs-g-MAE gaming curve and a PQ-style g-quality metric, g-definition sensitivity; plus the protocol's effect on the endpoint (H7) and on models (H8) | Core built and run (days 2–5). Remaining: T-16′, T-20, T-23 (H7), T-22 (H8), H6. Status 15 Nov: stronger; selection is protocol-specific (ours ≈ 4.2% skipped vs ≤ 0.3% elsewhere) |
| C2 | Nested-by-construction decoder (instance-first, part-second) | **Not built:** H1 = NO-GO. Could return via H5 |
| **C3** | Learning with incomplete fiber annotation. **Proposed redesign (15 Nov):** a fiber-level SAR selection model (missed normal / protocol-excluded / not a fiber) gating a soft ignore in the B1 recipe | The methods opening: no method anywhere models *why* objects are unlabelled. Mechanism is prior art (nnU-Net ignore, LNQ, SAR-PU). Claimable: the instance-level selection model, overlap-tile capture–recapture, the first appearance-dependent omission benchmark in EM. Primary test: TEM1 benchmark (T-24/H9, proposed); H3 (18 fibers) secondary. ≈ 1 in 3 for a methods paper |

## 2. Hypotheses

| ID | Statement and decision rule | Status |
|---|---|---|
| **H1** | On B1, the separation oracle gains ≥ 0.03 F1@0.5, **and** ≥ the selection-oracle gain, **and** separation is ≥ 30% of errors → GO (build C2) | **NO-GO** (13 Nov): −0.001 / +0.016 / 0.6% |
| H2 | C2 cuts (merge + split + gap FP) by ≥ 30% vs B1 and AxonPath, with Dice within B1's CI | Moot: B1 already has 2 such errors in 1,619 fibers |
| **H3** | C3 raises recall on overlap-disagreement fibers (labelled in one tile, background in the other) by ≥ 10 points, with no official metric outside B1's CI | Open (T-15′) Evaluation rule added 15 Nov (D-34): judge C3 only on fibers known to be real (overlap disagreements; thin fibers on outside sets, H8), never on official precision alone ("observed-label illusion", Parikh 2026) **Power (15 Nov audit):** the overlap-disagreement set is only **18 fibers** (FP 7 + FN 11, [05](05-results.md) §2), so H3 is reported as secondary; the proposed TEM1 controlled benchmark (T-24) is the primary known-positive test if adopted |
| H4 | The method ranking is the same on ASTIH TEM1 | Open. T-17 reproduced ASTIH's TEM1/TEM2 numbers (D-38); no method ranking run yet. **Re-registered 25 Nov with a numeric rule (D-49, §7.8), before any TEM1 score of AxonPath or Cellpose+B1 exists.** **Fails (25 Nov):** the F1 order reverses on TEM1 (AxonPath 0.961 > B1 0.945 > Cellpose+B1 0.942); the g-MAE order reproduces with every CI excluding 0. `05-results` §12.4 |
| **H5** *(post hoc, 13 Nov, NOT pre-registered)* | Grouping and ring topology drive g-ratio error. Evidence: O-sep −42% g-MAE; instance-first grouping beats the watershed by 0.0046 g; broken rings carry 56% of g error | **Pre-registered 15 Nov (D-29)** as H5a (O-sep cuts g-MAE ≥ 25%), H5b (topology carries it) and H5c (frozen post-processing captures ≥ 50% of O-sep's gain within F1/recall guards). Confirmed **only** on the 213 non-dev images via T-21; dev values are not evidence. Full rules in §7.2 **Result (19 Nov, 213 non-dev):** H5a holds (−52.7%), H5b holds (25% / 49% / 62%), **H5c fails** (27.7% of O-sep's gain; guards pass) → Gate 3a: C2-for-morphometry candidate, owner budget decision (`05-results` §10) |
| **H6** *(pre-registered 15 Nov, D-31, before any TEM1 prediction exists)* | Selection errors track label incompleteness. On TEM1, which the completeness audit shows is near-complete (u 0.6% vs ours 5.1%), the selection share of errors is small. **H6a:** on `sub-nyuMouse26` with ASTIH's released TEM1 model + ADS post-processing, scored at IoU 0.5, strict selection share (unlabelled_real) ≤ 5% **and** broad share (unlabelled_real + other_bg) ≤ 39% (half of B1's 78.9% on ours). **H6b:** the modal TEM1 FP class is not unlabelled_real. **H6c (TEM2, added 15 Nov after its audit, before any TEM2 score):** the same two thresholds on TEM2's external test set. Prerequisite: T-17 reproduces ASTIH (±0.01 Dice, ±0.03 F1) on each dataset | Open. Full rule in §7.4. **Limitation (15 Nov):** the leakage-free TEM1 test mouse looks control-like (proxy), so a TEM1 pass speaks mainly for healthy tissue. The earlier informal H6 ("high on TEM1, low on TEM2") was **withdrawn before any data**: the audit reversed its premise. **Result (16 Nov):** TEM1: H6a holds at ds 4 (strict 0%, broad 33%) but strict is 9.5% at ds 3; H6b holds (top FP class split_piece). TEM2: H6c holds (strict 0/14, broad 7%). B1 zero-shot broad share 3–11% on all four outside sets vs 79% on ours (`05-results` §9) |
| **H7** *(added 15 Nov, D-34; C1)* | The labelling protocol biases the morphometric endpoint. **Two-sided.** H7a: including the expert-confirmed skipped fibers shifts mean per-fiber g by \|Δ\| ≥ 0.03. H7b: the protocol under-counts myelinated fibers by ≥ 5%. H7c: it changes the share of fibers with g > 0.85 by ≥ 2 points (absolute) | Planned (T-23). **Feasibility caveat written before any data:** Δ mean g ≈ p·(g_skipped − g_labelled); at p ≈ 5% H7a needs a g difference ≈ 0.6 and will almost surely fail. It is kept to report honestly; H7b/H7c are the better-powered readouts. "Masks disease" needs per-image condition (A2). Full rule §7.5 |
| **H8** *(added 15 Nov, D-34; C1, + C3 outside test)* | Training on selective labels creates a hidden stratification. On near-complete outside data, B1's recall gap (thin-myelin minus normal fibers) is worse than a reference model trained on complete labels. Holds if (gap_B1 − gap_ref) ≤ −0.10 with a mouse-bootstrap CI below 0 | **HOLDS (18 Nov):** gap_B1 − gap_ref = −0.178 [−0.258, −0.138], 8 held-out TEM1 mice (B1 −0.196, reference −0.018). Confound: B1 out of domain on TEM1; T-24 is the clean test (`05-results` §9). *Original plan:* (T-22). Tests **thin-myelin** fibers only (outside sets also exclude degenerating rings). The reference must be leakage-free and see thin fibers, so it needs a TEM1 fold holding out the remyelinating-like mice (≈ $8, reserve). Full rule §7.5 |
| **H9** *(pre-registered 15 Nov, D-35; C3)* | On the TEM1 controlled two-part omission benchmark (T-24), the fiber-level selection-gated soft ignore (R4) beats **both** hard ignore (R2) and the random-ignore control (R3) on normal-fiber recall against protocol truth (paired mouse-bootstrap 95% CI of each difference > 0), **and** its protocol-violation rate is ≤ the naive arm's (R1) + 0.05. Official metrics never decide | **Fails (24 Nov, T-24 pilot).** R4 − R2 = −0.013 [−0.020, −0.005] (hard ignore is *better*); R4 − R3 = +0.003 [−0.002, +0.007]; violation(R4) − violation(R1) = +0.076 > 0.05. All three conditions fail. Per the rule, R5–R7 (tranche C) do not run. 05-results §11 |
| **H10** *(pre-registered 24 Nov, D-47, before any round-2 training; C3)* | After correcting the selection model (D-44–D-46), on the same T-24 benchmark: **H10a** the oracle arm R6 (ignore exactly the missed normals) buys more recall than the R1–R2 line at its own violation rate (frontier excess E > 0, mouse-bootstrap CI lower bound > 0, and E > the replicate noise N = \|E(R1b)\|); **H10b** (primary method) the PU-corrected soft weights R4b: E > 0 (CI), E(R4b) − E(R3) > 0 (CI) and E > N; **H10c** (secondary) the PU-gated hard ignore R4h: the same. Each verdict must also hold with R1b as the line's low end. Full rule §7.7 | **Fails, all three (24 Nov, T-26).** E(R6) = +0.002 [−0.005, +0.010] (the oracle itself does not beat the line; N = 0.002); E(R4b) = +0.001 [−0.007, +0.009], minus E(R3) [−0.012, +0.003]; E(R4h) = −0.001 [−0.012, +0.011], minus E(R3) [−0.015, +0.003]. Same verdicts with R1b as the low end. Per the rule: C3 as a methods paper is dropped; T-24 goes into C1 as a benchmark result (D-48). 05-results §11.2 |
| **H11** *(pre-registered 26 Nov, D-50, before any training; C1, reviewer gap G1)* | "Selection dominates" is not specific to nnU-Net. A second model family trained on our labels (Cellpose-SAM fine-tuned, fiber and axon instance models paired by containment) shows **H11a** selection-dominated errors on the 53 dev images and **H11b** the same thin-fiber stratification on held-out TEM1 mice. Full rule §7.9 | **H11a fails; H11b holds (27 Nov).** CP-FT broad selection 20.5% [11.1, 29.1] of 322 errors, separation 0%, 79.5% missed GT fibers (precision 0.954, recall 0.842, F1 0.894). TEM1 gap_CP − gap_ref = −0.169 [−0.251, −0.129]. `05-results` §13 |

## 3. Decision register (compact)

| ID | Decision | Status / outcome |
|---|---|---|
| D-01 | Evaluation-first; the method is conditional on H1 | Applied |
| D-02 | Primary data = challenge train set; external = ASTIH TEM1 (published reference); AxonPath data deferred | Applied; TEM1 pending (T-17) |
| D-03 | Splits by overlap group, stratified by density; dev = fold 0 of 5; final numbers on 3-fold | Done; frozen |
| D-04 | Score full images, never tiles | Applied |
| D-05 | Label 1 = ignore everywhere; predictions ≥ 50% on label 1 are ignored | Applied |
| D-06 | Equivalent-circle g; one-to-one matching at IoU > 0.5 | Applied |
| D-07 | HD95 = max of directed P95, per image and compartment, in nm; empty side → 10,936 nm | Applied |
| D-08 | Always report recall next to g-MAE | Applied |
| D-09 | B1 = nnU-Net 2D, labels {0, 1 axon, 2 myelin, 3 ignore}, shared watershed. Plans ResEnc-L if ≥ 24 GB VRAM, else ResEnc-M | ResEnc-M (L4, $10 budget) |
| D-10 | Training length | Revised to **150 epochs + early stopping, 7 GPU-h cap** after the timing run (250 would cost ≈ $12). Outcome: ran 150/150, ES never fired, best epoch 134, $7.69 |
| D-11 | One shared semantic→instance pairing (component-seeded −EDT watershed) | Done; R1 shows it is lossless on perfect pixels |
| D-12 | B3 = Cellpose-SAM on filled fibers at ×1/6 | Fine-tune not run (D-26) |
| D-13 | AxonPath zero-shot at 8 nm/px; inner cylinder → axon | Done; with axon fallback |
| D-14 | Oracles define the error decomposition | Done |
| D-15 | GO/NO-GO strictly by the H1 rule on day 5 | Applied |
| D-16 | C2 architecture: shared encoder; heads for filled-fiber foreground, fiber SDT, inner/outer part | Not built |
| D-17 | g-ratio loss and containment loss are ablations only | Unchanged; may matter under H5 |
| D-18 | C3: in training labels, ignore high-confidence unlabelled ring candidates (closed dark band ≥ 85%, d ≥ 300 nm, not a gap, out-of-fold B1 fiber probability ≥ 0.9) | **Check first:** the candidate detector misses thin-myelin fibers ([05](05-results.md) §5) |
| D-19 | Augmentation: per-image z-score, brightness/contrast/gamma, illumination gradients, noise σ 7–22, black corners, flips/rot90 | nnU-Net defaults used for B1; custom augmentation not yet added |
| D-20 | No edge snapping | Applied |
| D-21 | Training-label cleaning: 47 orphans + 296 defect fibers → ignore (train only) | Done |
| D-22 | Cluster bootstrap over overlap groups; paired differences | Applied |
| D-23 | Deferred: dual-radius head, SSL pretraining, μSAM, AxonPath data conversion, test pseudo-labels, any submission | Deferred |
| D-24 | B1 trains on 896×1152 patches, batch 3 (`2d_bigpatch`) | Done. Fallback (default-patch ablation) not triggered: the Dice shortfall is selection |
| D-25 | Overlap groups v2 (22 groups / 52 images); splits regenerated before training | Done. An overlap found later → report it, don't re-split |
| D-26 | T-10 reduced to Cellpose-SAM zero-shot + B1 split ($10 budget) | Done |
| **D-27** | **H1 = NO-GO → branch C1 + C3**; no C2 on the strength of H1 | 13 Nov. Revisit only if the owner pre-registers H5 |
| **D-28** | GPU budget: $60 ceiling including the $8.16 spent, released in tranches. A ≈ $23 (cap $26) T-21; B ≈ $15.4 (cap $17) C3 pilot with 2 arms; C ≈ $15.4 (cap $17) C3 full; ~$12 reserve. Each tranche opens on a gate; C2 is outside it | 15 Nov. The earlier "pilot ≈ $8" costed one arm only. T-15′'s dev-only cheaper variant is ruled out: B1's dev model has seen the training images, so its probabilities there would bias the ignore masks |
| **D-29** | H5 adopted and pre-registered. Metric: equivalent-circle g, matching IoU > 0.5, paired cluster bootstrap. H5a: O-sep Δg-MAE ≥ 25% relative, CI excludes 0. H5b: defective fibers ≤ 35% of fibers but ≥ 40% of \|g err\|, and ≥ 50% of O-sep's reduction. H5c: post-processing tuned on dev and frozen captures ≥ 50% of O-sep's gain, ΔF1@0.5 and Δrecall lower CI ≥ −0.005. Gate 3a: H5a fails → reject; H5a+H5c → measurement finding, no C2; H5a only → C2 candidate (new budget) | 15 Nov. Amendments only before any T-21 prediction exists, with a logged reason |
| **D-30** | AxonPath CC TEM approved as an external dataset (T-17 item 7): download and check now, score only after Gate 0. AxonPath's own model is **never** scored on it (tile-level training split) | 15 Nov (engineer, delegated) |
| **D-31** | H6 rewritten from the completeness audit (TEM1 near-complete, ours selective) and pre-registered as H6a/H6b. TEM2 rule deferred until full-image TEM2 is audited | 15 Nov. Premise reversal logged in §6 and §7.4 |
| **D-32** | B4: primary per-fiber g = equivalent-circle D_A/D_F (challenge = ADS default). Also report D_A and D_F errors; population summaries use the g' cline (D_A-on-D_F slope with intercept), never mean g or a regression of g on diameter (Gow 2026); bin by fiber diameter; with/without oblique fibers. Yardstick (B5): smallest meaningful group shift ≈ 0.03, disease 0.05–0.10 | 15 Nov. Evidence: `docs/research_notes/Phase 0b evidence/02_gow_g_ratio.md`, `06_g_effect_sizes_B5.md` |
| **D-33** | Blind expert review: T-20 (61 `unlabelled_real` + 40 `other_bg`) and the completeness-audit candidates (159), 260 items in one shuffled packet. Pass rules fixed before rating: T-20 ≥ 70% real (expert); κ ≥ 0.6 between expert and owner; ours ≥ 70% real; each external ≤ 25% real (else that dataset's H6 run waits for a re-check) | 15 Nov. Protocol: `docs/research_notes/Phase 0b evidence/10_expert_review_protocol.md` |
| **D-34** | Integrate the validated gap findings into the plan (owner instruction 15 Nov). **Adopted:** H7 (protocol bias on g and counts, two-sided, T-23), H8 (hidden stratification on outside data with a complete-label reference arm, T-22; also C3's outside test), C3 evaluation on known positives only. **C1 add-ons:** PQ-style g-quality metric (cite PQ), "repeat-annotation agreement" wording for the overlap ceiling, and the lower-bound note on the selection share. **Gate 1 option only:** an abnormal-fiber class (prior art Zepf 2023, Parikh 2026, MicroStructFormer). **Dropped:** the SIPAIM-winners test. Corrections: TEM1 is near-complete, not selective; Parikh is an arXiv preprint (NeurIPS unconfirmed); Chuter is a journal paper | 15 Nov. `docs/reports/Overlooked gaps validation.md` + §7.5 |
| **D-35** | **C3 methods route adopted** (owner, 15 Nov): fiber-level SAR selection-gated soft ignore in the B1 recipe; TEM1 controlled benchmark T-24; H9 pre-registered; t_k from B1 zero-shot (leak-free); T-20 as the anchor of a(x); r swept 0.88–0.96 | 15 Nov. §7.6 |
| **D-36** | **Budget ceiling raised to $75** (owner, 15 Nov), enforced as the Modal workspace usage limit ($75, set 15 Nov). Tranches re-planned to fit, caps included; **compute map: every non-GPU step runs locally on the M4, Modal only for GPU training and inference** | 15 Nov. §7.6 |
| **D-37** | **AlphaGenome 2 check: two ideas adopted, the rest rejected** (owner agreed, 16 Nov). **(1) A per-image "condition" term in C3's CPU selection model:** a per-image (or per-overlap-group) random effect on the skip rate, implemented as a hierarchical logistic or beta-binomial term. Justified by the unlabelled-candidate rate being 2.2× over-dispersed after controlling for background area, density and median g. Re-fit on expert-confirmed fibers after T-20, because part of the dispersion may be detector behaviour. **(2) An image "fingerprint" for analysis only (T-25):** averaged per-image features, clustered as a proxy for the missing condition metadata (A2), to stratify H7, H8 and H6 interpretation. **Calibration rule for t_k:** mirroring TTA plus temperature scaling fitted on dev; a fold ensemble only on images no fold saw (TEM1, challenge test), never on our training images (leakage). **Novelty gate a(x):** the features must come from the same pipeline for labelled fibers and candidates; the threshold is tuned on T-20 or the 18-fiber addendum. **Rejected:** FiLM or adaptive-norm conditioning of the network, distillation, zero-shot protocol transfer. Not claimable as novelty | 16 Nov. [note](../research_notes/AlphaGenome%202%20applicability/00_check.md) §3, §6 |
| **D-38** | **T-17 gate (TEM1) judged passed through ASTIH's own code path** (research engineer, 16 Nov). Dice reproduces exactly (0.9744 / 0.9243 vs 0.974 / 0.924). F1 0.791 reproduces only when ASTIH's `evaluate_models.py` is run as written: masks read as `cv2.imread(...)[None]` are (1, H, W), so `get_watershed_segmentation` writes each centroid seed over a whole image row. Run that way, our code gives F1 0.792 / precision 0.748 (published 0.791 / 0.747); with point seeds it gives 0.905. The D-31 gate (±0.03 F1) is therefore met by the as-run path, and the evaluator is validated. **Consequences:** (1) ASTIH's published TEM1 instance numbers are understated by an evaluation artefact, not model error; also 91 of 615 predicted instances are axon-only specks (median 1 px) counted as FPs there. (2) H6 is run with the correct point-seed watershed, its rules unchanged. (3) Don't cite 0.791 as TEM1 difficulty. (4) Telling the ASTIH authors is the owner's call (outward action). TEM2's gate is checked the same way when its model is downloaded | 16 Nov. `scripts/run/phase2_t17_h6.py`, `results/phase2/t17_h6_TEM1.json` |
| **D-39** | **TEM1 reference trained at a fixed 150 epochs, no early stopping** (research engineer, 16 Nov): `nnUNetTrainer_150epochs_ckpt10`, B1's recipe, so no training choice uses the held-out test mice. B0 cap raised $9.5 → $12 by the owner for it | 16 Nov; run done 17 Nov, H8 holds (§6 18 Nov) |
| **D-40** | **Gate 3a: C2 for morphometry deferred** (owner, 19 Nov). H5a/H5b hold but H5c fails (27.7% < 50%), which makes C2 a candidate. Not funded: $34.77 left vs C3 caps $32.3. H5 goes into C1 as a measurement finding (ring topology drives g error; a free rule fixes 28%). Revisit only if C3's tranches leave money or the budget grows | 19 Nov. `05-results` §10 |
| **D-41** | **C3 CPU preparation starts before Gate 1; GPU only after the owner confirms** (owner, 19 Nov). Tranche B's own conditions (B0 done, H9 fixed) are met and the pilot runs on TEM1, independent of the expert; PLAN.md had it 'after Gate 1'. All local work (candidate masks, selection model, weight maps, soft-weight trainer test) proceeds; before any tranche-B GPU run, a timed cost goes to the owner | 19 Nov |
| **D-42** | **T-24 operational choices, fixed before any T-24 label or candidate is built** (research engineer, 19 Nov; §6 19 Nov has the full list). H9's parameters (§7.6) are unchanged; this fills what §7.6 left open: fiber unit, side-information sizes (second draw 136, expert subset 101 = T-20's size), candidate source (D-18 holes ∪ unmatched B1 instances), t_k calibration (Platt on the expert subset), a(x) features, R3 construction, R4 storage (weight channel), no per-image random effect in T-24 | 19 Nov |
| **D-43** | **Two T-24 build corrections, made after inspecting the selection model's inputs and before any arm was preprocessed, uploaded or trained** (research engineer, 19 Nov). (1) R4's weight uses q = t·(1−a): t and a are fitted on unlabelled candidates, so D-35's population formula t(1−a)(1−r)/(1−t(1−a)r) conditioned on "unlabelled" twice (mean q for missed normals 0.017, i.e. R4 ≈ R1). Same posterior, single conditioning. (2) R3 places footprint-shaped ignore regions on free background outside the candidates until each image matches R2's pixel count (whole-footprint relocation reached only 67% of the budget) | 19 Nov. §6 19 Nov |
| **D-44** | **PU normals for the selection model** (research engineer, 24 Nov, after the H9 audit). Round 1 learned "normal" from the expert subset's 17 normal fibers although 3,278 B1 instances sit on still-labelled fibers; random omission makes missed normals a random sample of normals, so the labelled fibers are valid "normal" examples (they carry the ~3% labelled stratum fibers, as real data would). This is the PU logic D-35 named but round 1 did not implement | 24 Nov. §7.7 |
| **D-45** | **Selection-model form:** gradient-boosted trees (depth 3) on the round-1 features plus two-sided band terms ((g − 0.75)², max(ecc − 0.8, 0)), balanced classes, prior shift to π = 0.817 (stratum share among the expert subset's real candidates). Round 1's linear model could not express the two-sided stratum | 24 Nov. §7.7 |
| **D-46** | **Calibration of q:** q_raw = t(1 − a) (D-43) recalibrated by one-input Platt on the expert subset, with cross-fitted stratum scores. Chosen by expert-subset CV log-loss only (0.375 vs 0.591 uncalibrated, 0.387 two-input), never by benchmark truth | 24 Nov. §7.7 |
| **D-47** | **Round 2 of T-24 (T-26) and H10 pre-registered; tranche D opened** (owner, 24 Nov: "correct your mistakes … re-run the tests … budget of at least 20 dollars; do what must be done"). Arms R6 oracle, R4b, R4h, R1b replicate on A10G, 80 epochs, `--max-gpu-hours 2.8` each; frontier excess as the endpoint; est. ≈ $14, worst ≈ $16.5 (project ≤ ≈ $73.4 of the $75 workspace limit) | 24 Nov. §7.7 |
| **D-48** | **C3 methods route closed; T-24 reported in C1** (applies §7.7's pre-registered rule "H10a fails", 24 Nov). Even perfect selection (R6) gains no recall beyond the R1–R2 line, so no selection-gated ignore can beat uniform ignore on this benchmark. Tranche C (R5/R7) never opens. T-24 (rounds 1–2) is written up in C1 as a controlled-omission benchmark result (§6 24 Nov, "round 2 results") | 24 Nov. 05-results §11.2 |
| **D-49** | **Reviewer-lens audit of the C1 draft adopted as T-28; H4 re-registered with a numeric rule** (owner, 25 Nov: "identify gaps and holes from the lens of a reviewer… fill them beforehand… start working on them in priority order"). 16 gaps G1–G16 with fixes, costs and order are in `docs/paper/REVIEW_PLAN.md` (git-ignored) and summarised in §6 25 Nov. CPU fixes run now. GPU fixes (G1 second architecture ≈ $5; G2 benchmark seeds, omission sweep and an 80-epoch complete-label control ≈ $17.5 minimum; G10 explicit-exclusion arm ≈ $3.5) wait for an owner budget decision, because $4.25 is left under the $75 limit | 25 Nov. §7.8 |
| **D-50** | **(billed $3.76, 27 Nov; H11a fails, H11b holds)** **Tranche E opened for G1: a second model family trained on our labels** (owner, 26 Nov: Modal spending limit raised; "complete and finalise… a second trained model, about $5"). Cellpose-SAM `cpsam_v2` fine-tuned twice (fiber instances, axon instances) on the dev-split training images at 1/6 scale on A10G, 100 epochs, `--max-gpu-hours 1.5` each, after a 2-epoch timing smoke run. Est. ≈ $3, worst ≈ $4.6. Inference and scoring are local. H11 is pre-registered in §7.9 | 26 Nov. §7.9 |

## 4. Tasks

**Done (days 0–5):**

| Tasks | What |
|---|---|
| T-00 | Compute: Modal setup |
| T-01 – T-03 | Loader, cleaner, splits |
| T-04 – T-07 | Evaluator, diagnostics, taxonomy, ceilings |
| T-08 | nnU-Net data + B1 |
| T-09 | Pairing + R1 |
| T-11 | AxonPath |
| T-12, T-13 | Scoring, oracles |
| T-14 | **NO-GO** |
| T-10 | Partial: zero-shot only |

**Open (NO-GO branch, days 6–8; needs a budget decision):**

- **T-15′ C3, learning with incomplete annotation** (≈ $31 at full size):
  1. Out-of-fold B1 predictions on all 266 images: 3 folds × ~6.3 L4-h ≈ $23.
  2. Build ignore masks per D-18, after checking the candidate detector's recall on thin-myelin fibers.
  3. Retrain B1 with them (≈ $8).
  4. Evaluate on (i) the official metrics and (ii) the overlap-disagreement fibers. These are the only fibers where a "miss" is known to be a real fiber. Expect H3.
  - **Cheaper variants:** 60-epoch folds (~2.4 h each); or use the dev-fold B1 only and skip out-of-fold labels for train images.
  - **Novelty check (14 Nov, [report](../reports/C3%20incomplete%20label%20learning%20novelty.md)):** the ignore mechanism is nnU-Net's own ignore label (Gotkowski 2024), and the closest prior work is LNQ 2023 (atlas-weighted loss for selectively labelled lymph nodes; recall +3 points). Add baselines: soft down-weighting, a PU loss, and a random-ignore control with the same pixel budget. H3's ≥ 10 points may be optimistic; record the outcome against it, without editing H3.
- **T-16′ Full C1 analyses** (local CPU, no GPU):
  - decomposition for every baseline (done);
  - **recall-vs-g-MAE gaming curve:** drop fibers by size or confidence and plot g-MAE against recall;
  - g-definition sensitivity;
  - HD95-variant sensitivity;
  - per-fiber morphometry agreement (Bland–Altman of g, axon diameter, myelin thickness; errors by size bin);
  - rank stability under these switches.
- **H5 first test** (only if the owner adopts H5; local, no GPU): close broken rings and regroup B1's pixels instance-first. Does simple post-processing capture most of O-sep's g gain? If yes, no new decoder is needed.

- **T-21 cv3 out-of-fold B1** *(DONE 16 Nov; see §6)* (GPU tranche A, D-28): train the B1 recipe on the 3 frozen cv3 folds; predict each held-out fold. Gives D-03's 3-fold C1 numbers, H5's unseen confirmation set, and C3's out-of-fold ignore masks. No oracle or H5 analysis on non-dev images until H5c's post-processing is frozen.

- **T-22 Hidden stratification on outside data (H8; Phase 2; adopted 15 Nov, D-34):** *(DONE 18 Nov: H8 holds; see §6 and `05-results` §9)*
  1. B1 inference on TEM1 (all 20 mice; rescale 2.36 → 2.152 nm/px), TEM2 (DANDI + test ROIs) and AxonPath CC TEM, with our D-11 pairing.
  2. **Reference arm:** nnU-Net on TEM1 with one fold holding out the remyelinating-like mice (cluster 2 of the condition proxy, plus 2 control-like mice). B1 recipe, ≈ $8 from the D-28 reserve; cost stated before launch.
  3. Recall by GT fiber type (thin g > 0.85 against normal; also by fiber diameter), mouse bootstrap.
  4. Later, C3 against B1 on the same images (C3's outside test).
- **T-23 Protocol bias on the endpoint (H7; Phase 1, CPU):**
  1. outer-ring outlines for the expert-confirmed skipped fibers: semi-automatic dark-band growth from the candidate hole, with the expert checking a subset;
  2. correct the skip rate for detector recall (thin rings missed);
  3. compute Δ mean g, Δ count, Δ share g > 0.85, two-sided, bootstrap over overlap groups;
  4. per-cluster on TEM1 as context.

- **T-24 TEM1 controlled two-part omission benchmark (C3, H9; D-35):** see §7.6 for the steps and the compute map.
  - D-37 additions: the selection model carries a per-image random effect; t_k follows the D-37 calibration rule; a(x) uses same-pipeline features with a threshold from T-20. *(D-42 dropped the random effect for T-24, where omission is i.i.d. by construction; it stays for R7 on our data. t_k is Platt-calibrated on the expert subset, D-42.)*
  - *(Round 1 DONE 24 Nov: H9 fails, `05-results` §11.)*
- **T-26 T-24 round 2 (H10; D-44–D-47):** probe (`t24_probe.py`), corrected selection model and arms R6/R4b/R4h (`t24_build_arms_v2.py`), datasets 507–509 (`t24_nnunet_datasets.py --arms R6 R4b R4h`), R1b = Dataset503 with `nnUNetTrainer_80epochs_ckpt10_rep2`; score with `t24_score.py` (H10 block written before training). **Done 24 Nov:** all four ran 80 epochs on A10G without restart; H10a/b/c fail; tranche D billed $13.88 (D-48).
- **T-27 C1 paper draft** (25 Nov): `docs/paper/` (git-ignored), MIDL 2027 template; done.
- **T-28 Reviewer-lens fixes (D-49):** G1–G16 in `docs/paper/REVIEW_PLAN.md`. CPU now: references, prior-work check, CIs, protocol realism, taxonomy sensitivity, H4 ranking on TEM1 (§7.8), qualitative TEM1 figure, writing fixes, anonymous release snapshot. GPU after an owner budget decision.
- **T-25 Image fingerprint (analysis only; D-37; Phase 1–2, CPU)** *(Phase 1 part DONE 16 Nov, `05-results` §8.1; H8/H6 stratification in Phase 2)*:
  1. One vector per image: the same-pipeline features of all labelled fibers and candidates, averaged (diameter, g, myelin fraction, density, contrast). Optionally add pooled frozen-encoder features (B1 encoder or μSAM), mean-pooled, with no training.
  2. Cluster on our 266 images and on TEM1's 20 mice. Check against TEM1's 3-cluster condition proxy (Phase 0b note 07 §6) as a sanity test.
  3. Use the clusters to stratify H7 (does the skip rate or Δg differ by cluster?), H8 (recall gap by cluster) and the H6 limitations.
  4. **Never** use it as a training input or a network condition. Describe it as a proxy, not as condition truth, until A2 is answered.

**Both branches:**
- **T-17 ASTIH TEM1 (day 9):** *(DONE 16 Nov: TEM1 and TEM2 reproduced; D-38)*
  1. Download DANDI 001436 (`ASTIH/scripts/get_data.py --make-splits`; test subject `sub-nyuMouse26`).
  2. Apply ASTIH's released model and score it with **our** evaluator. It must reproduce Dice 0.974/0.924 and F1@0.5 0.791 (±0.01 Dice, ±0.03 F1).
  3. **Always set the matching threshold explicitly:** ASTIH's CLI default is 0.3, although its help text says 0.5.
  4. If it doesn't reproduce, fix the evaluator before trusting any result.
  5. Note that TEM1's instance GT is itself watershed-derived, which limits pairing claims there.
  6. Run our taxonomy on TEM1: is ASTIH's low precision at IoU 0.5 (0.747, against Dice 0.974) selection (our main finding, replicated) or low_iou? Use TEM1's 20 subject IDs for an animal-level bootstrap. No independent group has published on TEM1 yet ([report](../reports/ASTIH%20TEM1%20citation%20analysis.md)).
  7. *Proposed (owner to approve):* also use **AxonPath CC TEM** (Zenodo 23084690, CC-BY, 20 images, 2,074 fibers with annotated fiber ⊃ inner cylinder ⊃ axon). Unlike TEM1, its pairs are annotated, not watershed-derived, so it can test the pairing metric and H5. See [similar-datasets report](../reports/Similar%20datasets%202023%202026%20citation%20analysis.md).
- **T-18 Short paper** (4 pages, MIDL short format): decomposition table, ceilings, gaming curve, limitations (selective annotation, rule-derived TEM1 pairing, no animal IDs).
  - Later venues: a method paper at MICCAI / ISBI 2027 if C3 or H5 work; a journal extension (MedIA / TMI) with external datasets.

## 5. Risks and open questions

| Risk | Response |
|---|---|
| Our metric replica diverges from the organisers' | Config switches + sensitivity table; T-17 checks against a published number |
| Data licence blocks publication | Ask the organisers; keep TEM1 as a publishable fallback |
| Unknown overlaps cross the frozen split | Report it as a limitation; don't re-split |
| Single lab, no animal IDs | Image-level claims only; external validation on TEM1 |
| g-MAE rewards dropping hard fibers | Always report recall; the gaming curve (T-16′) |
| Budget | Raise the cap or use cheaper T-15′ variants |
| Selection share is a **lower bound**: a model trained on biased labels partly learns the bias (Parikh 2026) | State it with C1; T-20 expert audit and H8 give independent estimates |
| C3 looks worse on official labels even when it works ("observed-label illusion") | Judge C3 only on known-positive fibers (H3 set, H8 thin fibers) |
| H8's reference arm needs thin fibers it never saw | TEM1 fold holding out the remyelinating-like mice (T-22) |

**Questions for the organisers** (gabriel.jimenez@icm-institute.org; not yet sent; in the owner's TODO):
- Can we publish on the data, and under what licence?
- Will the test GT or an evaluation server be released?
- Is there official evaluation code (Dice aggregation, HD95 variant, IoU threshold)?
- Is there per-image animal or condition metadata?
- What is the annotation protocol for abnormal and remyelinated fibers (why are some left as background)?
- Is transductive use of the test images allowed?

**Pending reading:** Bi-Polar Mask full text (paywalled), the AxonPath preprint (not out).

## 6. Log (condensed; the full history is in git)

- **10 Nov:**
  - Challenge site crawled and verified.
  - Dataset = 266 + 134; mask format = uint16 pairs.
- **11 Nov:**
  - Deep-research review (report A): the gap is post-hoc pairing, with no g-trained segmentation.
  - Biggest early risk: data access (not registered).
- **12 Nov:**
  - Gap validation (report B): AxonPath already does joint prediction; ASTIH's 0.79 measures detection. So "pairing is the bottleneck" becomes hypothesis H1, not a premise.
  - Data received. EDA: selective annotation, unlabelled fibers, label 1 = fibers, overlapping tiles (leakage), human ceilings.
  - **Plan v2:** evaluation-first, with C1 / C2 (conditional) / C3.
  - Modal set up; budget for days 0–5 is $10, so L4 + ResEnc-M.
- **13 Nov, day 1:**
  - Loader, cleaner and splits done.
  - Fixed stale editable installs after the repo move.
- **13 Nov, day 2:**
  - Evaluator done.
  - EDA registration bug found, which revealed 8 new overlaps, 5 of them leaking. Groups v2 and splits regenerated before training (D-25).
  - Human F1 0.929; all disagreement is selection.
- **13 Nov, day 3:**
  - R1: the pairing rule is lossless on GT pixels.
  - D-24 big patch.
  - Silent upload failure fixed.
  - AxonPath F1 0.784.
  - Timing run 142 s/epoch → D-10 revised to 150 epochs.
  - Cellpose reduced to zero-shot (D-26).
  - B1 launched.
- **13 Nov, day 4:**
  - B1 done: 150/150 epochs, $7.69. F1 0.904; Dice 0.882 / 0.861, below expectation because of selection.
  - Separation is 0.6% of errors.
  - **Unexpected:** O-sep −42% g-MAE; broken rings carry 56% of g error.
  - Fixed stale venv launchers.
- **13 Nov, day 5:**
  - **H1 = NO-GO (D-27).** H5 recorded.
  - Spend $8.16 of $10. Days 6–8 wait on the owner's budget decision.
- **13 Nov:** notes consolidated from 19 files into 7 (this structure).
- **15 Nov, Phase 0 (T-19 and the organiser questions deferred):**
  - **D-28** budget in tranches (ceiling $60).
  - **D-29** H5 pre-registered, with T-21 as its unseen confirmation set.
  - **C4 checked:** TEM2's completeness is plausible but not established, with three confounds (phenotype, model-seeded GT, in-animal split; [report](../reports/TEM2%20label%20completeness%20check.md), evidence in `docs/research_notes/TEM2 label completeness check/`). A completeness audit on TEM1/TEM2 now precedes H6.
  - New task **T-21** (cv3 out-of-fold B1 = tranche A). The C3 pilot was re-costed from ≈ $8 (one arm) to ≈ $15.4 (two arms).
  - Full rationale in §7. No compute was used and nothing was spent (total still $8.16).
  - Commits: `c829031` (decisions, report); the follow-up commit adds §7, the evidence note and the status updates in 01/02/06 and the README.
  - **Owner action open:** set a $60 Modal workspace spend limit.
- **15 Nov, Phase 0b** (evidence in `docs/research_notes/Phase 0b evidence/` 01–08):
  - **Read in full:** Gow 2026 (B4 → D-32), Chuter 2026 (now published in *Bioengineering*, not a bioRxiv preprint; corrects the 13 Nov note), Bukas 2026 (boundary-style batch effects; hard ignore is safer than pseudo-labels for C3), BMVC 2021 (an oracle ignore helps a lot, pseudo-labels help more), Vădineanu 2024 (random omission only).
  - **Read in part:** ReCo-I2P (abstract and reviews; size-based simulated omission).
  - **Bi-Polar Mask** is still paywalled; no institutional access in the browser.
  - **2026 sweep:** the MICCAI open-access index lists only 313 papers; no hit there. New must-cite: Parikh et al. 2026 (arXiv 2605.06891; names NeurIPS 2026, acceptance unconfirmed on OpenReview), a Confident-Learning audit of label bias in segmentation.
  - **AxonDeepSeg** reviewed (D2): centroid pairing, g = ADS default.
  - **Released models:** TEM1 model is leakage-free on `sub-nyuMouse26`; TEM2 is in-animal; AxonPath is tile-level (D-30).
  - **Data:** TEM1 complete (158 images, 7,841 fibers); TEM2 test ROIs (21); TEM2 DANDI and AxonPath still downloading.
  - **Label mapping** passed the by-eye test.
  - **Completeness audit:** ours u 5.1% (~83% real fibers by eye, ~60% of them abnormal) vs TEM1 u 0.6% (~88% interstitial gaps). **The C4 premise reverses:** TEM1 is near-complete, and ours is the selective set. The 13 Nov "F1 follows completeness" claim is contradicted → **D-31** H6 rewritten and pre-registered.
  - **New idea (B5):** protocol selection can bias group-mean g more than segmentation does; to test in T-16′.
  - **C3 caveat:** report FPs on protocol-excluded abnormal fibers in the pilot.
  - No compute was spent.
- **15 Nov, Phase 0b completed:**
  - **AxonPath CC TEM** downloaded (MD5 matches Zenodo), converted from GeoJSON and checked by eye. Its 8 AimSeg images are identified by name. Audit: u 0.7%, and the only real unlabelled fibers are 2 degenerating figures (protocol exclusions); no normal-looking misses.
  - **Real unlabelled per labelled fiber:** ours ≈ 4.2% ≫ TEM2 ≈ 0.3% > AxonPath ≈ 0.1% > TEM1 ≈ 0.05%.
  - **Gate 0: PASSED** (engineer, delegated):
    1. No paper does C1's error decomposition or C3's selective-omission framing. The sweep covered the MICCAI 2026 OA subset; Parikh et al. (arXiv 2026) is must-cite.
    2. External data and models are usable, with the leakage limits in note 05.
    3. H6 is written (H6a, H6b, H6c).
  - **Carried forward, not blocking:**
    - Bi-Polar Mask (paywalled; affects only the C2/H5 containment wording, Phase 3a);
    - the by-eye audit counts need a domain expert (with T-20);
    - TEM1's per-mouse condition is missing (ask the ASTIH authors, or use the GT-g proxy).
  - **Owner actions:** the $60 Modal spend limit; the Bi-Polar Mask PDF via Sir Faizan.
- **15 Nov, follow-ups:**
  - **Modal workspace usage limit set to $60** in the dashboard (Settings → Usage & billing → Usage limit; Modal's default was $105; $8.07 used). The separate card "spend limit" was left untouched.
  - **Expert review packet built (D-33):** 260 blind items, `scripts/run/expert_review_packet.py` → `data/processed/expert_review/` (local only; contains challenge crops).
  - **TEM1 groups:** the Jelescu 2016 design was read (33 EM mice: 9 Ctl, 12 Cpz6, 12 Cpz12). TEM1 holds 20, mapping unpublished. A GT proxy (3 clusters) puts the test mouse `sub-nyuMouse26` in the **control-like** cluster, so H6 on TEM1 mostly tests healthy tissue (a limitation, reported with H6). An email to the ASTIH authors is drafted, not sent.
  - **Assessment of C1/C3/H5 standings:** `docs/research_notes/Phase 0b evidence/09_standings_after_phase0.md`.
  - **Overlooked gaps (owner question), proposals awaiting a decision** (`11_overlooked_gaps.md`):
    1. run our B1 on the near-complete outside sets and measure recall by fiber type, which also gives C3 a large known-positive test set;
    2. protocol bias on mean g and fiber counts as a named C1 result;
    3. abnormal fibers as an explicit third class (a C3 design option).
  - **Overlooked-gaps validation** ([report](../reports/Overlooked%20gaps%20validation.md)): item 1 holds with a required reference arm (a complete-label model on the same images) and covers thin-myelin fibers only (cite hidden stratification, Oakden-Rayner 2020). Item 2 holds, but the skipped fibers are mixed (onion/thick and thin myelin) and no candidate has a measured g, so any rule must be two-sided; "masks a disease effect" needs per-image condition metadata (A2). Item 3 is partly pre-empted (Zepf ICLR 2023; Parikh et al. 2026, arXiv; MicroStructFormer's abnormality class), so it is a Gate 1 option only. The SIPAIM-winners C1 test is infeasible (no test GT promised; leakage through the dev fold). New: disagreement-based selection estimates are a lower bound once a model learns the labels (Parikh et al.). Still proposals; no IDs assigned.
- **15 Nov, D-34: validated gap findings integrated into the plan** (owner instruction to reflect them in current and future phases):
  - **Adopted:** H7 (T-23), H8 (T-22), the C3 known-positive evaluation rule, and the C1 add-ons. Abnormal-fiber class = Gate 1 option. SIPAIM-winners test dropped.
  - **Two design problems found while writing the rules** (§7.5):
    - H7a is arithmetically bounded (Δ mean g ≈ p·Δg; at p ≈ 5% it would need Δg ≈ 0.6), so H7b/H7c were added as the powered readouts;
    - H8's leakage-free reference (ASTIH TEM1 model, test mouse 26) holds only ~14 thin-myelin fibers, so the reference arm needs a TEM1 fold that holds out the remyelinating-like mice (≈ $8 from the reserve).
  - **Corrections propagated across the docs:** TEM1 near-complete (not selective); C3 *does* have an outside test (thin fibers, H8); Parikh = arXiv preprint; Chuter = journal; the protocol-bias premise is two-sided; the overlap ceiling = repeat-annotation agreement.
- **15 Nov, publication assessment (owner question):**
  - **Paper 1** = analysis paper (C1 + H6 + H7 + H8). Viable for a MIDL short paper, a MICCAI 2027 workshop or ISBI 2027 if T-20, T-17 and A1 pass; the MICCAI main track only with clear H7b/c and H8 effects.
  - **Paper 2, methods: possible but risky (~1 in 3).** The only open route is C3 as **MNAR-aware training**: learn the probability that a real fiber is labelled, given its appearance. No segmentation MNAR method was found.
    - It needs a **controlled benchmark on TEM1** (delete fibers the way our protocol does, then score on the full labels), because our known-positive set is too small.
    - Baselines: naive, hard ignore, LNQ, nnPU, pseudo-labels, random-ignore control.
    - About 6–10 runs: this exceeds the remaining tranches unless B and C are redirected (budget decision needed).
  - **Proposal only** (would get D-35, T-24, H9); the full text is in the owner's local plan, Phase 3b. Order: C3 pilot first, then grow it only on a pre-set win over the random-ignore control.
- **15 Nov, C3 methodology deep research** ([report](../reports/C3%20methodology%20design.md)):
  - **No in-domain or out-of-domain method conditions on *why* objects are unlabelled.** EM methods (SPOCO, WDA-Net, SomaNet, LSD masking) and detection, cell, lesion and remote-sensing methods all assume random or size-based omission.
  - **The right formal family is propensity-weighted PU under SAR**, not class-dependent MNAR. Our omission is two mechanisms: random misses (identifiable) and protocol exclusions (propensity ≈ 0; negatives for the protocol output).
  - **Recommended:** fiber-level, selection-gated soft ignore in the unchanged B1 recipe, with no pseudo-positives (Bukas).
  - **Primary evaluation:** a controlled TEM1 benchmark with two-part simulated omission, because our data has only ~18 known positives.
  - **Overlap tiles as capture–recapture** give a random-miss recall r ≈ 0.93 (independence unconfirmed).
  - **Budget:** a 4-run pilot gate + 3 runs, ≈ $33.
  - Not adopted; it feeds the proposed D-35/T-24/H9.
- **16 Nov, AlphaGenome 2 check** ([note](../research_notes/AlphaGenome%202%20applicability/00_check.md)):
  - AG2's conditioning and distillation don't address selective omission; AG2 masks unmeasured data, like an ignore label.
  - A fold ensemble is neither free nor leakage-safe on training images.
  - The normal-fiber distance gate is feasible as one input (24% of candidates inside the normal region).
  - **New fact:** the per-image unlabelled-candidate rate is over-dispersed (2.2× Poisson) after controlling for background area, density and median g. So the C3 selection model needs a per-image random effect.
  - The naive density and g correlations were an area artefact. No support for "skip rate rises with pathology" (relevant to H7's wording).
  - **Adopted as D-37** (owner, 16 Nov): the per-image random effect in the selection model, plus the image fingerprint as an analysis proxy (new task T-25). Calibration and novelty-gate rules recorded in D-37. FiLM, distillation and zero-shot protocol transfer rejected.
- **16 Nov, Phase 1 executed** (owner: "start and complete Phase 1 end to end"; numbers in [05](05-results.md) §8):
  - **TOC** added to `PLAN.md` and this file (`scripts/toc.py`; re-run after heading changes).
  - **Wording:** `02` §2 "textbook g trend" corrected (an artefact of plotting g against axon diameter).
  - **Error breakdown:** selection dominates all three models (broad share 79% / 81% / 68%).
  - **T-16′ done:**
    - perimeter g is unsafe (biased, flips ranks);
    - rankings are stable on 9 of 11 metrics;
    - g-MAE isn't gameable by fiber size, but dropping the worst 5% of fibers cuts it by 27%;
    - g-quality: Cellpose+B1 0.785 > B1 0.766;
    - g error is flat across fiber diameter; oblique fibers are 1.7%.
  - **H5c developed on dev and frozen at 7c673ca:** nearest-axon watershed, 54% of O-sep's gain on dev (in-sample), guards pass.
  - **T-21 launched (tranche A, ≈ $23, caps 6.8 GPU-h × 3)** on Modal: folds 1 and 3 training normally (~147 s/epoch); fold 2 is waiting for an L4 (no cost while queued). Its first app sat unscheduled for 30 min, so it was stopped (no compute used) and relaunched as `ap-5wXDJEkWXEnD1P0OSD4783`, which is still queued for L4 capacity per Modal. **Fallback if not scheduled within a few hours:** A10G via `TEM_MODAL_GPU=A10G`, after a 5-epoch timing run (≈ $0.4), because the GPU type changes.
  - **18-fiber addendum packet built** (exact reproduction).
  - **T-23 provisional:**
    - tracer **failed** its validation gate (bias −0.025 after one revision), so H7a/H7c need expert or hand tracing;
    - detector recall 65%;
    - **H7b provisional 6.5% [5.5, 7.5]** (passes the rule if the expert confirms the real share);
    - `ring_candidates` gained `skip_labelled_filter` (default unchanged; tests pass).
  - **Gate 1: NOT passed yet.** It waits on the D-33 expert ratings (T-20 ≥ 70% real, κ ≥ 0.6); everything else in Phase 1 is done or running.
- **16 Nov, T-21 finished (tranche A):**
  - All three cv3 folds completed on Modal L4 (one attempt each, no pre-emption, no cap hit):

    | nnU-Net fold | Stop | Best EMA Dice | Mean validation Dice | Wall time |
    |---|---|---|---|---|
    | 1 | early stop, epoch 119 | 0.871 (ep 89) | 0.851 | 5.18 h |
    | 2 | full 150 epochs | — | 0.859 | 6.41 h |
    | 3 | early stop, epoch 116 | 0.861 (ep 86) | 0.847 | 5.02 h |

  - About 146.5 s per epoch on every fold. Total 16.6 L4-hours. **Actual cost $20.16** (`modal billing report`, 15–16 Nov: fold 1 $6.33, fold 2 $7.79, fold 3 $6.09, about $1.21 per hour). That is under tranche A's $23 estimate and $25 cap. **Spend to date: $28.32 of the $75 ceiling.**
  - The out-of-fold semantic PNGs (89 + 89 + 88 = 266, every image predicted by the fold that didn't train on it) were downloaded file by file to `data/predictions/b1_cv3_sem/` (git-ignored). The npz probabilities stay on the Volume for C3's t_k.
  - The 53 dev images are in the validation folds too (14 / 18 / 21). They stay development-only; H5 confirmation uses the other 213.
  - Next: Phase 3a (score H5a/b/c on the 213 with the frozen H5c rule, 7c673ca) and the 3-fold C1 numbers. CPU, local.
- **16 Nov, T-21 epoch audit (was 150 epochs worth it?)** (`scripts/run/t21_epoch_audit.py`; logs in `results/phase1/t21_logs/`, per-epoch table `results/phase1/t21_epochs.csv`):

  | Fold | EMA pseudo Dice at ep 60 / 80 / 100 / 116 / last | Best EMA (epoch) | First epoch within 0.005 / 0.002 of best | Stop |
  |---|---|---|---|---|
  | 1 | 0.860 / 0.867 / 0.867 / 0.869 / 0.872 | 0.872 (119; nnU-Net's > 0.001 rule: 0.871 at 89) | 78 / 89 | early stop, 119 |
  | 2 | 0.846 / 0.855 / 0.858 / 0.871 / 0.875 | 0.875 (149) | 116 / 147 | ran all 150 |
  | 3 | 0.849 / 0.856 / 0.853 / 0.860 / 0.860 | 0.862 (91) | 81 / 83 | early stop, 116 |

  - **No overfitting in any fold.** Validation loss never turned upwards; over the last 30 epochs it was still falling slightly (slope −0.0005 to −0.0011 per epoch) while train loss fell faster, so the train–val gap widened without validation getting worse.
  - **Folds 1 and 3 plateaued at about 80–90 epochs.** The extra ~30 epochs each were early-stopping patience, costing about 1.2 GPU-h ≈ $1.5 per fold.
  - **Fold 2 needed the full 150.** It gained +0.017 EMA after epoch 100, mostly in the final low-learning-rate phase (epochs 100–150), and was still improving at the end.
  - **Caveat 1: the learning rate is tied to the 150-epoch schedule (poly decay).** "Epoch 85 was enough" in a 150-epoch run doesn't mean an 85-epoch run would match. A shorter run anneals sooner, and fold 2's late gain came from the annealing. Only a shorter-schedule run would show the true optimum; we don't need that run.
  - **Caveat 2: pseudo Dice is nnU-Net's patch-sampled proxy, not our endpoint** (F1@0.5, g-MAE). Only the best and final checkpoints exist, so per-epoch endpoint scores can't be computed.
  - **Verdict:** 150 epochs was right for T-21. B1 used the same recipe, so comparing with B1 requires it (D-03, H5). Early stopping already saved about 64 epochs (≈ $3) on folds 1 and 3. A blanket 100-epoch cap would have saved about $4 but cut fold 2 short (≈ −0.017 EMA).
  - **Bearing on C3 (D-35, 80 epochs per arm): no change.** All C3 arms share the same schedule, so the comparison is fair even below the plateau. At epoch 80 of a 150-epoch schedule the EMA was 0.005–0.02 below its best, so 80-epoch arms will sit slightly below B1's absolute level. Report the arms against each other, not against B1's absolute numbers.
- **16 Nov, T-25 image fingerprint done (Phase 1 part)** (`05-results` §8.1):
  - **Choice made (research engineer):** the candidate rate is left out of the fingerprint, because it is H7's outcome and clustering on it would be circular.
  - Our 266 images form 2 weak clusters (silhouette 0.31; bootstrap ARI median 0.96, 5th percentile 0.62): dense with low g vs sparse with high g, partly acquisition.
  - TEM1 reproduces the Phase 0b proxy (ARI 1.0, a consistency check only).
  - **New result vs expectation:** per background area the skip rate is similar across clusters (rate ratio 0.78 [0.58, 1.03]), but the provisional H7b count bias is **4.0% [3.0, 5.0] vs 9.2% [7.7, 10.9]**. The pooled 6.5% hides a two-fold difference.
    - Expected: no structure, since the AG2 check found no density effect per area.
    - Consequence: H7b is reported per cluster as well as pooled (D-37 already requires that). No rule changes.
  - Cluster labels are saved for H8 and the H6 limitations in Phase 2.
  - **Phase 1 status:** every task we can do ourselves is done. T-20 (expert ratings) and the confirmatory H7 (T-23, needs those ratings plus expert-traced rings for H7a/H7c) wait on the expert, so Gate 1 waits only on the expert.
- **16 Nov, Phase 2 started (owner: "on towards phase 2"; Gate 1 still waits on the expert, and Phase 2's outside-data work doesn't depend on it).**
  - **T-17 on TEM1** (`scripts/run/phase2_t17_h6.py`; ASTIH's released model via `nnUNetPredictor` on the M4/MPS, 8 images, 6 min, no Modal cost):
    - Dice **reproduces exactly**: 0.9744 / 0.9243 (published 0.974 / 0.924).
    - F1 does **not** reproduce with a correct watershed (0.905 vs 0.791). Cause found: ASTIH's evaluation script feeds (1, H, W) arrays to ADS's watershed, which turns each seed into a full image row. Replicating that gives **0.792 / P 0.748** (published 0.791 / 0.747). So the evaluator is validated, and the gate is judged passed (**D-38**).
    - A further 91 of 615 ASTIH-scheme predicted instances are axon-only specks (median 1 px) that a paired-fiber evaluator doesn't count.
  - **H6a/H6b on TEM1** (our evaluator, GT `astih_to_pairs` with border fibers scored, ring candidates ds 4, px 2.36 nm):
    - F1@0.5 **0.979** (501 TP, 19 FP, 2 FN; 21 errors in all).
    - **H6a holds at the pre-registered setting:** strict selection share 0/21 = **0%** (≤ 5%), broad (0 + 7)/21 = **33%** (≤ 39%; image-bootstrap CI 12–56%).
    - **Fragile:** at the ds 3 sensitivity 2 FPs become unlabelled_real, so strict = 9.5% and H6a fails there. With only 21 errors, any reading is weak.
    - **H6b holds:** the top FP class is split_piece (11 of 19), not unlabelled_real. Nine of those are 1–93-px axon specks seeded by the centroid watershed (post-processing debris); 2 are real splits. The other 7 FPs are other_bg objects of real size (to check by eye). 33% of errors touch the image border.
    - **Reading:** on near-complete labels a good model makes almost no selection errors. Its few errors are post-processing debris and a handful of unlabelled objects. This fits C1's mechanism, with the fragility stated. TEM1's "low precision" was an evaluation artefact (D-38), not a phenomenon to explain.
    - **Not pre-registered:** the planned TEM1 separation-share expectation was not written before this run. That item is closed as missed; the 11 split pieces are reported descriptively.
  - **Power check for H8:** thin fibers (GT g > 0.85) in proxy cluster 2 = **261** across 6 mice (24–65 each); cluster 0 = 141; cluster 1 = 92. A held-out fold of the 6 cluster-2 mice plus 2 control-like mice (proposed: 26, ASTIH's test mouse, and 27) has ≈ 290 thin fibers, enough for the ±0.10 recall-gap rule.
  - **Blocked on the owner:**
    - TEM2's model is not yet downloaded (≈ 250 MB from GitHub; download needs approval).
    - Tranche B0 (B1 zero-shot inference ≈ $1, timing run ≈ $0.4, TEM1 reference ≈ $7.7) has "Gate 1 passed" as its opening condition, which hasn't happened yet.
- **16 Nov, T-17 and H6c on TEM2** (owner approved the TEM2 model download, 1.73 GB, 5-fold ensemble, checkpoint_best, labels myelin 2 / axon 3; 21 test ROIs on the M4, 3 min):
  - **Gate passed:** Dice 0.9717 / 0.9294 (published 0.971 / 0.929). F1 0.947 by ASTIH's as-run path (published 0.949) and 0.960 with point seeds, both within ±0.03.
    - D-38's explanation now reproduces the published F1 on both sets to ≤ 0.002. The row-seed artefact costs little on 600² ROIs (−0.013) and a lot on TEM1's 2286×3762 frames (−0.113).
  - **H6c holds:** F1@0.5 0.976 (287 TP, 9 FP, 5 FN). Strict selection share 0/14 = **0%**, broad 1/14 = **7%**, identical at ds 1, 2 and 3.
    - With border fibers ignored: 3 errors, 0% / 33%.
    - 86% of errors touch the ROI frame; the top FP class is low_iou (5 of 9).
  - **Combined reading (TEM1 + TEM2):** on both near-complete outside sets the released models make 14–21 errors per test set, and almost none are selection (0–2). On ours, B1 makes 331 errors on dev, 79% broad selection.
    - C1's mechanism replicates: selection errors scale with label incompleteness.
    - Caveat for the paper: the error counts are small, and the models are in-domain (trained on the same lab's data). B1 zero-shot on the same sets (H8, running) is the cross-domain check.
- **16 Nov, tranche B0 opened by the owner before Gate 1** (asked in chat: "Open B0 now"; reason: nothing in B0 depends on the expert ratings, and the TEM1 run is shared with T-24).
  - **B1 zero-shot inference** on TEM1 (158), TEM2 full images (10), TEM2 test (21) and AxonPath (20). Inputs were rescaled to 2.152 nm/px locally (`phase2_t22_prep_inputs.py`). Modal L4, fold-0 B1, checkpoint_final; TEM1 probabilities kept on the Volume for t_k.
    - The TEM1 app was cut off at 146/158 when the local client lost its connection. The 12 missing cases were re-run alone, with no duplicate work.
  - **D-39 (research engineer):** the TEM1 reference uses B1's recipe at a **fixed 150 epochs without early stopping** (`nnUNetTrainer_150epochs_ckpt10`).
    - Its nnU-Net validation fold is the 8 held-out test mice, so early stopping (or `--val_best`) would choose on the test set. The fixed schedule chooses nothing on them.
    - Cost ≈ 6.1 L4-h ≈ $7.4.
    - Same images as B1 (2.152 nm grid); B1's plans moved to dataset 502; 94 training images (12 mice) / 64 held-out (8 mice).
  - **B1 zero-shot scores (`scripts/run/phase2_t22_h8.py`, D-11 pairing, our evaluator):**

    | Set | Fibers | F1@0.5 | Errors | Strict / broad selection share | Recall thin (g > 0.85) / normal | Gap |
    |---|---|---|---|---|---|---|
    | TEM1 (all 20 mice) | 7,853 | 0.930 | 1,060 | 0.1% / 3.6% | 0.728 / 0.914 | −0.186 |
    | TEM1, 8 held-out mice | 3,029 | | | | 0.751 / 0.947 | **−0.196 [−0.274, −0.155]** |
    | TEM2 full images | 4,234 | 0.931 | 568 | 1.9% / 10.7% | 0.657 / 0.911 (35 thin) | −0.254 |
    | TEM2 test ROIs | 292 | 0.946 | 31 | 0% / 9.7% | 1.0 / 0.936 (9 thin) | +0.064 |
    | AxonPath CC | 2,009 | 0.947 | 207 | 0.5% / 3.4% | 0.781 / 0.958 (503 thin) | −0.177 |

  - **C1, strongest single result so far:** the *same* model (B1) has 79% broad selection on our dev images but **3–11% on all four near-complete outside sets**. Model, recipe and post-processing are held fixed and only the labels change, so selection errors follow the labels.
  - **H8 is not decided yet.** B1 misses thin fibers more often (gap −0.18 to −0.25 on the three large sets). Whether that comes from selective training labels or from thin fibers simply being harder needs the complete-label reference on the same held-out mice (`--compare`).

- **16 Nov, B0 overrun and cap raised to $12 (owner decision, asked in chat).**
  - Modal billing for 16 Nov showed **$4.02** already spent in B0 (TEM1/TEM2 ASTIH inference, B1 inference on the four outside sets, the timing run), against ≈ $1.4 estimated. The gap: CPU + memory add ≈ $0.41/h on top of the L4's $0.80/h (≈ $1.21/h all-in), and the TEM1 predict app was run twice (the 12-case rerun).
  - Dataset502 upload: the first `upload_dir.py` run hung at 400/474 for ~6 h (0 CPU progress); restarted, finished 76 remaining files in minutes. All 474 + plans + splits verified on the Volume.
  - **Timing run** (D502, 2d_bigpatch, fold 0, 5 epochs): epoch 0 377 s (warm-up), epochs 1–4 **143.5 s**; GPU mean util 73%; EMA pseudo-Dice 0.774 at epoch 4. 150 epochs ≈ 6.1 h + final validation ≈ 6.3 GPU-h ≈ **$7.6**, which would overrun the $9.5 cap by ≈ $2.2.
  - Options put to the owner: raise cap to $12 / cut to a fixed 100 epochs / hold. **Owner chose: raise B0 to $12.** D-39 (fixed 150 epochs, no early stopping) is unchanged.
  - **Reference run launched** (`nnUNetTrainer_150epochs_ckpt10`, `--max-gpu-hours 6.6`, app `ap-CcHTABHVeSvb40kioFGOgh`); worst case B0 total ≈ $4.02 + 6.6 × 1.21 ≈ $12.0. Project total after it ≈ $40 of $75.
  - **Lesson for later tranches:** estimate at $1.21/h all-in for L4 jobs, not the GPU rate alone. Tranche B's $16.4 estimate must be redone at this rate before it opens.

- **18 Nov, TEM1 reference finished and H8 decided (T-22 done).**
  - Run `ap-CcHTABHVeSvb40kioFGOgh` completed all 150 epochs (16 Nov 17:57 → 17 Nov 00:11, ≈ 145 s/epoch). Validation Dice axon 0.962 / myelin 0.892 on the 8 held-out mice.
  - **H8 holds:** gap_B1 − gap_ref = **−0.178 [−0.258, −0.138]** (B1 gap −0.196; reference gap −0.018). Details and the domain-shift confound in `05-results.md` §9.
  - **B0 actual cost $11.91** (16 Nov $11.52 + 17 Nov $0.38), inside the raised $12 cap. Project total **$40.23 of $75**. B0 closed.
  - The reference checkpoint stays on the Volume; it is the shared complete-label arm for T-24 (C3).
  - Next: Phase 3a (H5a/b/c on the 213 non-dev images with frozen H5c). Tranche B must be re-costed at $1.21/h before it opens.

- **18 Nov, status snapshot after Phase 2 (given to the owner in chat; recorded here in full).**
  - **Modal account check:** every GPU command runs with `MODAL_PROFILE=muhammadfaheem-mansha`; `modal profile current` under that pin returns `muhammadfaheem-mansha`. The machine's *default* profile is `i220485`, so an unpinned command would bill the wrong account; this is why the pin is mandatory (`06-compute-and-reproduce.md` §3).
  - **Phase status:**

    | Phase | What it is | Status |
    |---|---|---|
    | 0 / 0b | Setup, data checks, finding the problem | Done |
    | 1 | Build B1 and measure it properly (T-21, T-25) | Done except the expert-dependent tasks (T-20, T-23); Gate 1 waits on the expert |
    | 2 | Test the claim on other labs' datasets (T-17, H6, T-22/H8) | **Done 18 Nov** |
    | 3a | Final paper-1 numbers on the 213 non-dev images (H5a/b/c, frozen H5c `7c673ca`; 3-fold C1 numbers) | Next; CPU only, no GPU cost |
    | 3b | Paper 2 (C3) experiments: T-24 pilot, H9 | Later; needs tranche B (re-cost at $1.21/h first) |

  - **Key findings in plain terms:**
    1. *The problem:* the challenge labels don't mark every fiber; annotators labelled some and left others blank, and a model trained on them learns that skipping is correct.
    2. *It's the labels, not the model:* the same B1 has 79% of its "errors" in the selection category (right fiber, label skipped it) on our data, but only 3–11% on three near-completely labelled outside datasets (TEM1, TEM2 full/test, AxonPath). Paper 1's central result.
    3. *B1 learned to skip thin fibers (H8):* B1 finds 75% of thin-myelin fibers vs 95% of normal ones; a complete-label reference finds 97% vs 99%. Thin fibers are barely harder; most of B1's shortfall is learned from the labels. Biologically this matters: thin myelin marks damage or repair, so such a model undercounts exactly the fibers researchers care about.
    4. *Side finding (D-38):* ASTIH's published TEM1 F1 0.791 comes from a seed bug in their evaluation script; with point seeds it is ≈ 0.90.
  - **Publication standing:** C1 (analysis paper) ≈ three-quarters evidenced, up from ≈ two-thirds on 16 Nov; both main findings now have outside evidence. Limitation to state: B1 was out of domain on TEM1 while the reference was in domain, so part of the thin-fiber gap could be domain shift; T-24 (same images, labels made selective on purpose) removes this, and it reuses the reference checkpoint already on the Volume. C3 (methods paper): no results yet; tranche B (≈ $16.4 at GPU-only rate) is re-costed at $1.21/h before the owner is asked to open it.
  - **Budget:** $40.23 of $75 (B0 $11.91 within its $12 cap).
  - **Owner actions outstanding:** find the expert (T-20 + addendum); organiser permission email (T-19); decide whether to tell the ASTIH authors about the seed bug.
  - **Next:** Phase 3a, run locally at no GPU cost.

- **19 Nov, Phase 3a started; H5b's reduction share defined before scoring (no T-21 non-dev result has been looked at for H5).**
  - §7.2 gives H5b's second part ("≥ 50% of O-sep's total |g error| reduction comes from fibers defective in the base prediction") but its dev value was "never computed", so the operational definition was never written. Fixed now, before any non-dev H5 number exists:
    - Unit: GT fibers matched (IoU > 0.5) in **both** base and O-sep. Reduction per fiber = |g_err_base| − |g_err_O-sep|. Share = sum over fibers whose *base* predicted fiber is defective (ring Euler ≠ 0, axon touches background, or axon > 1 component; `day5_analysis.py` flags) ÷ sum over all such fibers. Fibers matched in only one condition are reported separately (count and their |g error| sum) as a sensitivity, not part of the rule.
  - H5a/H5c computed as §7.2: fiber-weighted g-MAE with equivalent-circle g at IoU > 0.5; 1,000-resample paired cluster bootstrap over overlap groups (D-22); H5c guards on the lower CI bounds of ΔF1@0.5 and Δrecall (micro).
  - Base = D-11 `semantic_to_paired_instances` on the T-21 out-of-fold semantics; H5c = frozen `semantic_to_paired_instances_h5c` (7c673ca, unchanged since).
  - Same run gives D-03's 3-fold C1 numbers on all 266 out-of-fold images (taxonomy shares, O-sel strict/broad, O-sep gains); the 53 dev images are included there because C1 is not an H5 claim.

- **19 Nov, tranche B re-costed; correction to the 16/18 Nov entries.**
  - The 16 and 18 Nov entries said tranche B's ≈ $16.4 "was costed at the GPU rate alone" and must be redone. **That was wrong.** D-36's per-run figure (≈ $4.1 per 80-epoch arm) already used T-21's billed all-in rate (≈ $1.21/h): 80 × ≈ 145 s ≈ 3.2 h + final validation ≈ 3.4 h × $1.21 ≈ $4.1. The Dataset502 timing run (143.5 s/epoch, 18 Nov) confirms the per-epoch time for TEM1.
  - **Where B0's overrun really came from:** the inference items (ASTIH TEM1/TEM2 prediction, B1 on four outside sets; estimated "≈ $1" with no timing basis) cost ≈ $3.6, including one rerun of the TEM1 predict job. Training estimates were accurate (reference: ≈ 6.3 h, ≈ $7.6 est. vs ≈ $7.9 actual).
  - **Tranche B now:** R1–R4 at 80 epochs ≈ 4 × $4.1 ≈ $16.4; the held-out-mouse predictions come from each arm's final validation (no separate job). Cap $17 leaves ≈ $0.6 of margin, so **any extra inference (e.g. TTA or a fold ensemble for t_k) must be timed and costed before it runs**, and each arm is launched with `--max-gpu-hours 3.5`.
  - Budget left: $75 − $40.23 = $34.77 against caps B $17 + C $15.3 = $32.3.
  - The 18 Nov status snapshot and the self-study Q&A carry the same wrong sentence; they are corrected by this entry (status snapshot) and an added Q&A note.

- **19 Nov, Phase 3a scored (H5 + 3-fold C1).** `scripts/run/phase3a_h5.py` on 266 out-of-fold images, local M4 (6 workers ≈ 20 min, owner approved the local run). Smoke test on 2 images first (sample_0002, sample_0100; numbers only used to time the run).
  - **H5a holds:** O-sep −52.7%, Δg-MAE −0.0085 [−0.0096, −0.0073]. **H5b holds:** defective 25.4% of fibers, 49.0% of \|g error\|, 61.5% of O-sep's reduction. **H5c fails:** frozen rule captures 27.7% of O-sep's gain (needed ≥ 50%); its Δg-MAE CI excludes 0 and both guards pass. Dev's in-sample 54% shrank to 28%, as §7.2 anticipated.
  - **Gate 3a = row 3 of §7.2: "C2 for morphometry becomes a candidate (new budget decision)".** Not started: it needs an owner decision on budget (remaining $34.77 vs caps B $17 + C $15.3 = $32.3; a C2 run would compete with C3).
  - **3-fold C1 numbers (D-03):** all 266: F1 0.892, broad selection 79.5%, strict 16.0%, separation 3.8%; O-sel broad +0.084 F1 [0.074, 0.094] vs O-sep +0.003. Dev headline (78.9%) replicates.
  - Expectation vs result: H5c expected to shrink (stated 16 Nov); it shrank below the bar. Expectation is not rewritten.
  - Remaining Phase 3a item: exploratory AxonPath repeat (our models only).
  - **Exploratory AxonPath repeat done** (`05-results` §10.3): O-sep −24.6% [21.1, 28.9], H5c captures 13% [−4, 29], defects carry 39% of g error. Grouping still matters out of domain but less; context only. **Phase 3a complete except the Gate 3a budget decision.**

- **19 Nov, owner decisions after Phase 3a:** **D-40** C2 deferred (H5 reported in C1 as a measurement finding); **D-41** C3 CPU prep now, tranche-B GPU only after the owner confirms a timed cost. Next IDs: D-42, T-26, H10.

- **19 Nov, D-42: T-24 operational choices (fixed before any T-24 label, candidate or weight is built; none has been).**
  - **Fiber unit and stratum:** fibers = complete pairs from `astih_to_pairs` on the native TEM1 grid; g = √(axon area / fiber area); eccentricity of axon ∪ myelin (`regionprops`). Stratum = g > 0.85 or g < 0.65 or eccentricity > 0.9 (§7.6). Deleted fibers become background (0) in both compartments; ignore-label (border/incomplete) pixels stay 3. Then resized to the 2.152 nm grid exactly as Dataset502 (nearest).
  - **Deletion draw (seed 0):** each training stratum fiber deleted with p = 0.9; each remaining training fiber with p = 0.07. Test mice keep full labels (scoring uses protocol truth = full − stratum).
  - **Second labelling draw (r̂):** 136 random non-stratum training fibers; draw 1 = their simulated status, draw 2 = independent Bernoulli(0.93). r̂ from discordance among fibers labelled at least once, P(disc) = 2(1−r)/(2−r). r sweep 0.88–0.96 is a CPU sensitivity on q, not an extra GPU arm.
  - **Candidates (training images, 2.152 grid):** union of (i) D-18 `ring_candidates` holes on the simulated labels (ds 4, px 2.152) and (ii) B1 zero-shot paired instances (D-11) overlapping no remaining labelled fiber by ≥ 50% of their area. A hole inside a B1 instance takes that instance's footprint; a hole with none is dilated by 0.43 × its equivalent radius (g ≈ 0.7). Footprints are dilated 2 px into background only; overlapping candidates are merged.
  - **t_k:** mean B1 zero-shot fiber probability (1 − p_background) over the footprint (B1's mirrored inference from T-22), **Platt-calibrated** on the simulated expert subset (real fiber vs not). This replaces D-37's "temperature scaling on dev" for T-24, because dev is another domain; on our data (R7) D-37's rule stands.
  - **Simulated expert subset:** 101 random training candidates (T-20's size), labelled from the complete GT as missed-normal / stratum / not-a-fiber (candidate overlapping a GT fiber by IoU ≥ 0.5 = real).
  - **a(x):** L2 logistic regression, stratum vs normal, on the expert subset's real fibers, features from the **same pipeline for every fiber** (B1 semantics inside the footprint): equivalent g, outer diameter, myelin thickness, eccentricity, solidity, ring contrast. AUC of â vs the true stratum is reported on all candidates.
  - **q_k = t(1−a)(1−r̂) / (1 − t(1−a)r̂)**; R4 weight w_k = 1 − q_k on the candidate's background pixels; labelled pixels weight 1. *(Superseded before any training by D-43: q = t(1−a). Round 2 adds D-44–D-46.)*
  - **Arms:** R1 = simulated labels. R2 = R1 + every candidate footprint's background pixels → ignore (3). R3 = R2's footprints moved, per image, to random positions lying wholly on R1 background (same pixel budget, seed 0). R4 = R1 labels + a weight channel multiplied into CE (reduction none) and the Dice `loss_mask` *(as built: down-weight levels d = 0–20, weight 1 − d/20, `SoftWeightDCCE`)*.
  - **No per-image random effect in T-24 (deviation from D-37's T-24 line):** the simulated omission is i.i.d. across images by construction, so a random effect would only estimate zero variance. It stays in the selection model for our data (R7), where the 2.2× over-dispersion was observed.
  - **Storage:** arm label sets are made locally; preprocessed seg files are rebuilt locally; image files are copied on the Volume server-side from Dataset502 (identical pixels and plans), so only seg files are uploaded.

- **19 Nov, T-24 CPU build (D-41/D-42/D-43).**
  - **Simulation** (`t24_simulate.py`, `results/phase3b/t24_sim_summary.json`): training 94 images / 12 mice / 4,824 fibers; stratum 1,214 (thin 355, thick 578, oblique 532); deleted 1,081 stratum + 230 random = 27% of training labels. Test 64 images / 8 mice: 2,179 known-positive normal fibers, 850 stratum. Second draw: r̂ = 0.953 (true 0.93).
  - **Probabilities:** B1 zero-shot softmax for the 94 training images downloaded from the Volume (≈ 10 GB, free egress; two corrupt downloads caught by a full-decompression check and re-fetched).
  - **Candidates** (`t24_candidates.py`): 1,169 (B1 1,133 + D-18 36): 215 missed normals (93% of random deletions), 834 stratum (77%), 120 not fibers. Raw t AUC real-vs-not 0.89.
  - **Selection model** (`t24_build_arms.py`, `t24_selection_summary.json`): expert subset 101 (93 real, 76 stratum). â AUC stratum vs normal 0.74 (eccentricity and low g dominate). **D-43 correction:** q = t(1−a); mean q missed normal 0.24 / stratum 0.15 / not-fiber 0.06; AUC of q for missed normals 0.76. Under D-35's formula the means were 0.017 / 0.010 / 0.003 (R4 would have equalled R1).
  - **Arms:** R2 ignores 97.2 M pixels; R3 97.0 M (D-43 construction); R4 down-weight levels median 4/20 on missed normals, 2/20 on stratum, 1/20 on not-fibers.
  - **Trainer:** `nnUNetTrainer_80epochs_ckpt10` (R1–R3), `_softw` (R4). Unit tests: loss equals nnU-Net's at weight 1; zero-weight pixels get no gradient. Local MPS smoke (4 cases, small patch): 2-channel targets pass all 6 deep-supervision scales, weight levels stay integral 0–20 through augmentation (25 batches), train/val steps run.
  - **Expectation, stated now:** the q separation is modest (AUC 0.76), so any R4 advantage over R2 will be small; the design report's theory (gains only on ambiguous fibers) predicts the same. H9 is not changed.
  - **Scoring script** `t24_score.py` written before any arm is trained.


- **19 Nov, paused by the owner.** All local processing, downloads and GPU work paused; nothing running locally or on Modal. Two decisions deferred to a later discussion: (1) local preprocessing of the four T-24 arm datasets (`t24_nnunet_datasets.py`, ≈ 30–45 min CPU, ≈ 15 GB); (2) opening tranche B (R4 first with a live timing check, then R1–R3, each capped at 3.5 GPU-h; expected $16.40, worst case $16.94 vs cap $17; project would reach ≈ $57 of $75). Spend unchanged at $40.23.

- **23 Nov, resumed by the owner ("continue from where we left off … continue working with [the Modal account]").** This opens the two decisions deferred on 19 Nov: local preprocessing of the T-24 arms and tranche B.
  - **Audit of "done" work before resuming:** working tree clean and in sync with origin; nothing running locally or on Modal; T-24 intermediates complete (158 cases = 94 train + 64 test in gt_pairs, labels_R1, arms R1–R4 and R4_d; 94 candidate maps and 94 B1 probability files; 64 reference predictions); Dataset502 complete on the Volume (474 preprocessed files); Phase 3a and 3b result files present. Modal profile confirmed `muhammadfaheem-mansha`.
  - **Preprocessing** (`t24_nnunet_datasets.py`): Datasets 503–506 built in ≈ 6 min (not the 30–45 min estimated). The script's byte-identity check on image files printed False: the blosc2 containers differ in bytes, but a full decode shows **pixels and case properties (bbox, spacing, shapes) equal to 502's for all 632 image files**, so the server-side copy from 502 stays valid.
  - **Label check:** every arm's preprocessed seg equals its label map inside the crop box; the 64 test cases equal 502's labels in every arm (including the original TEM1 ignore label 3, which the test GT already carries; R1's 0.73 M ignore pixels are those, not simulation); R4's second channel equals the d map on training cases and is 0 on all test cases.
  - **Upload:** the Volume is V1, so `modal volume cp -r` is unavailable; seg/pkl/json/gt files are uploaded with `upload_dir.py` and the 158 image files are copied by name from 502. `upload_dir.py` hung once again (40 files, then no progress for 10 min); it now runs under a 480 s watchdog with resume, and gained a `--no-skip` flag for folders seeded from another dataset.
  - **R4 dataset on the Volume** (Dataset506): 636 files, every size equal to the local file (seg/pkl/json/gt) or to 502's image file. R1–R3 uploads follow the same path. Tranche B launch (R4 first, `nnUNetTrainer_80epochs_ckpt10_softw`, `--max-gpu-hours 3.5`) is waiting for an explicit go from the owner in chat; no GPU spend yet. Spend unchanged at $40.23.
- **23 Nov 15:00 PKT, tranche B opened by the owner ("Go and proceed. Run all of the next and remaining modal processes").** All four arms launched detached on L4, each `--max-gpu-hours 3.5` (worst case $16.94, cap $17): R4 `ap-t3vx2mYmeNopKqhDJz2Mpp` (506, `_softw`), R1 `ap-Q4SoeVOt23g5ROHnkaEKup` (503), R2 `ap-ZzIqZnHO8GAGIaiLNg7Phu` (504), R3 `ap-ATk1IkayOieIQemLeGFfcg` (505). R1 and R2 started training at once; R4 and R3 were queued for L4 capacity (no cost while queued). Next: when each finishes, download fold_0/validation PNGs to data/predictions/t24/R*/, run `t24_score.py`, decide H9; record billed cost.
- **24 Nov, tranche B status and R1/R2 rerun.**
  - **R3 and R4 completed** (80 epochs, ≈ 148 s/epoch, ≈ 3.45 h each; final validation Dice R3 0.883, R4 0.886 on the 8 test mice; billed $4.21 and $4.18).
  - **R1 and R2 were killed after 1–2 epochs (my error).** Both stopped at ≈ 15:10 PKT on 23 Nov, the moment the four local `modal run --detach` clients were killed to let the owner close the IDE; the ledgers show a single attempt each. R3/R4 were still queued for an L4 then and were unaffected. **Lesson:** killing a `modal run --detach` client can stop a running call; launch long jobs with `modal deploy` + `Function.spawn` (no local process involved). Billed $0.13 + $0.19.
  - **Tranche B cap raised to $17.5 by the owner** (asked in chat): spent $8.70; R1 + R2 rerun ≈ $8.40 (worst $8.47) → ≈ $17.1–17.2. Project ≈ $57.4 of $75 when done.
  - **Rerun:** partial fold_0 folders and spent ledgers for 503/504 deleted on the Volume; app deployed (`ap-PkhNi1laCdNbA0wE6vUqDR`); spawned `fc-01M84YK73H3RTQ8HC2GJF142AP` (R1) and `fc-01M84YK7BSAPGJJ3WY59NB3QTA` (R2), each `--max-gpu-hours 3.5`; queued for L4 at 00:37 PKT.
  - **Interim scores (R3, R4, reference; H9 not decidable until R1/R2):** normal recall R3 0.971, R4 0.973, ref 0.995; violation R3 0.707, R4 0.744, ref 0.958; hard-normal recall R3 0.950, R4 0.964, ref 0.988; protocol F1 R3 0.840, R4 0.839, ref 0.819; g-MAE R3 0.029, R4 0.026, ref 0.021. R4 − R3 on the primary is +0.003 (small, as stated before training). Not interpreted further until all arms are in.
- **24 Nov, R2 moved to A10G (owner: "if L4 is not free … move to the next available option"; budget available ≈ $32).** R1 (`fc-01M84YK73H3RTQ8HC2GJF142AP`) got an L4 and is training. R2's L4 call was still queued, so it was cancelled and respawned on **A10G** (`fc-01M85078CY44FTWP2Q0Y777HK1`, `with_options(gpu="A10G")`; Modal's `with_options` takes one GPU type, not a fallback list) with `--max-gpu-hours 4.5`, since A10G speed for this job is untimed (worst case ≈ 4.5 h × ≈ $1.5/h ≈ $6.8). **Deviation to report:** R2 trains on a different GPU from R1/R3/R4; same plans, batch size, epochs and seeds-policy, so only floating-point nondeterminism differs (already present between any two runs). `results/phase3b/t24_scores.json` currently holds the interim R3/R4/ref scores; it is overwritten by the full run.
- **24 Nov, T-24 complete; H9 fails (pre-registered rule applied as written).**
  - **Runs:** R1 (L4, 80 epochs, ≈ 142 s/epoch, val Dice 0.871) and R2 (A10G, 80 epochs, ≈ 98 s/epoch, preempted twice and resumed from the epoch-30 checkpoint each time, val Dice 0.911) finished; all four arms have the 64 test-mouse predictions. The A10G was ≈ 1.45× faster than the L4 for this job; worth considering for later runs.
  - **Cost:** tranche B billed **$16.64** (R3 $4.21, R4 $4.18, killed R1/R2 $0.32, rerun R1+R2 $7.93) against the raised $17.5 cap. **Project spend $56.87 of $75; $18.13 left.**
  - **Scores** (8 held-out mice; 2,179 normal, 850 stratum, 727 hard-normal test fibers; `results/phase3b/t24_scores.json`):

    | Arm | Normal recall | Violation | Hard-normal recall | Protocol F1 | g-MAE |
    |---|---|---|---|---|---|
    | R1 naive | 0.961 | 0.667 | 0.952 | 0.841 | 0.028 |
    | R2 hard ignore | **0.987** | 0.855 | **0.977** | 0.832 | **0.023** |
    | R3 random ignore | 0.971 | 0.707 | 0.950 | 0.841 | 0.029 |
    | R4 selection-gated soft | 0.973 | 0.744 | 0.964 | 0.839 | 0.026 |
    | Reference (full labels) | 0.995 | 0.958 | 0.988 | 0.819 | 0.021 |

  - **H9 decision: fails on all three conditions** (above). No rescue analysis replaces the rule.
  - **What it means (descriptive, not a new hypothesis):** on this benchmark, the one lever that matters is *how much* of the candidate background stops being taught as background. R2 removes all of it and recovers most of the normal-fiber recall lost to omission (0.961 → 0.987 of the reference's 0.995), but it also brings back the protocol-excluded fibers (violation 0.667 → 0.855), because the candidate set is 71% stratum fibers and ignoring them removes the only signal that they should be left out. R4 down-weights only partly (mean weight loss ≈ 0.15–0.24), so it lands between R1 and R2 on both axes, and is no better than spending the same ignore budget at random (R3). With â AUC 0.74 and q AUC 0.76, the selection model did not separate missed normals from protocol exclusions well enough to get the recall of R2 without its violations. The expectation written on 19 Nov (small gain at most) was borne out on the R3 comparison; the R2 comparison is a clear loss.
  - **Caveats:** one seed per arm; R2 trained on a different GPU type (A10G) from R1/R3/R4 (same recipe and data; only numerical nondeterminism differs); the simulated omission is an idealisation (i.i.d., known stratum).
  - **Consequence for C3:** the paper as designed (selection-gated soft ignore beats hard ignore) is not supported by the pilot. Options for the owner, not decided here: (a) drop C3 as a methods paper and fold T-24 into C1 as evidence that selective omission is learnable and that hard ignore trades violations for recall; (b) a new, separately pre-registered variant (e.g. a better a(x), or hard-ignore gated by â) — would need a fresh hypothesis and budget; (c) write T-24 up as a benchmark/negative-result contribution. Tranche C does not open.
- **24 Nov, post-hoc audit of why R4 lost (owner: "probe deeper … error, oversight … understanding and code"). Exploratory; the H9 decision stands.** *(Deepened the same day; the root cause behind oversight 2 is D-44, see the next entry.)*
  - **Code: no bug found.** `SoftWeightDCCE` equals nnU-Net's loss at weight 1, gives zero-weight pixels no gradient (tests), weight levels survive augmentation (smoke run), preprocessed weight channel equals the d map (23 Nov check), the direction is right (high q → low weight), validation strips the channel.
  - **What R4 actually did:** pixel-weighted mean weight on missed normals **0.73** vs on stratum fibers **0.76** (not-fibers 0.92); only 6% of missed normals got weight ≤ 0.5. R4 was in effect a uniform ≈ 25% down-weight of all candidates, i.e. a mild R2, which is why it sits on the R1–R2 line: recall above that line at its own violation R4 +0.002 [−0.003, +0.009], R3 +0.005 [−0.004, +0.015] (neither beats the trade-off).
  - **Oversight 1, model form (ours):** a(x) was **linear** in g, but the stratum is two-sided (g > 0.85 **or** g < 0.65, or ecc > 0.9); a linear term cannot express "too high or too low". The B1 features are accurate (corr with truth: g 0.92, ecc 0.93), so the features were not the problem. Same 101-candidate subset with band terms ((g − 0.75)², ecc above 0.8): â AUC 0.74 → 0.80, q AUC 0.76 → 0.82, pixel weight missed/stratum 0.70/0.79.
  - **Oversight 2, too few examples:** the T-20-sized expert subset holds 93 real fibers of which only **17 normal**. With all 1,049 real candidates (5-fold CV, so leak-free), the same B1 features reach AUC 0.89 (band logistic) / 0.91 (boosting); with the true g/ecc the ceiling is 0.95. 38% of real unlabelled fibers lie within 0.03 of a g cut, so some confusion is irreducible.
  - **Oversight 3, the hypothesis (ours):** H9 asked R4 to beat R2 on recall alone. R2 removes *all* background push on candidates, so on recall it is the ceiling of any weighting over the same candidates; R4 could only win by being better on the recall–violation trade-off, which H9 judged only through the R1-relative guard. A better-posed test: recall at matched violation (or the frontier), against R2, R3 and an oracle.
  - **Oversight 4, statistics:** the CIs resample mice, not training runs; with one seed per arm, differences of ≈ 0.003 (R4 vs R3) are within likely seed noise.
  - **Structural, not an error:** the benchmark makes missed normals 20% of real unlabelled candidates (stratum deleted at p = 0.9, others at 7%), so even a good posterior gives most candidates low q; the method can only help if a(x) is sharp.
  - **Most informative next run (proposal, not started; needs a new pre-registered hypothesis and the owner's yes):** R6 oracle ignore (ignore exactly the missed normals, keep stratum as background), ≈ $3.3 on A10G. If even the oracle does not beat the R1–R2 frontier, the selection-gated idea is dead on this benchmark; if it does, a corrected a(x) (band terms, larger subset) is worth one more arm (≈ $3.3).
- **24 Nov, deeper probe and round 2 set up (owner: "correct your mistakes and all other gaps … go deeper and wider … re-run the tests … budget of at least $20").** Exploratory findings before any round-2 training (`scripts/run/t24_probe.py`, `results/phase3b/t24_selection_v2_summary.json`):
  - **Ruled out:** simulated labels are exact (0 deleted-fiber pixels left labelled, 0 kept-fiber pixels lost); candidate footprints cover deleted fibers well (mean pixel coverage 0.92 random / 0.75 stratum; ≥ 0.8 coverage for 93% / 73%), so R2's and R4's reach is not the limit; loss code, weight channel and augmentation were already verified (previous entry).
  - **Root cause (the smoking gun): the selection model ignored the labelled fibers.** Of 4,411 B1 instances on the training images, 3,278 sit on still-labelled fibers (3,106 normal, 103 stratum, 69 no GT match). Random omission makes missed normals a random sample of normals, so these are thousands of valid "normal" examples; round 1 learned "normal" from 17. That is the PU idea D-35 itself named (SAR-PU) but round 1 did not implement (**D-44**).
  - **Effect of the fixes on the selection model** (evaluated on the 1,068 non-expert candidates; the decisions used expert-subset information only):

    | Selection model | â AUC | q AUC | pixel weight missed normal / stratum |
    |---|---|---|---|
    | Round 1 (linear, expert-only) | 0.73 | 0.76 | 0.73 / 0.76 |
    | + band terms (expert-only) | 0.80 | 0.82 | 0.70 / 0.79 |
    | PU, linear logistic | 0.73 | 0.75 | 0.73 / 0.76 |
    | PU, band logistic | 0.85 | 0.86 | 0.72 / 0.83 |
    | PU, gradient boosting + band, prior shift (uncalibrated) | 0.87 | 0.87 | 0.32 / 0.75 |
    | **D-46: + one-input Platt on the expert subset (R4b)** | 0.87 | 0.86 | **0.68 / 0.89** |

  - **Learning: AUC is not enough; calibration decides the weights.** The uncalibrated PU model over-predicts missed normals (mean q 0.32 vs actual 0.185); calibration on only 17 expert positives under-predicts (mean 0.135, top bin 0.64 vs actual 0.94). A posterior-weighted soft ignore is therefore weak whenever the calibration set is small: the expert set limits R4b even with a good ranking. This motivates R4h (hard ignore of the top K = round(Σq) = 161 candidates: 49% of missed-normal pixels vs 6% of stratum pixels, precision 0.66), which uses q only as a ranking.
  - **The protocol is only partly learnable by a segmenter (round-1 test data, `score_fibers.csv`).** Share of stratum test fibers still found, by depth into the stratum (distance past the nearest cut; ecc scaled ×0.5): < 0.02 → R1 0.80 / R2 0.95 / ref 0.99 (n = 337); 0.02–0.05 → 0.64 / 0.83 / 0.97 (266); > 0.05 → 0.51 / 0.76 / 0.90 (247). By part, R1 still finds 83% of oblique, 73% of thick and 58% of thin stratum fibers. A pixel-level network cannot "decline" a fiber because of a global threshold on g or eccentricity, least of all near the cut, so every arm has a high violation floor; this is why the endpoint must be a trade-off (frontier excess), not violation alone. It also limits what any C3 method can claim on this benchmark: gains come from recovering missed normals at a given violation, not from learning the protocol.
  - **Round 2 built (T-26):** arms R6/R4b/R4h → Datasets 507/508/509, preprocessed locally (≈ 5 min); decoded image pixels and case properties equal to 502's for all 474 image files; every seg equals its arm map inside the crop box; test cases equal 502's labels; R4b's weight channel equals its d map and is 0 on test cases. R1b reuses Dataset503 with the identical `nnUNetTrainer_80epochs_ckpt10_rep2`.
  - **Docs aligned:** the §6 entries of 16–24 Nov that had been appended below §7.6 were moved back into §6; stale design lines (D-35's q formula, "0–100" weights, D-37's random effect for T-24) now point to what was built.
- **24 Nov, tranche D launched (T-26, round 2).** Datasets 507–509 uploaded and verified (every file size equal to local or to 502's image; the server-side image copy for 508 hit Modal's "too many layers" rate limit once and was resumed with 2 threads). App redeployed with `nnUNetTrainer_80epochs_ckpt10_rep2`; spawned on A10G with `--max-gpu-hours 2.8`: R1b `fc-01M86ME251ZN24TR4HHW5GC2ET` (503, rep2), R6 `fc-01M86N2GYCKW3S23BSMG52229Q` (507), R4b `fc-01M86N2H70YA2RJNGCXYK1EG2K` (508, softw), R4h `fc-01M86N2HFP7DXKWA77VNY7EPAC` (509). All four started at once. Scoring (`t24_score.py`, H10 block) was dry-run on stand-in predictions before results exist.
- **24 Nov, round 2 results (T-26): H10a, H10b and H10c all fail** (`results/phase3b/t24_scores.json`; 05-results §11.2).
  - **Runs:** all four ran epochs 0–79 in one log each (no preemption), 93–96 s/epoch on A10G; 64 test PNGs each, pulled to `data/predictions/t24/{R1b,R6,R4b,R4h}/` (PNGs, `summary.json` and training log only; the validation `.npz` files stay on the Volume). **Tranche D billed $13.88** (app `ap-PkhNi1laCdNbA0wE6vUqDR`, 24 Nov) against est. ≈ $14 / worst ≈ $16.5. **Project spend $70.75 of $75; $4.25 left.**
  - **Pipeline check before reading the result** (the oracle failing was unexpected): R6's raw training labels hold exactly 23,167,775 more ignore pixels than R1's (= the build summary), and the preprocessed `_seg.b2nd` files keep them (label 3: 23.90M in 507 vs 0.73M in 503; 97.90M in R2's 504); R6's log shows Dataset507 plans and splits. The oracle trained on what it was meant to.
  - **Scores** (normal recall / violation / hard-normal recall / g-MAE): R1b 0.963 / 0.698 / 0.950 / 0.028; R6 0.965 / 0.684 / 0.953 / 0.025; R4b 0.969 / 0.716 / 0.957 / 0.026; R4h 0.962 / 0.686 / 0.950 / 0.027 (round 1 for reference: R1 0.961 / 0.667, R2 0.987 / 0.855, R3 0.971 / 0.707, R4 0.973 / 0.744).
  - **Frontier excess** (mouse-bootstrap 95% CI): R6 +0.0023 [−0.0049, +0.0095]; R4b +0.0014 [−0.0068, +0.0092]; R4h −0.0008 [−0.0119, +0.0110]; R1b −0.0020 [−0.0049, +0.0013], so N = 0.0020; R3 +0.0045, R4 +0.0022 (round 1). E − E(R3): R4b [−0.0117, +0.0034], R4h [−0.0152, +0.0033]. With R1b as the line's low end every E rises by ≈ 0.002 (R6 +0.0044) and no verdict changes.
  - **Expectations vs outcome:** R6 was expected at E ≈ +0.02 (≈ R2's recall at R1's violation); it got +0.002, recall 0.965 vs R1's 0.961. **That expectation was wrong.** R4b (expected +0.003–0.006, likely fail) and R1b (0 ± 0.005) were as expected; R4h (expected +0.008–0.012) was not.
  - **Pre-registered consequence (§7.7):** "H10a fails" → C3 as a methods paper is dropped and T-24 is reported as a benchmark result in C1 (D-48). Tranche C stays closed.
  - **What the oracle shows (exploratory reading, not a new hypothesis):** ignoring *exactly* the randomly missed normal fibers (23.2M px, 92% footprint coverage of them) recovers almost none of the recall R1 lost; R2's +0.026 recall therefore comes mainly from ignoring the stratum and non-fiber candidates (97.2M px), the same act that raises violations. So on this benchmark the 7% random omission is close to harmless to nnU-Net (it learns through that label noise), and the recall–violation trade-off is driven by the *protocol exclusion*: fibers deliberately labelled background teach the network to leave similar-looking normal fibers out. **The error in our understanding since 15 Nov (D-35):** we read R1's recall loss as caused by the missed normals and built C3 to recover them; the oracle says the loss is caused by the excluded stratum. No selection model over these candidates had headroom. This connects to H8 (selective labelling creates hidden stratification, which held on outside data) and belongs in C1.
  - **Noise lesson:** R1 and its replicate R1b differ by 0.031 in violation and 0.002 in recall; single-run violation differences of ≈ 0.03 are within run-to-run noise (H9's violation gap of +0.076 is still beyond it).
  - **Caveats:** one seed per arm (R1 twice); the benchmark's omission rate (7%) and stratum rule are ours; a higher random-omission rate might leave room that 7% does not. Not tested; no budget is left for it ($4.25).
- **25 Nov, T-27 C1 paper, first full draft (Phase 4).**
  - **Location:** `docs/paper/`, which is git-ignored and never committed (owner rule, 25 Nov).
  - **Venue and template:** MIDL 2027 full paper, official MIDL LaTeX template (`midl.cls` v1.5). It fits a pre-registered analysis paper and is where ASTIH appeared. SIPAIM 2026 is already over, and its 4-page IEEE format is too small for this paper.
  - **Title:** "Selection, not pairing: what fiber-level errors in TEM axon–myelin segmentation actually measure".
  - **Size:** 8 pages of main text plus appendices A–F; 13 pages in all.
  - **Figures** (`docs/paper/scripts/make_figures.py`): built only from committed metric files; no challenge images are used.
  - **Story:** the evaluator, then selection 79.5% vs separation 3.8%, then the label effect (H6) and hidden stratification (H8), then the controlled benchmark (H9/H10 negative, oracle shows that random omission is harmless), then morphometry (H5, the g-MAE gaming curve).
  - **Strengthening list** (`docs/paper/README.md`):
    1. Expert ratings (T-20).
    2. Organiser protocol confirmation (T-19).
    3. ASTIH notice (D-38).
    4. Omission-rate sweep and seeds; needs budget.
    5. TEM1 (CC-BY) qualitative figure.
    6. A second trained architecture.
    7. H4.
    8. Missing CIs.
    9. Taxonomy sensitivity.
    10. Verify three references.
    11. Anonymous code release.
    12. Check the MIDL 2027 call.
  - Next IDs: D-49, T-28, H11.
- **25 Nov, reviewer-lens audit of the C1 draft (T-28, D-49).** The draft was read as three reviewers: methodologist, EM domain expert, ML reviewer. 16 gaps found; full fixes and costs are in `docs/paper/REVIEW_PLAN.md`.
  - **Could sink the paper:**
    - G1, "selection dominates" shown only for nnU-Net pixels. Fix: a fine-tuned Cellpose-SAM pair (fiber and axon instances), GPU.
    - G2, one seed and one omission rate in the benchmark, and the complete-label reference trained 150 vs 80 epochs. Fix: R0 at 80 epochs, R1/R6 at 35% random omission, seeds; GPU.
  - **Likely weaknesses:**
    - G3, realism of the simulated stratum. Fix: compare B1's unlabelled predictions on our data with labelled fibers.
    - G4, missing CIs.
    - G5, taxonomy sensitivity to detector settings and the IoU threshold.
    - G6, ranking across labs (H4, §7.8).
    - G7, no micrographs. Fix: TEM1 is CC-BY.
    - G8, endpoint switch H9 → H10. Fix: commit hashes, and present H9 as primary.
    - G9, novelty against TIDE.
    - G12, expert-free selection evidence.
  - **Minor:** G10 recommendations (optional R7 explicit-exclusion arm), G11 GQ evaluation, G13 references, G14 anonymous code, G15 venue timing, G16 prior work on this data.
  - **References checked:**
    - Chuter = *Bioengineering* 13:647 (2026);
    - Bukas = MICCAI 2026 Workshops (HAIC), LNCS 17279;
    - AxonPath = Zenodo models 10.5281/zenodo.22982902 and data 10.5281/zenodo.23084690 (preprint in preparation).
  - **MIDL 2027 call:** not posted (25 Nov). Porto, 14–16 Jul 2027; past full-paper deadlines were 10 Dec 2025 and 31 Jan 2025.
  - Next IDs: D-50, T-29, H11.
- **25 Nov, T-28 CPU fixes done** (`05-results` §12; paper updated; main text still 8 pages).
  - **G4 CIs:**
    - B1 broad selection 79.5% [76.2, 82.8] on ours vs 3.4–10.7% outside.
    - R6 − R1 recall +0.005 [−0.002, +0.010].
    - **The mouse bootstrap misses training noise:** R1b − R1 violation is +0.031 [0.016, 0.046].
  - **G5:** strict selection is 13.1–17.1% over 9 detector settings; broad stays at 79.5%; at IoU 0.75, broad 66.5% vs separation 4.8%. The headline is robust.
  - **G3:** B1's unlabelled predictions on our data are 25.5% / 47.6% in the simulated stratum vs 9.4% of labelled fibers. The simulation mirrors the real protocol.
  - **H4 fails:** the F1 order reverses on TEM1 (AxonPath first), while the g-MAE order reproduces with all CIs. Exploratory reading: F1 ranks partly measure agreement with the protocol. GQ₀.₁ is order-stable across the two labs.
  - **G7:** a TEM1 qualitative panel, now Fig. 2c.
  - **G8:** registration commits and dates are in Appendix A; H9 is presented as the primary result.
  - **G9–G12:** writing fixes made.
  - **G13:** references verified. Three new entries still lack first names.
  - **G14:** `scripts/release/make_anon_release.py` builds `docs/paper/anon_release/` (177 files; the anonymity check passes); publishing is the owner's step.
  - **G16:** no SIPAIM 2026 challenge results or papers are public (challenge repo last updated 11 Nov).
  - **Still open, GPU** (owner budget): G1 (second architecture, ≈ $5), G2 (R0 at 80 epochs, R1/R6 at 35% random, seed 1; ≈ $17.5), optional G10 R7 (≈ $3.5).
- **26 Nov, T-29: the C3 methods experiment is now a full section of the C1 paper** (owner: "include this story… every meaningful experiment… no need to worry about length").
  - **New §6 of the paper** (`docs/paper/sections/c3.tex`) covers:
    - the formal SAR-PU setup and the selection model q = t(1−a), including the D-43 correction of the doubly conditioned formula;
    - the weighted loss;
    - benchmark construction (TikZ design diagram) and composition tables;
    - an arms table with pixel budgets;
    - round 1 / H9;
    - the audit (no bug; four design errors; feature ceiling);
    - round 2 / H10 with the frontier-excess equation, pre-registered consequences and written expectations;
    - a full results table with CIs and paired differences;
    - what the oracle reveals (random misses harmless, violation floor, noise);
    - six lessons.
  - **New figures** (`scripts/run/paper_fig_c3.py`; metrics in `results/paper/c3_extras.json`):
    - selection-model diagnostics: q distributions; pixel weights by class (round 1 0.73 / 0.76; round 2 uncalibrated 0.31 / 0.70; R4b 0.68 / 0.89); share of pixels each hard-ignore arm removes;
    - the frontier with CIs for every arm;
    - the violation floor by depth inside the stratum (R1 0.79 / 0.66 / 0.52 / 0.60; complete labels 0.99 / 0.98 / 0.95 / 0.87);
    - footprint coverage (random 0.92, stratum 0.75).
  - **New appendices I–Q** (`sections/appendix_extra.tex`) cover every other experiment:
    - data audit and completeness table;
    - overlap groups, the registration bug and the ceiling;
    - pairing-rule check and GT violation baseline;
    - training runs;
    - error breakdown for every model and 3-fold table;
    - morphometry details (g definitions, ring topology, H5c dev variants, H5 on 213, AxonPath exploratory);
    - ASTIH reproduction and zero-shot transfer;
    - fingerprint and provisional H7 (labelled provisional);
    - spending.
  - **Size:** the paper is now 30 pages. A submission version must cut back to 8 + appendix.
  - Next IDs: D-50, T-30, H11.
- **26–27 Nov, T-30 / tranche E (D-50, H11): second model family trained on our labels.**
  - **Runs:**
    - A smoke run at batch 8 ran out of memory on the A10G (ViT-L); batch 2 worked.
    - Fiber and axon Cellpose-SAM fine-tunes ran 100 epochs each, 42 s/epoch, 70 min, no restarts (`fc-01M8BRJ056RKJ4EAA81FEVP9AQ`, `fc-01M8BRJ0E5AAATV1C8KDAPYWHH`), launched by deploy + spawn.
    - Models (1.2 GB each) are local in `data/models/g1_cellpose/` and on the Volume under `runs/g1_cellpose/`.
  - **Cost:** **tranche E billed $3.76** (est. ≈ $3, worst ≈ $4.6). **Project $74.51**; the owner raised the Modal limit on 26 Nov.
  - **Inference:** local MPS, ≈ 21 s/image; 53 dev images and 64 held-out TEM1 images.
  - **H11a fails** (rule §7.9, `ab7c273`):
    - CP-FT F1 0.894 [0.873, 0.913], so the "inconclusive" clause (F1 < 0.80) does not apply.
    - Broad selection 20.5% [11.1, 29.1] of 322 errors (strict 8.1%); separation 0%; 256 errors (79.5%) are labelled fibers it misses.
    - Precision 0.954, recall 0.842, g-MAE 0.0127.
    - O-sel⁺ +0.020, O-sep +0.0004.
  - **H11b holds:** TEM1 held-out recall thin 0.432 / normal 0.618 (poor transfer overall); gap −0.187; gap_CP − gap_ref = −0.169 [−0.251, −0.129], almost identical to B1's −0.178.
  - **Expectation vs outcome:** H11a was expected to hold (broad 65–85%). **It did not:** the expectation was wrong. H11b was as expected. CP-FT's F1 (0.894) was inside the expected 0.85–0.90.
  - **Exploratory diagnosis** (`g1_cellpose_diag.py`, `results/paper/h11_diag.json`):
    - Only 21% of CP-FT's misses are also B1 misses.
    - Recall falls with fiber size (0.91 → 0.74 by quartile), on the image border (0.55) and on stratum-like fibers (0.69 vs 0.86).
    - Misses touch label 1 or the border more often (38% vs 31% of all fibers).
    - 4.4% of its fiber instances are dropped by the pairing.
    - Likely causes: the 1/6 scale for large fibers, and no ignore label in Cellpose (label 1 taught as background).
  - **Consequence for the paper's claims:**
    - "Separation is negligible" and "the selective labels are learned as a thin-fiber stratification" now hold for two model families.
    - "**Selection dominates the error count**" is **model-dependent**: a high-recall model (B1) errs by finding unlabelled fibers, while a conservative one (CP-FT) errs by missing labelled ones. In both, the errors are about *which* fibers are segmented, not how they are separated.
  - **Paper updated:** new §5.3 with a table and figure, abstract, contributions, limitations, conclusion, appendix A rows for H11a and H11b, training and spending tables, and a new appendix on CP-FT details.
  - Next IDs: D-51, T-31, H12. (T-32 used 4 Dec; next T-33.)
- **4 Dec, T-31: paper overhauled to the owner's writing rules** (research-paper-writing skill and its playbook).
  - **What changed:** the paper moved from the MIDL template to IEEEtran (conference), the skill's standard; the MIDL version is archived inside the git-ignored paper folder. Text rewritten to the rules: plain hyphens only, supervisor's abstract order (253 words), related work as a progression ending in a research-gap subsection, "Proposed Methodology", one mechanism-level "why" per result in the Discussion, itemised Limitations with untested explanations, Conclusion before Future Work, no commits, file names or configuration names in the paper (registration dates replace commit hashes), bold best value per row/column with the rule in each caption, `n/a` in empty cells, visible link boxes, named author block.
  - **Figures:** every series now also coded by hatch, marker or line style (greyscale-safe), every panel has a legend; changes in `scripts/run/paper_fig_c3.py` and `paper_fig_h11.py` (figure files only; `results/paper/*.json` unchanged).
  - **References:** 41, all cited; `pages` fields dropped (IEEEtran prints en dashes); two non-essential entries dropped (an arXiv preprint and an IPTA paper); six cited or added for the 2018-2026 progression (Cellpose, Cellpose 2.0, SAM, micro-SAM, confident learning, topological interactions).
  - **Checks:** fresh build 19 pages, 0 errors, 0 overfull, 0 unresolved refs; every number compared against the previous verified version, new ones (CP-FT minus B1 F1 -0.010 [-0.030, 0.009]; 3,380 = 3,610 - 230) checked against result files.
  - **Open for the owner:** target venue (MIDL is double-blind, so the named author block conflicts); page limit; link boxes for the venue; three incomplete first names in the bibliography.
- **4 Dec, T-32: paper revised to the updated writing rules** (skill and playbook revised the same day after a pre-submission review of another paper).
  - **Claims and wording:** "pre-registered" replaced by "frozen decision rules" everywhere (the rules sit in dated, version-controlled notes but were never deposited with a registry); new Limitations items "Frozen, not registered" and "Mostly healthy tissue for H6"; abstract "demonstrate" sentence and conclusion narrowed to what the verdicts support (the oracle gains no more than run-to-run noise on this benchmark; random misses at a 7% rate cost almost nothing); rival explanation for AxonPath's TEM1 rank (undocumented training-data provenance).
  - **Null baseline fix:** the paper said CP-FT's misses "fall where B1's do not" with 21% overlap; under independence the expected overlap is 3.7% (B1 misses 1 - 0.963 of GT fibers), so the misses partly coincide (about 5.8 times chance). Stratum share of misses now given against its base rate (19% vs 9.5%). Source: `results/paper/h11_diag.json`.
  - **Hypotheses visible:** the hypothesis table moved from the appendix into the methodology (ID, contribution, hypothesis, frozen rule, date, verdict); the H8/H11b statistic is now an equation; post-hoc analyses (CP-FT F1 difference, miss breakdown) labelled exploratory.
  - **Tables:** benchmark (Table IV) and H4 tables transposed so bold marks the best per row; tiny gains printed as 0.000* with the exact value (+0.0002, +0.0004) in the caption; bold no longer used for non-best marks (completeness table, default detector setting).
  - **Figures:** two-panel figures with unrelated panels split into single-column figures (selection share / thin recall, H11 errors / H11 thin gap, morphometry grouping / abstention, violation floor / footprint coverage); frontier-line label made parallel via the display transform; small legend text raised to at least 5pt at print size. Scripts: `scripts/run/paper_fig_h11.py`, `scripts/run/paper_fig_c3.py`.
  - **References:** 43 (two dataset entries added: TEM1 on DANDI, AxonPath data on Zenodo); 40 carry a DOI verified to resolve (Crossref title match, arXiv DOIs via OpenAlex, DataCite/DANDI for data); three have none (ASTIH at PMLR, Bukas LNCS chapter not yet registered, challenge website). Published versions now cited for AimSeg, Gow, micro-SAM, Metrics Reloaded and pitfalls; first names completed for Deng, Parikh and Spalinska. Links are coloured text, author block without "1st" and with the ORCID once.
  - **Checks:** fresh build 19 pages, 0 errors, 0 overfull, 0 unresolved refs, 0 dashes; abstract 262 words; sentence-length SD 10.1. `.gitignore` now ignores `**/*playbook*.md`.
  - **Open for the owner:** venue (double-blind means anonymising); depositing the frozen rules (OSF/Zenodo) if "pre-registered" is to return; G2 seeds/sweep (about $17.5) still unrun.
- **4 Dec, T-33: independent reviewer evaluation of the C1 paper** (`docs/reports/C1 paper reviewer evaluation.md`, evidence in `docs/research_notes/C1 paper reviewer evaluation/00_sources.md`; 27 items R1-R27, separate from the 25 Nov G-items).
  - **Verdict:** an analysis and evaluation-methodology paper with a negative methods result, not a methods paper. Likely borderline reject at MIDL/MICCAI as is; major revision at a long-form journal.
  - **Most serious (M):**
    - R1: the title's general claim is contradicted by TEM1, where separation is 12.4% (B1) and 30.6% (reference) of errors.
    - R2: the headline finding belongs to one unpublished dataset.
    - R3: "random omission harmless, biased omission learned" is prior art (Vorontsov & Kadoury 2021; Vadineanu et al., MIDL 2022, where random omission of up to 30% is negligible), and neither is cited.
    - R5/R6: the abstract reports the 79.5% upper bound as a point estimate, and the taxonomy has no expert validation.
    - R15: 7% random omission is a known-harmless regime, so H10a's oracle failure was foreseeable.
    - R18: no animal-level grouping on the challenge data (not in the Limitations).
    - R21: free domain-shift controls for H8 are unused (AxonPath zero-shot thin gap on TEM1 from existing predictions; ASTIH TEM2 model; the challenge's self-reported 2nd-place models).
    - R26: 19 pages and three threads.
  - **New facts:**
    - The participant repo DiegoBravoH/tem-axon-myelin-seg claims 2nd place, with public weights and out-of-fold g-MAE 0.0096 (its own metric code), against B1's 0.0161 (R22).
    - The challenge site repo has had no results commit since 11 Nov.
    - The ignore-label citation should be Gotkowski et al. 2024, not Isensee 2021 (R12).
  - **No paper edits made.** The priority list (report §5) is for the owner and supervisor: Tier 1 is CPU or people only; Tier 3 GPU is about $50 and needs new budget.
  - **Open for the owner:** venue and structure (one journal paper vs. a split, R26); expert raters (R6); organiser email (protocol, animal IDs, licence); permission for inference with outside models (R21).
  - Next IDs: D-51, T-34, H12.


## 7. Decision records (full rationale; Phase 0, 15 Nov 2026)

These are the complete records behind D-28, D-29 and the C4 check, so the reasoning survives outside the owner's local `PLAN.md`. The decisions were made by the research engineer (Claude Code), with authority delegated by the owner on 15 Nov. T-19 and the organiser questions (A1–A3) were deferred by the owner.

### 7.1 D-28: GPU budget, released in tranches

**State:** $8.16 spent of the $80 Modal credit. The days 0–5 cap of $10 is retired.
**Decision:** a total ceiling of **$60 including what is already spent**, released one tranche at a time. Each tranche opens only when its condition is met, and each launch still follows the owner's planning rule (`PLAN.md` §1, rule 6): state the cost, run a 5-epoch timing run if the configuration changed, and cap with `--max-gpu-hours`.

| Tranche | What | Estimate | Hard cap | Opens when |
|---|---|---|---|---|
| A | **T-21** cv3 out-of-fold B1: 3 folds × ~6.3 L4-h | ≈ $23 | $26 | Gate 0 passed and the H5c post-processing frozen (no oracle use of non-dev images before that) |
| B | C3 pilot: hard ignore + random-ignore control, 2 × B1 recipe | ≈ $15.4 | $17 | Gate 1 passed, the power check shows H3 is testable, and the D-18 detector's recall is checked |
| C | C3 full: soft down-weighting + PU loss | ≈ $15.4 | $17 | Pilot: hard ignore beats the control on overlap-disagreement recall (paired CI > 0) |
| Reserve | Timing runs, preemption reruns, external inference if the M4 is too slow | — | ≈ $12 | Case by case, logged. **Earmarked 15 Nov (D-34):** ≈ $8 for T-22's TEM1 reference fold |

> **Correction (15 Nov, C3-design audit; the original table above is left as written).** The table did not add up: spent $8.16 + A ≈ $23 + B ≈ $15.4 + C ≈ $15.4 ≈ **$62**, already over the $60 ceiling, so the "≈ $12 reserve" never existed inside it. The C3 design report's full plan (T-21 + shared TEM1 reference + 7 C3 runs at 80 epochs) totals **≈ $72**. That is within the $80 credit but over both the ceiling and the Modal usage limit ($60), which would stop runs mid-way. **Pending owner decision:** raise the ceiling and the Modal limit to ≈ $75 (recommended), or cut runs (options in `PLAN.md` Phase 3b).

**Why this shape:**
- **Tranche A comes first because it pays three times.** D-03 promised 3-fold final numbers for C1, and so far we only have dev. H5 needs images nobody has looked at. C3's ignore masks need out-of-fold probabilities: B1's dev model has seen the 213 training images, so its probabilities there would mark almost no unlabelled fiber as confident, and the masks would be biased. So the "cheaper variant" in §4 T-15′ (dev-fold B1 only) is **ruled out** for C3.
- **The C3 pilot was under-costed:** "≈ $8" covered one arm. A pilot without the random-ignore control can't separate "targeting skipped fibers helps" from "less supervision helps", so both arms are needed.
- **C2 is outside this budget.** If Gate 3a makes C2 a candidate, that needs a new decision.
- **$60 leaves ~$20 of credit untouched** for whatever the reviewers ask for.
- **Owner action:** set a Modal workspace spend limit of $60 (Settings → Usage & Billing), so the ceiling is enforced by Modal and not only by us.

### 7.2 D-29: H5 adopted and pre-registered

**Why adopt it:** it costs no extra GPU (it rides on tranche A), it is the only route by which C2 could return, and a g-ratio finding matters to biologists more than F1 does. **Why the rule is strict:** H5 came from the dev images, and one regrouping of dev images (Cellpose+B1) has already captured ~69% of O-sep's g gain there. **No dev image can confirm anything.**

**Common rules**
- **Confirmation set:** the 213 non-dev images, predicted by the T-21 fold models (each image by the model that didn't train on it). The 53 dev images are for development only.
- **Metric:** fiber-weighted g-MAE with the challenge's equivalent-circle g, matching at IoU > 0.5 (D-06). H5 was observed on this definition. The B4 primary definition, once chosen, is reported as sensitivity only and does not decide H5.
- **CIs:** 95% paired cluster bootstrap over overlap groups, 1,000 resamples (D-22).
- **"Defective" fiber:** as in `scripts/run/day5_analysis.py`: on the raw predicted fiber, ring Euler ≠ 0, or axon touches background, or axon in more than one component.

| ID | Claim | Rule (holds if all parts hold) | Dev value (for reference, not evidence) |
|---|---|---|---|
| **H5a** (primary) | Grouping drives g error | O-sep cuts base g-MAE by **≥ 25% relative**, and the CI of Δg-MAE excludes 0 | −42% |
| **H5b** | Ring topology carries the grouping effect | Defective fibers are ≤ 35% of matched fibers but carry **≥ 40%** of total \|g error\|, **and ≥ 50% of O-sep's total \|g error\| reduction** comes from fibers defective in the base prediction | 28% of fibers / 56% of error; the reduction share was never computed |
| **H5c** (actionable) | Simple post-processing recovers it | A rule-based post-processing (ring closing + instance-first regrouping of B1's pixels), **tuned on dev only and frozen before scoring**, captures **≥ 50% of O-sep's g-MAE gain** (point estimate, with a Δg-MAE CI vs base excluding 0), **and** costs ΔF1@0.5 ≥ −0.005 and Δrecall ≥ −0.005 (lower CI bounds) | Cellpose+B1 ≈ 69%, but with −0.019 F1, which would fail the guard |

**Why these thresholds:**
- H5a's 25% is about half the dev effect. Dev-selected effects shrink on new data, and a smaller effect would not justify a method paper.
- H5c's guards stop it winning by dropping hard fibers (g-MAE ignores misses).
- Whether a given g-MAE change *matters biologically* is deferred to B5. It doesn't decide H5.

**Outcomes (Gate 3a):**

| H5a | H5c | Conclusion |
|---|---|---|
| fails | — | H5 rejected; the dev finding doesn't generalise. Report it as a negative result |
| holds | holds | **Measurement finding:** grouping matters for g, and a cheap rule fixes most of it. No new decoder |
| holds | fails | **C2 for morphometry becomes a candidate** (new budget decision) |

H5b is interpretive. It decides whether the paper may say "ring topology", or only "grouping".

**Secondary, exploratory (not confirmatory):** the same three measures on AxonPath CC TEM, the only external set with hand-annotated pairs. A model trained on those images would leak, so these results only add context.

**Amendments:** allowed only during Phase 0b, with a logged reason, and only before any T-21 prediction exists.

### 7.3 C4: TEM2 label completeness, checked

**Plausible, not established** ([report](../reports/TEM2%20label%20completeness%20check.md)):
- The labels started from AxonDeepSeg pseudo-labels that were corrected by hand. The whole scene was labelled, including unmyelinated axons and OL classes.
- But no completeness audit is reported, and the correction emphasis was fiber *separation*.
- **Three confounds** could each explain TEM2's 0.949 vs TEM1's 0.791 without any difference in completeness:
  1. phenotype: hypomyelination with normal thickness, so few abnormal profiles;
  2. model-seeded ground truth that favours model-like predictions;
  3. an in-animal test split.
- **Change:** a completeness audit on both datasets (Phase 0b) replaces the assumption, and H6 is written from its result.

### 7.4 Phase 0b decisions (15 Nov 2026)

**D-30, AxonPath CC TEM.** Approved for download and checks. Its 8 AimSeg-derived images are flagged.
- AxonPath's released `em_cns` model trained on tiles from every image, so it is **never** scored there.
- The dataset serves GT-only analyses (completeness, pairing metric on GT, H5 checks) and scoring of *our* models.

**D-31, H6 rewritten from the completeness audit, then pre-registered.**

*Why rewritten.* The plan's H6 ("selection share high on TEM1, low on TEM2") assumed TEM1 was selectively labelled ("full rings only"). Same-detector audit (`07_external_datasets.md` §4):

| | u | Candidates that are real fibers (by eye, 48) | Real unlabelled per labelled fiber |
|---|---|---|---|
| Ours | 5.1% | ~83% | ≈ 4.2% |
| TEM1 | 0.6% | ~8% | ≈ 0.05% |

The premise is reversed. Nothing had been scored on TEM1, so rewriting is legitimate. This entry is the log of it.

*H6 (C1's mechanism outside our data).* If selection errors track label incompleteness, a near-complete dataset shows a small selection share of errors.
- **H6a (primary).** On TEM1's leakage-free test subject `sub-nyuMouse26` (8 images, 503 fibers), using ASTIH's released TEM1 model (`default-TEM-model` r20240403) with **ADS's own post-processing**, scored by our evaluator at IoU > 0.5 with ASTIH's convention (border fibers scored):
  - **strict selection share** = unlabelled_real / (FP + FN) **≤ 5%** (ours, B1: 18.4%), **and**
  - **broad selection share** = (unlabelled_real + other_bg) / (FP + FN) **≤ 39%** (half of B1's 78.9%).
- **H6b (secondary).** The most frequent TEM1 FP class is **not** unlabelled_real. All classes are reported, plus the share of errors on border-touching fibers (33% of TEM1 fibers touch the border).
- **Prerequisite (gate).** T-17 first reproduces ASTIH's TEM1 numbers with that model and pipeline (±0.01 Dice, ±0.03 F1@0.5, IoU threshold set explicitly). If it doesn't reproduce, H6 is **not run** until the evaluator or pipeline difference is found.
- **Statistics.** One test animal, so there is no animal-level inference. Image-level bootstrap over 8 images, reported as a limitation. Sensitivity: the ring-candidate detector at ds 3 and 5.
- **Outcomes:**
  - H6a holds → C1's mechanism replicates: selection errors scale with how incomplete the labels are, and TEM1's low precision has another cause, named by H6b's class table.
  - H6a fails → errors on unlabelled structures arise even with near-complete labels. Part of what we call "selection" on our data may then be model over-prediction. Revisit C1's wording, and weight T-20 (by-eye audit) as decisive.
- **H6c (TEM2), added the same day after the full-image audit, before any TEM2 score.**
  - The audit: u 1.4%; by eye ~19% of candidates are real, mostly small thin-myelin fibers, so ≈ 0.3% real unlabelled per labelled fiber. TEM2 is near-complete, like TEM1.
  - Rule: on TEM2's external test set (21 ROIs, 10 mice, 292 fibers), with the released `model_seg_unmyelinated_tem` r20240708-stanford (**never** v3.0.0) and ADS post-processing, **strict share ≤ 5% and broad share ≤ 39%**.
  - Prerequisite: reproduce ASTIH's TEM2 numbers (Dice 0.971 / 0.929, F1@0.5 0.949, same tolerances).
  - Caveats, reported with the result: the test is **in-animal**, and **64% of the ROI fibers touch the frame**. Report it also with border fibers ignored (`border_to_ignore=True`).
- **Conversion detail found in the audit:** TEM2's touching rings sometimes lack the 2-px gap. The converter splits them by their myelin holes (`07_external_datasets.md` §2), checked by eye.
- **Amendments** only before the first TEM1 prediction exists, with a logged reason.

**D-32, primary g (B4) and yardstick (B5).** See the register row and `02_gow_g_ratio.md` / `06_g_effect_sizes_B5.md`.
- Gow's critique targets population-level g estimation, not per-fiber D_A/D_F. So the challenge's equivalent-circle g stays primary, and the g' cline is used for group summaries.
- Group bias matters for biology. B1's bias (−0.0002) is far below the ~0.03 smallest meaningful shift, so H5's relevance must be argued per fiber (share of fibers with |g error| > 0.03).

### 7.5 D-34: H7 and H8 rules, and the design checks behind them (15 Nov 2026)

Source of the proposals: `11_overlooked_gaps.md`, validated in `docs/reports/Overlooked gaps validation.md`. Both rules are written **before** any of their data is measured.

**H7: protocol bias on the morphometric endpoint (C1; T-23; CPU).**
- *Arithmetic check, done first.* If a share p of real fibers is skipped and their mean g differs from the labelled fibers' by Δg, including them moves the dataset mean by p/(1+p)·Δg.
  - With p ≈ 4–5% (our audit's lower bound), reaching 0.03 needs Δg ≈ 0.6–0.75, outside the range of g.
  - With p ≈ 25–33% (the EDA's estimate of ring-like structures left as background, which includes rings the detector misses), Δg ≈ 0.12 suffices.
  - So the mean-g readout is weak unless the true skip rate is high. It is kept for honesty and joined by two better-powered readouts.
- **H7a:** |Δ mean g| ≥ 0.03, two-sided; 95% bootstrap CI over overlap groups excludes 0.
- **H7b:** the protocol under-counts myelinated fibers by ≥ 5% (detector-recall-corrected skip rate; CI lower bound ≥ 5%).
- **H7c:** the share of fibers with g > 0.85 changes by ≥ 2 percentage points, two-sided.
- **Inputs:** expert-confirmed skipped fibers (D-33 categories 1–2) with traced outer rings; a detector-recall correction from a hand-traced subset.
- **Wording:** "the protocol shifts g / counts by X". "Masks a disease effect" only with per-image condition metadata (A2).
- **Prior art to cite:** stereology and nerve-morphometry inclusion bias, Fields & Dutta 2025. What we claim is the *measurement* for DL annotation protocols, not the principle.

**H8: hidden stratification induced by the protocol (C1; T-22; plus C3's outside test).**
- **Claim:** B1, trained on selective labels, misses thin-myelin fibers on near-complete outside data more than a model trained on complete labels does.
- **Rule:** with gap = recall(thin, GT g > 0.85) − recall(normal), H8 holds if gap_B1 − gap_ref ≤ −0.10 and the mouse-bootstrap 95% CI is below 0. Two-sided reporting.
- **Reference arm, design check:** ASTIH's TEM1 model is leakage-free only on `sub-nyuMouse26`, which is control-like with **~14 thin fibers** (of 324). The thin fibers are in the remyelinating-like mice (cluster 2: 261 of 1,349), which that model trained on.
  - **So the reference is our own nnU-Net on TEM1, with a fold holding out cluster-2 mice plus 2 control-like mice.** ≈ $8, B1 recipe, from the D-28 reserve; cost stated before launch.
  - B1 is scored on the same held-out mice.
- **Scope:** thin-myelin fibers only. TEM1 ("full rings") and AxonPath (AimSeg protocol) also exclude degenerating or broken rings.
- **Cite:** hidden stratification (Oakden-Rayner 2020; Bissoto, MICCAI 2025).
- **C3 outside test:** the same readout for C3 against B1, paired on the same images. It counts as "recovers thin fibers / does no harm", not recovery of deliberate exclusions.

**Other D-34 items:**
- **C3 evaluation rule:** judge C3 on known-positive fibers only (Parikh 2026 "observed-label illusion": correction looks like failure on the biased labels).
- **C1 add-ons:**
  - g-quality = F1 × (1 − scaled g error), an adaptation of PQ (Kirillov 2019); no prior missed-fiber-aware g metric was found;
  - "repeat-annotation agreement" instead of "human ceiling / inter-rater" until the organisers confirm two annotators;
  - the selection share is a lower bound.
- **Gate 1 option:** an abnormal-fiber output class (cite Zepf ICLR 2023, Parikh 2026, MicroStructFormer 2026).
- **Dropped:** scoring SIPAIM winners (no test GT; leakage through the dev fold). Kept: the novelty recheck after 18–20 Nov.
- **15 Nov, plan audit after the publication assessment** (owner asked that nothing is missed and no irrational decision is taken). Four corrections, all written into `PLAN.md`:
  1. **Venues:** ISBI 2027 four-page papers closed on 26 Oct 2026 (only one-page abstracts by 1 Feb 2027 remain). MIDL 2027 (Porto, 14–16 Jul) and MICCAI 2027 (Auckland, late Sep) deadlines are TBA. Plan backwards once they are announced.
  2. **Methods-route novelty:** the proposed "learn P(labelled | fiber appearance)" is **propensity-weighted PU learning under the SAR assumption** (Bekker & Davis 2018; Bekker, Robberechts & Davis 2019; a 2022 survey of instance-dependent PU learning). It is SAR, not MNAR. The entry above saying "no segmentation MNAR method was found" stands only as "no *segmentation application* found". The claim becomes an application + controlled benchmark + known-positive evaluation. A targeted novelty search is required before adoption.
  3. **H3 power:** known positives on our data = 18 fibers, so the C3 pilot should run on the TEM1 controlled benchmark (T-24), not on our dev fold.
  4. **Budget:**
     - a run costs ≈ $7.7 (B1 recipe), not $4–8;
     - the H8 reference run and T-24's complete-label arm are the **same run**;
     - minimal pilot (4 TEM1 runs) ≈ $62 total incl. T-21, so it needs shorter runs or a ceiling of ≈ $65;
     - the full methods route ≈ $93, above the $80 credit.
     - Decisions pending (owner): methods route, budget option, T-19, expert.
- **15 Nov, audit of the C3 methodology report** (owner: "this finding is major; update the plan"). The report's core design is accepted as the proposal (`PLAN.md` Phase 3b box rebuilt; H9 draft in §2; C3 row in §1). Four findings must be resolved before adoption:
  1. **Leakage in t_k on TEM1.** The selection-gated and hard-ignore arms need fiber probabilities on TEM1 *training* images.
     - The complete-label reference saw the deleted fibers' true labels, so it would leak.
     - The naive arm trained on those images, so it is in-sample.
     - **Use B1 zero-shot on TEM1** (already T-22's inference). T-22's inference is therefore a prerequisite of T-24, and the domain shift in t_k is a stated limitation. Alternative: 2-fold out-of-fold models (+≈ $8).
  2. **Budget:** the full plan is ≈ $72 against a $60 ceiling and a $60 Modal limit. D-28's own table already summed to ≈ $62 (corrected under §7.1). Owner decision; recommended ceiling ≈ $75.
  3. **T-20 is the anchor for the protocol score a(x)** on our data, not a deferred extra (the report calls it deferred; the packet is ready, waiting for an expert). Without it, C3 is mostly a benchmark paper.
  4. **r ≈ 0.93 (18/136 overlap discordance) mixes random misses with inconsistent protocol judgements**, so the 7% is an upper bound on pure random misses. Proposed: the expert rates the 18 disagreement fibers normal vs abnormal (an addendum to D-33); sweep r over 0.88–0.96.
  - Unchanged: ≈ 1 in 3 for a methods paper; official metrics will barely move; H3 likely fails. Order: SIPAIM novelty recheck → T-20 (+ addendum) → T-22 B1 inference on TEM1 → shared TEM1 reference → 4-run pilot → R5–R7 only on an H9 pass.
- **15 Nov, owner decisions:**
  - **D-35:** C3 methods route adopted; H9 pre-registered (§7.6).
  - **D-36:** ceiling $75. Modal usage limit set to $75 in the dashboard ($8.07 used). Tranches re-planned to fit with caps.
  - **Compute rule restated:** CPU locally, Modal for GPU only.
  - Next IDs: ~~D-39~~ (now D-42, 19 Nov), T-26, H10 *(D-37 and T-25 were used on 16 Nov for the AlphaGenome 2 decision; D-38 for the T-17 gate)*.

### 7.6 D-35 and D-36: C3 methods route, H9 rule, budget and compute map (15 Nov 2026)

**D-35, the method** (design: [C3 methodology report](../reports/C3%20methodology%20design.md); audit: §6 log, 15 Nov).
- Fiber-level selection model: s_k ~ Bernoulli(t_k · r · (1 − a_k)). The posterior probability that candidate k is a missed normal fiber is q_k, and its background weight is w_k = 1 − q_k, painted over the whole fiber (dilated 1–2 px into background only).
- A hard-gated three-band variant is reported as an ablation. **No pseudo-positives.**
- Inputs:
  - **t_k** = B1 zero-shot fiber probability on TEM1 (B1 never saw TEM1). Never the complete-label reference (it saw the deleted labels) or an in-sample arm.
  - **r** estimated from a simulated second labelling draw on ≈ 136 fibers (the overlap analogue); sweep 0.88–0.96.
  - **a(x)** = logistic regression on 5–10 fiber features, fitted on a simulated "expert" subset of known stratum membership. On our data (R7) it is anchored by T-20 expert ratings, or else the stated novelty assumption.

**H9: simulation parameters, fixed before any run.**
- **Substrate:** TEM1, converted with `astih_to_pairs`.
- **Train / test:** the same mouse split as the H8 reference: test = cluster-2 (remyelinating-like) mice + 2 control-like mice, per `results/phase0b/tem1_mouse_proxy.csv`; train = the rest.
- **Protocol stratum**, deleted with p = 0.9, on training labels only:
  - GT fibers with g > 0.85 (thin myelin);
  - **or** g < 0.65 (thick myelin);
  - **or** fiber eccentricity > 0.9 (oblique).
- **Random misses:** delete 7% of the remaining training fibers. Seed 0; sensitivity seeds 1–2 only if budget remains.
- **Test truth:** protocol truth = full labels minus the stratum. Known positives = normal (non-stratum) test fibers.
- **Endpoints:**
  - primary: normal-fiber recall at IoU > 0.5 against protocol truth;
  - co-primary guard: protocol-violation rate (share of stratum fibers predicted as fibers);
  - secondary: "hard normal" recall (the tercile of normal fibers nearest the stratum boundary by â), F1/PQ against protocol truth, g-MAE + recall + g-quality, AUC of â, error of r̂.
- **Rule:** R4 − R2 > 0 **and** R4 − R3 > 0 on the primary endpoint (paired mouse-bootstrap, 1,000 resamples, 95% CI lower bounds > 0), **and** violation(R4) ≤ violation(R1) + 0.05.
- **Escalation:** R5–R7 only if H9 holds. Otherwise stop: the analysis paper stands alone.
- **H3** is reported on our 18 fibers as secondary (expected to fail; not edited).

**D-36: tranches at a $75 ceiling** (spent $8.16; caps sum to ≈ $75; per-run cost ≈ $7.7 at 150 epochs and ≈ $4.1 at 80 epochs on an L4).

| Tranche | Runs (all GPU, Modal) | Est. | Cap | Opens when |
|---|---|---|---|---|
| A | T-21 cv3 out-of-fold B1 (3 folds, 150 ep) + fold predictions | ≈ $23 | $25 | H5c frozen |
| B0 | B1 zero-shot inference on TEM1/TEM2/AxonPath (T-22) ≈ $1 · TEM1 5-epoch timing run ≈ $0.4 · shared complete-label TEM1 reference (H8 + T-24, 150 ep) ≈ $7.7 | ≈ $9.1 (actual ≈ $12, see §6 16 Nov) | ~~$9.5~~ **$12** (raised by owner 16 Nov) | Gate 1 passed; T-17 reproduced |
| B | C3 pilot R1–R4 (TEM1, 80 ep) + test predictions | ≈ $16.4 | $17 | B0 done; H9 fixed (done) |
| C | R5 SCAR ablation, R6 oracle ignore (80 ep), R7 selection-gated on our dev fold (150 ep) | ≈ $15.9 | $15.3 → **R6 is cut first** if C would exceed its cap | H9 holds |

- Totals: estimates ≈ $72.6; caps ≈ $75.0.
- **No reserve is left. Overrun rule:** a tranche that overruns is paid by cutting the next tranche in this order: R6 → R5 → R7. **The ceiling is never exceeded.**
- Every launch states its cost, runs a 5-epoch timing run when the configuration changes, and uses `--max-gpu-hours` and the `*_ckpt10` resumable trainers.

**D-36: compute map** (owner rule, 15 Nov: run everything that isn't GPU work locally; Modal only while a GPU is needed).

| Step | Where | Notes |
|---|---|---|
| External-data conversion, simulated omission labels, mouse split | **M4 (CPU)** | `data/external.py`; deterministic, seed 0 |
| nnU-Net `plan_and_preprocess` for TEM1 (and the fold splits) | **M4 (CPU)** | then upload the preprocessed folder once with `infra/modal/upload_dir.py` (batched, resumable; count files) |
| Candidate mining (ring detector), fiber features, selection-model fit, q_k and weight maps | **M4 (CPU)** | Weight maps are written as per-case arrays next to the preprocessed data and uploaded with it; **no CPU work in Modal functions** |
| B1 zero-shot inference on outside data (t_k and H8) | **Modal GPU** (`--action predict`) | ≈ $1; the M4/MPS would take hours. Input images are uploaded once |
| All training (T-21, the reference, R1–R7) and their test predictions | **Modal GPU** | Preemptible, `ckpt10`, `--max-gpu-hours`, fast local-disk staging, GPU-utilisation log |
| Pairing (D-11), scoring, taxonomy, oracles, bootstrap, H5/H6/H7/H8/H9 analysis, T-20 scoring | **M4 (CPU)** | Download only predicted label maps and summaries (never npz bulk; fetch files one by one and count) |
| The soft-weight trainer subclass (~50 lines) | Written and unit-tested **locally** (CPU, tiny synthetic case) before any GPU run | Avoids debugging on paid GPU time |

**Efficiency rules:** keep GPU containers single-use (no warm pool); no idle GPU while data copies (already 3 s staging); never re-upload unchanged data (the uploader skips same-size files); batch all predictions of a run into the same container as its training where the app allows.

### 7.7 D-44 to D-47: T-24 round 2 and H10 (pre-registered 24 Nov 2026, before any round-2 training)

**Why a round 2.** H9 failed (§6, 24 Nov). The audit found no code bug but four design errors: (1) the selection model ignored the 3,278 labelled fibers as normal examples (D-44, the main one); (2) its linear form could not express the two-sided stratum (D-45); (3) H9 compared recall alone against hard ignore, which is the recall ceiling of any weighting over the same candidates; (4) one run per arm, no noise estimate. H9 stays failed; H10 is a new, separately registered test.

**Arms** (TEM1 benchmark, simulation, candidates, test mice, recipe and 80 epochs unchanged from round 1):
- **R6 oracle:** R1 + ignore on the footprints of candidates that are truly missed normals (benchmark truth; the ceiling of any selection model over these candidates, not a method).
- **R4b:** R1 + soft down-weights from the corrected selection model (D-44–D-46), trainer `_softw`.
- **R4h:** R1 + hard ignore on the top K = round(Σq) = 161 candidates by the same q.
- **R1b:** R1 rerun (identical trainer, new name), the run-to-run noise yardstick.

**Endpoint: frontier excess.** For an arm with normal recall ρ and violation v, E = ρ − [ρ₁ + (ρ₂ − ρ₁)(v − v₁)/(v₂ − v₁)], where (ρ₁, v₁) and (ρ₂, v₂) are R1 and R2 (round 1). E > 0 means the arm buys more recall than uniformly ignoring candidates would at the same protocol cost. Round 1 for reference: E(R3) = +0.0045 [−0.0035, +0.0147], E(R4) = +0.0022 [−0.0031, +0.0089] (R4 was a near-uniform down-weight, which supports the line as the "no selection" baseline). Noise N = |E(R1b)|. CIs: paired mouse bootstrap, 1,000 resamples, seed 0 (`t24_score.py`).

**Rules.**
- **H10a:** CI lower bound of E(R6) > 0 and E(R6) > N.
- **H10b (primary method):** CI lower bounds of E(R4b) and of E(R4b) − E(R3) > 0, and E(R4b) > N.
- **H10c (secondary):** the same for R4h.
- **Robustness:** each verdict must also hold with R1b as the line's low end; if not, it is reported as "not robust".

**Interpretation, fixed now.**
- H10a fails → selection-gated ignore cannot beat uniform ignore on this benchmark even with perfect selection; C3 as a methods paper is dropped and T-24 is reported as a benchmark result in C1.
- H10a holds, H10b and H10c fail → the idea works in principle but the selection model is the bottleneck; C3 = benchmark + ceiling result, no method claim.
- H10b or H10c holds → C3's methods route is alive (corrected selection model); before any paper claim, it needs a second seed of the winning arm and of R2/R3 (new budget).

**Outcome (24 Nov, §6 "round 2 results"):** H10a, H10b and H10c all fail, robustly to the low end; the R6 expectation was wrong (E = +0.002, not ≈ +0.02). Rule applied: D-48.

**Expectations, stated before training.** R6: clearly positive (≈ R2's recall at ≈ R1's violation; E ≈ +0.02). R4b: small (weights 0.68 vs 0.89; E ≈ +0.003–0.006), likely not past N or the R3 test, so H10b likely fails. R4h: between (E ≈ +0.008–0.012), uncertain. R1b: E ≈ 0 ± 0.005.

**Known confounds.** R1, R3 and R4 trained on L4, R2 and all round-2 arms on A10G (same recipe and data; R1b on A10G against R1 on L4 measures seed + GPU noise together). The selection model and K use the expert subset of round 1 (same 101 candidates, seed 0).

**Tranche D (D-47).** 4 runs on A10G (≈ 98 s/epoch, ≈ $1.47/h all-in from R2's bill), 80 epochs, `--max-gpu-hours 2.8` each: est. ≈ $14, worst ≈ $16.5. Spend before: $56.87; worst after ≈ $73.4, inside the $75 workspace limit. Launched with `modal deploy` + `Function.spawn` (never a local client holding the run).

### 7.8 D-49: H4 re-registered (25 Nov 2026, before any TEM1 score of AxonPath or Cellpose+B1)

**Question (reviewer gap G6).** Does the evaluator rank methods the same way on another lab's data?

**Data and models.**
- **Data:** the 64 held-out TEM1 images (8 mice, fold 0 of Dataset502), on the 2.152 nm grid, with complete GT pairs (`data/processed/t24/gt_pairs`). This is the same set as H8.
- **Models:** B1 (zero-shot, D-11 pairing; predictions exist), Cellpose+B1 (zero-shot Cellpose-SAM regions split by B1's pixels, D-26 pipeline unchanged) and AxonPath (zero-shot, D-13 pipeline unchanged; ×0.269 to 8 nm/px).
- The TEM1 reference model is reported alongside but is not part of the rule (it is in-domain).

**Our-data ranking to reproduce** (dev split, `05-results` §4):
- F1@0.5: B1 0.904 > Cellpose+B1 0.885 > AxonPath 0.784.
- g-MAE: Cellpose+B1 0.0114 < B1 0.0160 < AxonPath 0.060.

**Rule.**
- **H4 holds** if both orders reproduce on TEM1 and every adjacent paired difference has a mouse-bootstrap 95% CI (1,000 resamples) that excludes 0 in the same direction. There are 4 differences: F1 B1 − Cellpose+B1, F1 Cellpose+B1 − AxonPath, g-MAE B1 − Cellpose+B1, g-MAE AxonPath − Cellpose+B1.
- **Holds partially** if both point orders reproduce but one or more CIs include 0.
- **Fails** if any point order reverses.

**Expectations, stated now.**
- AxonPath last on both: very likely.
- B1 vs Cellpose+B1 on F1: uncertain. The 0.019 gap on our data is small, and all three are out of domain on TEM1.
- The g-MAE order: likely, since the grouping argument (H5) does not depend on the lab.
- Overall: "holds partially" is the most likely outcome.

**Secondary (not part of the rule):** g-quality GQ₀.₁ for all four models, and the selection and separation shares of each.

### 7.9 D-50: H11, is "selection dominates" nnU-Net-specific? (pre-registered 26 Nov 2026, before any training)

**Model (CP-FT).** Cellpose-SAM `cpsam_v2` (a ViT-L SAM encoder that predicts flow fields: an instance-first paradigm with no semantic map and no watershed), fine-tuned twice on the 213 dev-split training images. Labels come from the same cleaned masks as B1, at 1/6 scale.
- **Fiber model:** axon + ring as one instance.
- **Axon model:** axon instances only.
- **Label 1 becomes background:** Cellpose has no ignore label. Predictions on GT label 1 are ignored at evaluation, as for every model.

**Inference:** local, at 1/6 scale, upsampled with nearest neighbour.
- **Pairing**, the same containment rule as Cellpose+B1 (`cellpose_split`), with the axon mask now coming from the fine-tuned axon model instead of B1:
  - each fiber instance takes as its axon the largest axon-mask component inside it, with holes filled;
  - its ring = fiber − axon;
  - fibers without an axon (≥ 50 px) or a ring are dropped.
- **No B1 pixel is used anywhere.**

**H11a (primary).** On the 53 dev-split validation images, scored by the unchanged evaluator (IoU > 0.5, default ring detector):
- **Holds** if all three conditions are met:
  1. the broad selection share of CP-FT's fiber errors is ≥ 50%;
  2. its overlap-group cluster-bootstrap 95% CI lower bound is ≥ 40%;
  3. the separation share is ≤ 15%.
- **Inconclusive** (not "fails") if CP-FT's F1@0.5 < 0.80: a weak model's errors are dominated by other causes.
- **Fails** otherwise.

**H11b (secondary).** CP-FT applied zero-shot to the 64 held-out TEM1 images (same 1/6 inference from the 2.152 nm inputs, same pairing, same per-fiber scoring as H8):
- gap_CP − gap_ref ≤ −0.10, where gap = recall(g > 0.85) − recall(g ≤ 0.85) and ref is the complete-label TEM1 reference;
- the mouse-bootstrap 95% CI upper bound < 0.
- This is the H8 rule unchanged.

**Also reported (descriptive):**
- F1@0.5 and @0.75, Dice, g-MAE, recall;
- strict share, the O-sel⁺ and O-sep F1 gains;
- the class counts;
- CP-FT vs B1 paired differences.

**Expectations, stated now:**
- **H11a holds**, with broad selection ≈ 65–85% and separation ≈ 1–10%. Instance-first Cellpose may split or merge more than B1, but annotators disagree only on selection.
- **CP-FT F1** ≈ 0.85–0.90 (below B1's 0.904 because of the 1/6 scale).
- **H11b holds** with gap_CP ≈ −0.12 to −0.20. It is less certain than H11a: domain shift plus a coarse scale may also cost thin fibers.

**Tranche E (D-50):**
- A smoke run first: 2 epochs on 8 images, timed.
- Then 2 × 100 epochs on A10G, `--max-gpu-hours 1.5` each.
- **Cost:** est. ≈ $3, worst ≈ $4.6.
- **Launch:** deploy + spawn only (24 Nov rule).
