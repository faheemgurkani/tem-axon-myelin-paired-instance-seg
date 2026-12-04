# C1 paper: independent reviewer evaluation (4 Dec 2026)

**Question (owner):** read the research and the paper the way reviewers at any venue would. Judge three things:
1. the hypothesis, problem statement and gaps;
2. the methodology, and whether this is a methods paper;
3. the evaluation framework and how deep it goes.

Flag everything a reviewer might use against the paper.

**Material read:**
- `docs/paper/main.tex` (all of it) and `sections/appendix.tex` (A-H in full, the rest by caption);
- `docs/paper/README.md` and `REVIEW_PLAN.md` (the 25 Nov self-audit, G1-G16);
- notes 03, 05 and 07, the reports "Overlooked gaps validation" and "C3 incomplete label learning novelty", and `results/paper/h4_tem1.json`.

**New literature checks** (web, Google Scholar, arXiv, PMLR, GitHub): sources and quotes are in `docs/research_notes/C1 paper reviewer evaluation/00_sources.md`. Five new PDFs are in `docs/references/papers/`.

**How to read this.**
- Severity follows the 25 Nov audit: **M** = could sink the paper; **S** = a likely "weakness" bullet in a review; **m** = minor.
- New items are numbered **R1-R27** so they don't collide with G1-G16.
- Where an item repeats a G-item, it says so. Where the paper already concedes a point in its Limitations, the item says why a reviewer will still raise it.

---

## 0. Overall verdict

**What it is.** The paper is an **empirical analysis and evaluation-methodology paper**, with a negative methods result folded in. It is **not a methods paper** (see §2).

**Strengths reviewers will praise:**
- frozen decision rules, with negative verdicts reported as written;
- oracles that price each cause of error;
- splits that are aware of leakage, and a repeat-annotation ceiling;
- testing on several outside label sets, and sensitivity analyses;
- an honest limitations section.

Rigour and candour are its strongest assets. Few MICCAI submissions are this careful.

**What will cost it,** in order:
1. **The significance of the main finding is fragile.** The headline, "selection dominates", turns out to be a property of *one* unpublished, selectively labelled dataset (3-11% selection on every other set). The general claim in the title is contradicted by the paper's own TEM1 numbers (R1, R2).
2. **The central quantity has not been validated as a measurement.** The "selection" share runs from 16% to 79.5% between its bounds. The abstract reports the upper bound as if it were a point estimate. The taxonomy behind it was checked on 16 + 12 errors by one non-expert (R5, R6).
3. **Prior work already contains the "random omission is harmless, systematic omission is not" message,** and the benchmark was set at a random-omission rate that literature already shows to be harmless. This weakens C4 (R3, R4, R15).
4. **Scope and length.** Five contributions, more than 15 hypotheses and 19 pages in a conference template. No conference format fits this, and the story is diluted (R26).
5. **Statistical units.** There is no animal-level grouping on the challenge data, the TEM1 tests use an 8-mouse percentile bootstrap, and most arms and models have one training seed (R17-R19).

**Likely outcome if submitted today:**
- **MIDL / MICCAI (8 pages):** borderline reject. The usual reasons would be "dataset-specific finding", "too many threads" and "known message (biased vs. unbiased label noise)", even after a cut to 8 pages.
- **Long-form journal such as MELBA or Medical Image Analysis:** major revision. The rigour is there, and the fixes in §5 are mostly cheap.

---

## 1. Hypothesis, problem statement and gaps

### R1 (M) The title and C2 claim a general truth that the paper's own outside data contradict
- **Reviewer:**
  - "Selection, not pairing" holds on the challenge labels.
  - On TEM1, where labels are near-complete, separation is **12.4%** of B1's errors and **30.6%** of the in-domain reference's (appendix Table H4; `results/paper/h4_tem1.json`). On TEM2 it is 23.6% (05-results §11).
  - So once the protocol is complete, separation becomes a major share of what remains. The title generalises a property of one label protocol.
- **Why it matters:** the title is the claim most reviewers will judge first. They will find this in the appendix.
- **Fix:**
  1. Scope the title and C2 to selectively annotated data. For example: "Selection, not separation: what fiber-level errors measure under a selective annotation protocol".
  2. Report the \osep and \oselb gains on TEM1 and TEM2 for B1 and the reference. This is CPU only, and the predictions exist. It shows that separation has little *absolute* headroom even where its *share* is large; the share alone does not show that.
  3. Discuss share against headroom in the main text, not only in the appendix.

### R2 (M) Taken alone, the main finding is about one dataset, and that dataset is unpublished, has an unstated licence and unknown annotators
- **Reviewer:** "The paper's central empirical fact is that one challenge dataset leaves about a quarter of its ring-like structures unlabelled. Every other dataset is near-complete. That makes this a dataset report, not a finding about the field."
- **Aggravating factors:**
  - no data paper, no written protocol and no annotator count (T-19 is unanswered);
  - no image of the data can be shown;
  - the only evidence of the protocol is the authors' own audit.
- **Fix: reframe the problem statement around what generalises.**
  - The general claim is that **fiber-level metrics conflate protocol disagreement with model error**, and that **models learn the protocol** (H8/H11b, on outside data).
  - The challenge data then become the motivating case. They are not the scope.
  - The cross-dataset completeness audit and the H4 ranking reversal are the evidence that this matters beyond one dataset. Lead with those.
  - Get the organisers' protocol document or a confirmation (T-19) before submission. It turns "our audit says" into "the protocol says".

### R3 (M) The "random omission is absorbed, systematic omission is learned" message is prior art
- **Reviewer:** "Vorontsov & Kadoury (MICCAI DALI 2021) showed exactly this for segmentation: models are 'robust or fairly robust to unbiased errors but sensitive to biased errors'. Vădineanu et al. (MIDL 2022) found that random omission of up to 30% of cell labels has 'negligible impact' on U-Net. Neither is cited."
- Section IV-D's title restates that finding. The Discussion attributes it only to Rolnick 2017, which covers classification.
- **Fix:**
  - Cite both papers, plus Gütter et al. 2022 (omission noise) and Vădineanu 2024 (J. Imaging).
  - Narrow the claim to what is new: **instance-level, appearance-dependent (SAR) omission**, measured on a benchmark where every missed fiber is known, with an oracle arm. The new part also includes the **spillover onto normal fibers near the stratum** (the hidden stratification).

### R4 (S) Gap (v) is overclaimed, and gaps (iii)-(iv) are true mostly because the dataset is new
- **Gap (v)** says "no selection-aware training method has been tested on a benchmark where it is known which unlabelled fibers were missed". Simulated omission with known truth is standard: Vădineanu 2022, Vorontsov 2021, Zhao et al. (MELBA 2023, PU cell detection) and Engelson et al. (LNQ, MELBA 2024, selective node labelling). What is new is *selected-at-random* omission at the instance level.
- **Gaps (iii) and (iv):** "no one has scored one model on label sets of known completeness" for a dataset released in October 2026. Reviewers read such "first to do X on Y" gaps as weak.
- **Fix:** rewrite the gap as **one** conceptual gap, with evidence: "Error analysis for paired instance segmentation treats every unlabelled structure as background. Whether that background is clean decides what fiber F1 and g-MAE mean. No tool separates protocol disagreement from model error." Then list the concrete unknowns under it.

### R5 (M) The abstract and contributions report an upper bound as the finding
- The abstract says "selection 79.5%" and "removing selection errors gains +0.084 F1".
- But 79.5% is the **broad** share: every unmatched prediction on GT background that is not a gap, merge, split or low-IoU piece. The paper itself calls it an upper bound, and the strict share is 16.0%.
- **\oselb deletes every background false positive**, true false positives included (2 of 16 in the visual check). So "+0.084 from removing selection errors" overstates what the oracle prices.
- **Reviewer (tautology attack):** "On a dataset with unlabelled structures, most false positives fall on background by construction. Calling them 'selection errors' assumes what you want to show."
- **Fix:**
  - Give the bound in the abstract: "between 16% (strict) and 79.5% (broad) of errors; a visual check suggests most broad errors are real or protocol-excluded fibers".
  - Rename the oracle gain to "removing background false positives" or "\oselb (upper bound)".
  - Most important of all, run R6.

### R6 (M) The error taxonomy, the paper's measurement instrument, is not validated against human judgement
- Every headline share depends on rule thresholds: 50% axon on background, ≥ 75% myelin band, 20% overlap, a 300 nm hole and a quarter-resolution ring detector.
- **Validation so far:**
  - reproduction of ASTIH's published metrics (this checks matching, not causes);
  - detector-setting sensitivity (this checks stability, not correctness);
  - **16** B1 errors and **12** AxonPath errors looked at by one non-expert.
- **Reviewer:** "How often does the taxonomy assign the cause a human expert would? Without agreement statistics, the 79.5% / 3.8% split is an unvalidated number."
- **Fix, the single most valuable credibility item:**
  - Run a blinded expert rating of a **stratified** sample, for example 25 errors per class (about 150).
  - Use **two raters**, ideally one a neuroanatomist.
  - Report Cohen's κ between raters and a confusion matrix of taxonomy class against the human cause.
  - From the human-confirmed rates per class, compute a **corrected point estimate** of the selection share with a CI. This turns the bounds into a number.
- It also completes T-20 and H7. It costs no compute; it needs people.

### R7 (S) The separation premise (H1) is not attributed to anyone, so it reads as a straw man
- The abstract and introduction say "recent tools assume that separating touching fibers is the hard part". No source is quoted.
- The challenge site emphasises generalisation and paired output, not touching fibers (`docs/references/challenge-site-snapshot/challenge.md`). AxonPath's README does not state the premise either.
- **Reviewer:** "Who holds this assumption?"
- **Fix, either of:**
  - **(a)** Quote where the premise is implicit, for example papers motivating nested or joint heads by touching or adjacent fibers. The quote has to be real; if none is found, use (b).
  - **(b)** Be honest and make it a strength: "The paired-instance task suggests separation as the obvious target. We planned a nested decoder and froze a go/no-go rule before building it." This is true (D-27) and reads well.

### R8 (S) The research question is two questions, and a third result (morphometry) hangs off the side
- The question joins "which errors limit…" and "can training recover…". The contributions add morphometry (C5).
- Each of the three is a paper-sized thread. Reviewers will say the paper lacks one message.
- **Fix:** see R26.

### R9 (m) "The labels are learned" (C3) is close to expected
- **Reviewer:** "A model trained not to segment X doesn't segment X. Cellpose 2.0 showed that models reproduce annotator style."
- The non-obvious part is narrower and should be the claim:
  - the *size* of the effect on an independent, complete label set;
  - its persistence across two families;
  - its **spillover onto normal fibers near the stratum** (benchmark, no domain shift).
- Cite Pachitariu 2022 for style learning and Zepf 2023 for label style, as prior art for the general effect.

### R10 (m) Hypothesis thresholds look arbitrary in places
- Examples: H6 "broad ≤ 39%", H1 "≥ 0.03 F1", H11a "≥ 50% with lower bound ≥ 40%", H8 "≤ −0.10".
- Freezing them stops HARKing, but reviewers ask *why these values*.
- **Fix:** one line per rule, in the table or an appendix, saying where each threshold came from (a ceiling gap, a noise estimate, a prior result).

---

## 2. Methodology: is it a methods paper?

### Verdict: no. It is an analysis paper with one *tool* contribution (the evaluator) and one *negative* methods result.

A methods paper needs a new technique that beats strong baselines across datasets. Here:
- The **selection-aware training** (Section III-E) is a combination of prior parts:
  - nnU-Net's ignore label, from Gotkowski et al. 2024 (see R12);
  - SAR propensity weighting (Bekker 2019) and a gradient-boosted selection model.
  - The project's own novelty report already concludes "C3 cannot claim a new loss".
- It **failed both frozen tests**, and the oracle shows the benchmark leaves no headroom.
- The **evaluator** is a methodological contribution of the "measurement instrument" kind: a taxonomy, oracles and a ceiling. Reviewers judge such contributions by validity (R6), generality (more than one dataset and model type) and release (code). It is closer to TIDE than to a new segmenter. TIDE was published at ECCV as a tool paper, but it was validated on many detectors and datasets.

### R11 (S) The "Proposed Methodology" heading and the C3 subsection invite a methods-paper reading
- A reviewer who reads "Proposed Methodology → Selection-aware training (equations 1-3)" expects a method that wins. Finding a failed method there reads as a negative surprise, not a designed test.
- The heading is a supervisor rule (writing skill), so it should stay. Three changes would still help:
  - **(a)** Open Section III with one sentence saying the study proposes an *evaluation methodology and a controlled test of a training method*.
  - **(b)** Rename III-E to something like "Selection-aware training (the method under test)".
  - **(c)** Keep the equations short. Equation 2's history (the fifteenfold shrinkage correction) belongs in the appendix.

### R12 (S) Wrong citation for the ignore-label mechanism
- The paper attributes the zero-gradient ignore label to Isensee 2021. The mechanism for sparse and partial labels is Gotkowski et al. 2024 (arXiv 2403.12834, v2 2025 "Revisiting 3D Medical Scribble Supervision"). CLAUDE.md itself says to cite it.
- Also cite **Engelson et al. (LNQ, MELBA 2024)**, the closest medical prior for down-weighting unlabelled, deliberately excluded objects, and **Zhao et al. (MELBA 2023)**, PU cell detection. The project's novelty report names both as the closest prior work, but neither is in the paper.

### R13 (S) Nested-decoder conclusions are drawn without training a nested decoder
- The H1 oracle argument is sound for *detection*: \osep gains −0.001 F1, so no grouping method can gain there.
- But the paper also says "a nested decoder, then, has little to fix", and that H2 is "moot".
- AxonPath, the only nested model, runs **zero-shot**. It uses a different axon convention and drops 15% of its fibers. Meanwhile \osep shows **53% headroom in g-MAE**.
- **Reviewer:** "The obvious experiment is to retrain AxonPath (open code, Apache-2.0) on the challenge labels."
- **Fix:**
  - Limit the H1 wording to detection.
  - If budget allows, retrain AxonPath on the development split (about $8-15). That is the experiment that could make a later *methods* paper on morphometry (§5 route M1).

### R14 (S) The second model family is a handicapped implementation
- CP-FT was trained at **1/6 resolution** with **no ignore label**, so label-1 regions were taught as background.
- Its recall is 0.842 on the development split and only **0.618** (normal) / **0.432** (thin) on TEM1.
- **Reviewer:** "The 'two families' claim leans on a model that transfers poorly and was trained in a way that itself teaches skipping."
- H11b on a model whose recall collapses is also hard to interpret on a difference scale (a floor effect). See R20.
- **Fix, either of:**
  - **(a)** Retrain at 1/3 or 1/2 scale. Emulate the ignore label by masking flows and cell-probability loss in label-1 regions (a small patch to Cellpose's train loop). Report whether H11a or H11b change.
  - **(b)** Add an instance-first model of a different kind (Mask2Former, as in MicroStructFormer, or micro-SAM fine-tuned).
- At minimum, state the H8 statistic on a ratio or logistic scale too (R20).

### R15 (M) The benchmark's design made the methods test nearly unwinnable, and that should have been foreseen
- The random-miss rate (**7%**) is in the regime the literature shows to be harmless:
  - Vădineanu 2022: ≤ 30% random omission has negligible impact on U-Net;
  - Rolnick 2017.
- So the oracle R6's +0.002 frontier excess was predictable. The written expectation of +0.02 was not grounded in that literature.
- **Reviewer:** "H10a's failure says more about the chosen omission rate than about selection-aware training."
- The paper does scope the verdict ("on this benchmark"). But the abstract's "even an oracle gaining no more than run-to-run noise" will be read as general.
- **Fix:**
  - Run the omission sweep already planned in G2 (random 20% and 35%; R1 and R6 at each). It turns one point into a curve and shows *where* selection-aware ignoring starts to have headroom. Cost: about $14 for 4 runs on A10G.
  - Add the **R7 arm** (stratum fibers marked ignore, ≈ $3.5). It turns the paper's main practitioner recommendation from untested to tested (R16).

### R16 (S) The recommendation and the benchmark's endpoint pull in different directions
- The paper recommends that protocols mark excluded fibers *explicitly*, so models can detect everything and classify afterwards.
- But the benchmark scores *detecting* stratum fibers as a "violation".
- **Reviewer (domain):** "Is the goal a detector that reproduces the protocol, or one that finds every fiber? Biologists want the second."
- **Fix:**
  - State the two targets explicitly: protocol-respecting detection, which is what the challenge scores, and complete detection plus classification, which is what biology wants.
  - Say that the benchmark tests the first.
  - R7 is the bridge: it shows whether explicit exclusion labels avoid the stratification.

### R17 (S) Is the simulated protocol realistic?
- The stratum is defined by global thresholds on g and eccentricity.
- The real protocol excludes *ultrastructurally abnormal* profiles: decompacted, split or redundant myelin (Section III-A, Appendix B).
- The realism table shows a 2.7-fold enrichment of the stratum among unlabelled real predictions. But **74.5%** of those predictions are *outside* the simulated stratum.
- **Reviewer (EM):** "The benchmark simulates a threshold protocol, which is easier to learn at the cut and different in kind."
- The violation-floor analysis even shows the cut is not learnable near the threshold. That is a property of the simulation, not necessarily of real protocols.
- **Fix:**
  - State this as a limitation in the main text.
  - Ideally, add a second simulated protocol driven by appearance: for example, delete fibers with ring defects or low ring contrast, which is closer to "abnormal ultrastructure". This needs one more pair of runs (R1/R6), about $7.

---

## 3. Evaluation framework: depth and credibility

### R18 (M) The unit of independence on the challenge data is unknown, so CIs are probably too narrow and folds may leak animals
- The challenge data have no animal or session IDs. Splits group only *overlapping tiles*, so most clusters in the "overlap-group bootstrap" are single images.
- Tiles from the same mouse are correlated, which makes the CIs **anti-conservative**. If one mouse appears in training and validation, F1 is also optimistic. CLAUDE.md itself says "by animal once metadata is known".
- **This is not in the Limitations.**
- **Fix:**
  1. Add it to the Limitations.
  2. Use the T-25 image fingerprint clusters as a proxy grouping. Recompute the key CIs (the selection share, the \oselb and \osep gains) with fingerprint-cluster bootstrap, and show they barely change (CPU).
  3. Ask the organisers for animal IDs (T-19).

### R19 (S) The TEM1 tests use a percentile bootstrap over 8 mice
- Percentile cluster bootstraps with few clusters undercover; 8 clusters is well below the usual guidance.
- H8, H11b, H4 and every benchmark CI depend on this.
- **Fix:**
  - Show **per-mouse values** (8 dots per arm or model) in the figures.
  - Add a sign or permutation test across mice for the key paired contrasts. H8 is so large that it will survive.
  - Use BCa or studentized intervals, or say plainly in the methods that 8-cluster CIs are approximate.

### R20 (S) The H8/H11b statistic needs covariate control
- The thin-minus-normal recall gap on a difference scale is confounded by:
  - fiber size (thin myelin often comes with larger axons);
  - border contact;
  - eccentricity;
  - floor effects at low recall (CP-FT).
- **Fix:** a per-fiber logistic regression of detection on model × thin, with diameter, border distance and eccentricity as covariates and mouse as a cluster. Report the model × thin interaction as an odds ratio with cluster-robust CI (CPU, using existing per-fiber tables). It answers "is it thinness or size?" before a reviewer asks.

### R21 (M) H8's domain-shift confound has controls that cost nothing and are not yet used
- The paper concedes that "B1 is out of domain on TEM1, which could interact with thinness", and defers to the benchmark. But the benchmark uses a *simulated* protocol (R17).
- Three direct controls are available, and **none needs training:**

| Control | What it shows | Cost |
|---|---|---|
| **AxonPath zero-shot thin/normal gap on TEM1.** Out of domain, trained on near-complete labels; predictions already in `data/predictions/h4_tem1/axonpath/` | If its gap is ≈ the reference's, domain shift alone does not create the thin-fiber gap | CPU, minutes |
| **ASTIH's released TEM2 model on TEM1.** Out of domain, complete labels | A second out-of-domain, complete-label control | Inference; model download needs owner approval |
| **The challenge's self-reported 2nd-place models** (10 nnU-Nets, public weights, trained on the same selective labels with a different recipe: ADS-pretrained, ensembled) on TEM1 | A third model trained on the selective labels: does H8 replicate? No leakage, since TEM1 is outside the challenge | Inference on 64 images, < $1 GPU or local MPS (ask first) |

- These turn H8 from "B1 vs. reference" into a 2×2 design: in or out of domain, by selective or complete labels. Reviewers ask for exactly this.

### R22 (S) Is the baseline strong enough? A challenge entry reports much lower g-MAE
- The paper calls B1 "one strong, well-configured baseline".
- A self-reported 2nd-place entry (DiegoBravoH/tem-axon-myelin-seg; ADS-pretrained nnU-Net, 10-model ensemble, myelin probability scaled by 0.7, protocol-aware filters) reports **5-fold out-of-fold g-MAE 0.0096**. B1's is **0.0161**.
  - Caveat: the entry used its own re-implementation of the metric, and its matching may differ.
- That g-MAE gain came from a **calibration trick on the myelin probability**. This suggests part of B1's g error is systematic boundary bias, which the paper's grouping analysis attributes to grouping.
- **Reviewer:** "Your morphometry conclusions (C5) may be specific to an uncalibrated baseline."
- **Fix:**
  - Cite the challenge entries (or state that no official results were public at writing; G16).
  - Score the released entry with your evaluator on TEM1 (R21 row 3).
  - Add a one-line check: apply a global myelin-probability scaling to B1 out-of-fold predictions and see how much of the g-MAE gap it closes. CPU, if B1 probabilities are kept (`data/predictions/b1_ext_prob` suggests they are for outside sets; check the out-of-fold ones).

### R23 (S) Training variance is not part of any CI
- B1 (development split), the reference, CP-FT and seven of the eight benchmark arms each have **one** training run.
- The one replicate (R1b) differs from R1 by **+0.031 [0.016, 0.046] in violation**, which is "significant" under the mouse bootstrap. That proves the CIs capture only test-set sampling.
- The noise yardstick N comes from *one* replicate pair, so it is itself extremely noisy.
- **Fix (G2):**
  - Two more seeds of R1, R2 and R6: 6 runs, ≈ $21 on A10G.
  - Report seed SD next to every arm.
  - For B1, the 3-fold models give a partial training-variance picture (per-fold F1); show it.

### R24 (S) The repeat-annotation ceiling is small and is compared across different images
- It has 118 matched fibers (TP 118, FP 7, FN 11) from 28 tile pairs, has no CI, and it is unknown whether the annotators differed.
- "B1 comes within 0.025 F1 of the ceiling" compares a ceiling on overlap tiles with B1 on the development split, which are different images.
- **Fix:**
  - Give the ceiling a bootstrap CI over pairs; it will be wide.
  - Score B1 on the *same* 28 pairs for a like-for-like gap.
  - Keep the "repeat-annotation" wording (already done).

### R25 (m) Other evaluation gaps that a careful reviewer might list
- **Multiplicity:** about 15 frozen tests and no statement on family-wise error. Add one sentence: each rule decides one claim; no claim rests on the conjunction; the CI-based rules would survive Holm correction (check that this is true).
- **Two separation counts:** taxonomy "separation family" (2) and diagnostic merges and splits (4 + 2) appear side by side. Define them once, early.
- **The 3-fold separation share (3.8%) is six times the development split's (0.6%)** and is not discussed. One sentence on why.
- **Coincidence:** CP-FT's "GT fibers missed 79.5%" equals B1's broad share of 79.5%. Readers will think it is a typo, so add "(coincidence)" or reword.
- **Standard EM instance metrics** (VI split/merge, Nunez-Iglesias 2013; AP across IoU thresholds) are absent. EM reviewers expect at least VI split/merge next to the merge and split counts.
- **The ASTIH "artefact" claim** (their published TEM1 F1 0.791 comes from seed placement) is high-stakes, since ASTIH authors may be reviewers (MIDL). Contact them before submission (D-38).
- **Anonymity:** the public GitHub repo with identical numbers is indexed by search engines (it surfaced in our own search for the challenge). Most double-blind venues allow preprints and repos, but don't link it, and check the venue's policy.
- **Frozen-rule verifiability:** the repo is public on GitHub, and push events carry server-side timestamps. The paper undersells this ("cannot be verified independently").
  - Archive the repo now (Software Heritage or a Zenodo snapshot, which gives a DOI).
  - Put a table of rule → freeze date → archived snapshot in the *supplement* (anonymised for review). The writing skill bans hashes in the paper body, not in supplementary material.

---

## 4. Writing and positioning

### R26 (M) The paper is one manuscript carrying three papers, in a format no conference accepts
- **Length:** 19 pages in IEEEtran *conference*. IEEE conferences in this area allow 4-8 pages, and MIDL and MICCAI allow 8.
- **Breadth:** five contributions, more than 15 hypotheses, six Discussion subsections, and an appendix with 13 sections.
- **Reviewer:** "Unfocused; the key message is lost."
- **Options:**

| Option | What | Fit |
|---|---|---|
| **A (recommended)** | Keep one paper, in a **journal** with long-form analyses: MELBA (Machine Learning for Biomedical Imaging), Medical Image Analysis, or a domain venue such as Neuroinformatics or Journal of Neuroscience Methods. Cut the main text to the selection/stratification story; the benchmark becomes one section; morphometry becomes a short section or the supplement | Rigour and negative results are valued; length fits |
| **B** | Split it. **Paper 1** (MIDL/MICCAI, 8 pages): evaluator + selection + learned stratification (C1-C3, H1/H6/H8/H11/H4). **Paper 2**: the controlled-omission benchmark and the negative methods result (C4), after the sweep and seeds; MELBA, or a negative-results workshop (e.g. ICBINB, if it runs in 2027) | Two focused papers, but two rounds of reviewing |
| C | One 8-page conference paper with everything | Not feasible without losing the evidence that makes it credible |

- The venue decision should be made with the supervisor. It also settles the anonymisation question (named author block vs. double-blind).

### R27 (S) Abstract and framing
- The abstract is 262 words and full of numbers. For conference venues, cut it to about 200 and use the bound wording from R5.
- Remove "both families … learn to skip thin-myelin fibers" overreach if R14 is not fixed. Say "in two models" rather than "in both families".
- The Discussion has several mechanisms marked "plausibly", which the Limitations list as untested. Two of them can be tested cheaply on CPU. Test them, or cut them to one sentence each:
  - the watershed cutting at the neck between rings of unequal thickness: stratify g error by the thickness ratio of touching neighbours;
  - ring breaks letting the flooding cross into a neighbour: compare g error for broken rings with and without a touching neighbour.
- The appendix's process narrative ("our first registration ran ECC in the wrong direction…", "we found and fixed that bug") is admirable but reads like a lab notebook. Keep one sentence per incident in the supplement.
- **Related-work additions** (all verified; details in the evidence note):
  - Vorontsov & Kadoury 2021;
  - Vădineanu et al. 2022 (MIDL);
  - Rädsch et al. 2023 (*Nat. Mach. Intell.*, labelling instructions);
  - Maier-Hein et al. 2018 (*Nat. Commun.*, rankings depend on reference annotators: H4);
  - Northcutt, Athalye & Mueller 2021 (NeurIPS D&B, test-set label errors change rankings: H4);
  - Caicedo et al. 2019 (*Cytometry A*, object-level error types for nuclei);
  - Gotkowski et al. 2024;
  - Engelson et al. 2024 (LNQ, MELBA);
  - Zhao et al. 2023 (MELBA, PU cell detection);
  - Komura et al. 2023 (*Patterns*, pathologists skip atypical cells);
  - Nunez-Iglesias et al. 2013 (VI split/merge);
  - Harada et al. 2026 (*Cancer Science*, label noise in pathology segmentation inflates AI performance). Read it before citing.
  - This brings the bibliography to about 53, still within the skill's "about 40 top-venue" spirit if a few weaker entries go.

---

## 5. Prioritised action list

**Tier 1: no GPU, highest value per hour**

| # | Action | Fixes |
|---|---|---|
| 1 | Expert validation of the taxonomy: stratified ~150 errors, 2 blinded raters, κ, confusion matrix, corrected selection share with CI | R5, R6, T-20, H7 |
| 2 | AxonPath zero-shot thin/normal gap on TEM1 (existing predictions) + logistic model with covariates | R20, R21 |
| 3 | \oselb / \osep gains and family shares on TEM1 and TEM2 for B1 and the reference; scope the title | R1 |
| 4 | Add the missing prior work (R3, R12, R27 list); narrow gaps (iv)-(v) to SAR instance-level omission | R3, R4, R12 |
| 5 | Abstract: bounds, not 79.5% as a point; rename the \oselb gain; attribute or reframe the separation premise | R5, R7 |
| 6 | Limitations: animal-level dependence; simulated protocol ≠ real protocol; fingerprint-cluster bootstrap check | R17, R18 |
| 7 | Per-mouse plots and a permutation or sign test for the 8-mouse contrasts | R19 |
| 8 | Ceiling CI; B1 scored on the same 28 pairs | R24 |
| 9 | Organiser email (protocol, annotators, animal IDs, licence to show images); ASTIH notice | R2, R18, R25 |
| 10 | Decide the venue and structure with the supervisor (Option A or B) | R26 |

**Tier 2: inference only (< $2, or local MPS with permission)**
11. The 2nd-place challenge models and ASTIH's TEM2 model on TEM1: a third selective-label model for H8, plus an out-of-domain complete-label control (R21, R22).

**Tier 3: GPU, needs new budget (about $50 in all on A10G at ≈ $3.5 per 80-epoch run)**

| Item | Runs | ≈ Cost | Fixes |
|---|---|---|---|
| R7 explicit-exclusion arm | 1 | $3.5 | R16; tests the main recommendation |
| R0 complete labels at 80 epochs | 1 | $3.5 | epoch confound |
| Random-omission sweep 20% and 35% (R1, R6) | 4 | $14 | R15 |
| Seeds: R1, R2, R6 × 2 | 6 | $21 | R23 |
| Appearance-driven second protocol (R1, R6) | 2 | $7 | R17 |
| CP-FT at higher resolution with an ignore mask | 2 | ~$5-8 | R14 |

**Route to a methods paper later (M1):**
- Retrain AxonPath, and an instance-first decoder trained for g, on the challenge data.
- Target the 53% \osep headroom in g-MAE, against B1 and the challenge entries.
- Validate on TEM1, TEM2 and AxonPath.
- This is the only thread in the project with measured headroom and no closing negative result. Cost ≈ $15-30.

---

## 6. What not to change
- **Keep the frozen rules and the negative verdicts reported as written.** They are the paper's distinguishing feature.
- **Keep the oracle-before-method lesson** ("an oracle arm costs one run and would have closed our route before round one"). It is the most quotable practical message.
- **Keep the H4 ranking reversal.** Together with Maier-Hein 2018 and Northcutt 2021, it is the cleanest evidence that the problem goes beyond one dataset.
