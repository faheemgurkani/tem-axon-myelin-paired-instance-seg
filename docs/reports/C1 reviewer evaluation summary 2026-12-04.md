# C1 paper reviewer evaluation: summary

**Date:** 4 December 2026

Short version of the full review in `docs/reports/C1 paper reviewer evaluation.md` (27 numbered items). The evidence for the literature claims is in `docs/research_notes/C1 paper reviewer evaluation/00_sources.md`.

I read the paper the way a skeptical reviewer would: the full main text, the appendix, your notes and earlier audits, plus a new literature check using web search, Google Scholar in your Chrome and GitHub. The rigour is real. Frozen decision rules, oracles, leakage-aware splits and negative results reported honestly will earn respect from any reviewer. But several things would be flagged, and four of them could sink the paper.

**Overall verdict:** it is an analysis paper with one measurement tool (the evaluator) and one failed method. It is not a methods paper. Submitted today, I'd expect a borderline reject at MIDL/MICCAI and a major revision at a journal like MELBA or Medical Image Analysis.

## 1. Hypothesis, problem statement and gaps

- **The title claims more than your own data support.** "Selection, not pairing" holds only on the challenge labels. On TEM1, where labels are near-complete, separation is 12.4% of B1's errors and 30.6% of the reference model's. On TEM2 it is 23.6%. Those numbers are already in your appendix, and reviewers will find them.
- **The headline finding belongs to one dataset.** Every other label set has only 3–11% selection errors. That dataset has no paper, no written protocol, unknown annotators and an unstated licence. Lead instead with what carries over to other datasets: metrics mix up protocol disagreement with model error, models learn the protocol, and F1 rankings flip between label sets.
- **The central message about omission is already published, and the paper doesn't cite it.**
  - Vorontsov & Kadoury (2021) found segmentation networks are "robust or fairly robust to unbiased errors but sensitive to biased errors".
  - Vădineanu et al. (MIDL 2022) found random omission of up to 30% has negligible impact.
  - What is still new is narrower: omission that depends on a fiber's appearance, at the instance level, tested where every missed fiber is known.
- **The abstract reports the upper bound as the finding.** 79.5% is the broad share, and the strict share is 16%. The oracle behind "+0.084 F1" deletes every background false positive, including true ones. Expect a reviewer to call this circular.
- **Nobody is quoted holding the premise you test.** Neither the challenge site nor AxonPath says that separating touching fibers is the hard part. Either cite someone who does, or say honestly that it was your own plan and you set a go/no-go rule before building a nested decoder. The second version reads well.

## 2. Is it a methods paper?

No. The selection-aware training is assembled from existing parts and failed both frozen tests. Other method problems a reviewer will raise:

- **Wrong citation:** the ignore-label mechanism should be cited to Gotkowski et al. 2024, not Isensee 2021. The two closest prior works your own notes found (LNQ by Engelson et al., and Zhao et al.'s PU cell detection) are missing from the paper.
- **No nested decoder was trained.** The paper concludes a nested decoder has little to fix, but AxonPath was only run zero-shot. The oracle also shows 53% headroom in g-ratio error, so retraining AxonPath is the obvious next experiment. It is also your route to a real methods paper later.
- **The second model family is handicapped.** Cellpose-SAM was trained at 1/6 resolution with no ignore label, and its TEM1 recall is 0.618.
- **The benchmark could hardly be won.** A 7% random-omission rate is already known to be harmless, so the oracle failing was predictable.
- **The simulated protocol isn't the real one.** It cuts on g and eccentricity thresholds, while the real protocol excludes abnormal ultrastructure.

## 3. Evaluation depth and credibility

- **The error taxonomy has never been checked against experts.** Only 16 + 12 errors were looked at, by one non-expert. Two blinded raters on about 150 errors, with agreement scores, would do more for credibility than anything else.
- **Animal-level dependence is ignored.** There are no animal IDs, so folds may share mice and the confidence intervals are probably too narrow. This is not in your Limitations.
- **8-mouse intervals are approximate.** A percentile bootstrap over 8 mice undercovers, so add per-mouse plots and a sign test.
- **Training variance is in no CI.** Most models and arms ran once. The one replicate shows a "significant" difference in violation between two identical recipes.
- **H8's domain-shift confound has free controls you haven't used.**
  - AxonPath's thin-fiber gap on TEM1 can be computed from predictions you already have, on CPU.
  - ASTIH's released TEM2 model can be run on TEM1.
  - The 2nd-place challenge models can be run on TEM1.
- **Is B1 strong enough?** A challenge entry claiming 2nd place (self-reported, public weights) reports g-error 0.0096 against B1's 0.0161. Their metric code may differ, but a reviewer will ask.

## 4. Length and structure

19 pages in an IEEE conference template fits no conference. Either move to a long-form journal, or split it into an 8-page paper (evaluator, selection, learned stratification) and a separate benchmark/negative-result paper. That decision should be made with your supervisor.

## Where everything is

- `docs/reports/C1 paper reviewer evaluation.md`: 27 numbered items, each with severity, the reviewer's likely words, a fix and its cost, plus a prioritised action list. Tier 1 needs no GPU at all; Tier 3 needs about $50 of new budget.
- `docs/research_notes/C1 paper reviewer evaluation/00_sources.md`: the evidence behind the literature claims.
- Also updated: a log entry in `docs/notes/07-plan.md`, a plain-words Q&A in `docs/self_study_notes/17-reviewer-evaluation-qa.md`, and `CLAUDE.md`.
- The report, evidence note and plan entry are committed and pushed (`1b8c1d7`).
- Five new PDFs (Vorontsov, Vădineanu, Rädsch, Maier-Hein 2018, Northcutt 2021) went straight into `docs/references/papers/`. They are open-access, so I fetched them directly and nothing needed your approval in the browser.
- I made no changes to the paper itself, so you can choose which fixes to take.

## Sources

- [Vorontsov & Kadoury 2021 (arXiv)](https://arxiv.org/abs/2107.02189v1)
- [Vădineanu et al., MIDL 2022](https://proceedings.mlr.press/v172/vadineanu22a.html)
- [Rädsch et al. 2023](https://link.springer.com/article/10.1038/s42256-023-00625-5)
- [Maier-Hein et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6284017)
- [Northcutt et al. 2021](https://arxiv.org/abs/2103.14749)
- [Caicedo et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6771982)
- [Gotkowski et al. 2024](https://arxiv.org/abs/2403.12834)
- [Challenge 2nd-place entry](https://github.com/DiegoBravoH/tem-axon-myelin-seg)
- [MIDL 2027 call status](https://mldeadlines.com/conference/midl/)
