# Evidence for the C1 reviewer evaluation (4 Dec 2026)

Report: `docs/reports/C1 paper reviewer evaluation.md`.

**Searches:**
- web search (standard and extended);
- Google Scholar in Chrome: the "cited by" list of Vorontsov 2021, and a query for 2024+ papers on missing or incomplete annotations;
- GitHub API for the challenge site repository and one participant repository.

**PDFs saved to `docs/references/papers/`** (git-ignored, all open access): the first five papers below.

## Prior work missing from the paper

| Source | Verified content | Bears on |
|---|---|---|
| Vorontsov & Kadoury, "Label noise in segmentation networks: mitigation must deal with bias", MICCAI DGM4MICCAI/DALI 2021, LNCS 13003; arXiv 2107.02189 (`vorontsov2021_label_noise_bias_2107.02189.pdf`) | The abstract (read in Scholar and the PDF) says supervised and semi-supervised segmentation is "robust or fairly robust to unbiased errors but sensitive to biased errors". Their numbered findings: "1. All models have robustness to unbiased errors. 2. All models are sensitive to biased errors." Data: brain-tumour MRI. Scholar shows 34 citations | R3: the paper's Section IV-D message is prior art |
| Vădineanu, Pelt, Dzyubachyk, Batenburg, "An Analysis of the Impact of Annotation Errors on the Accuracy of Deep Learning for Cell Segmentation", MIDL 2022, PMLR 172:1251-1267 (`vadineanu2022_midl_annotation_errors.pdf`) | They simulate omission by random deletion at rω ∈ {10, 20, 30, 50, 70}%. In their conclusion, omissions "(rω ≤ 30%) present a negligible impact to both MSD and UNet" (per the PDF text) | R3, R15: 7% random omission is a known-harmless regime |
| Vădineanu et al., *J. Imaging* 10(7):172, 2024 | Upgrading low-quality annotations, including omission | R3 (optional) |
| Gütter, Kruspe, Zhu, Niebling, "Impact of training set size on the ability of deep neural networks to deal with omission noise", *Front. Remote Sens.* 2022 | Omission noise as a named noise type (title and Scholar abstract only) | R3 (optional) |
| Rädsch et al., "Labelling instructions matter in biomedical image analysis", *Nat. Mach. Intell.* 5:273-283, 2023, doi 10.1038/s42256-023-00625-5; arXiv 2207.09899 (`raedsch2023_labelling_instructions_2207.09899.pdf`) | 76% of recent MICCAI challenges did not report labelling instructions; instructions change annotation quality | R2, R27: the protocol as a first-class variable |
| Maier-Hein et al., "Why rankings of biomedical image analysis competitions should be interpreted with care", *Nat. Commun.* 9:5217, 2018; arXiv 1806.02051 (`maierhein2018_rankings_care_1806.02051.pdf`) | A ranking is not robust to the choice of reference annotators, among other factors; 66% of tasks did not describe how the reference was made | H4 (R27) |
| Northcutt, Athalye & Mueller, "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks", NeurIPS 2021 Datasets & Benchmarks; arXiv 2103.14749 (`northcutt2021_test_set_label_errors_2103.14749.pdf`) | Test-label errors can reverse model rankings (ResNet-18 overtakes ResNet-50 with 6% more noisy test examples) | H4 (R27) |
| Caicedo et al., "Evaluation of Deep Learning Strategies for Nucleus Segmentation in Fluorescence Images", *Cytometry A* 95(9):952-965, 2019, doi 10.1002/cyto.a.23863 | An evaluation framework measuring "the types of errors", with object-level F1. The exact category names were not confirmed from the full text; check PMC6771982 before citing specifics | R27: prior object-level error typing in bio-instance segmentation |
| Gotkowski et al., arXiv 2403.12834: v1 (Mar 2024) "Embarrassingly Simple Scribble Supervision for 3D Medical Segmentation"; v2 (Aug 2025) "Revisiting 3D Medical Scribble Supervision" | The partial loss is computed on annotated voxels only, through nnU-Net's ignore label | R12: correct citation for the ignore mechanism |
| Komura et al., "Restaining-based annotation for cancer histology segmentation…", *Patterns* 2023 | Pathologists' annotations miss atypical cells (already in the project's novelty report; not in the paper) | R27 |
| Harada et al., "Label noise in pathological segmentation is overlooked, leading to potential overestimation of artificial intelligence", *Cancer Science* 2026 | Snippet only: dilation and omission noise in pathology labels. **Read the full text before citing** | R27 (candidate) |
| Engelson et al. (LNQ, MELBA 2024); Zhao et al. (MELBA 2023, PU cell detection) | Already summarised in `docs/reports/C3 incomplete label learning novelty.md` as the closest prior work; still not in `references.bib` | R4, R12 |

## Challenge status and a participant entry

- **Challenge site source** (`alexandrojim/tem-challenge`): the last commit is 11 Nov 2026 ("update challenge"). No leaderboard or results commit since then, so there is still no official public leaderboard.
- **Participant repository `DiegoBravoH/tem-axon-myelin-seg`** (created 13 Nov, last push 18 Nov 2026). Its README claims **"2nd place"** (self-reported).
  - **Method:** 2D nnU-Net fine-tuned from AxonDeepSeg's multires-TEM model; 5 folds × 250/500 epochs, 10 models ensembled with mirroring TTA.
  - **Post-processing:** 2× downsampling; myelin probability × 0.7 before the argmax, which "lowers the g-ratio error"; axon-seeded watershed; "annotation-aware filters" that remove fibers whose axon touches the border or that lack myelin.
  - **Results:** 5-fold out-of-fold Dice 0.8889, HD95 497 nm and **g-ratio MAE 0.0096**, computed with their own re-implementation of the official metrics.
  - **Weights:** public (Google Drive, about 1.8 GB, SHA-256 checked by their script).
  - **Our B1 for comparison:** 3-fold out-of-fold g-MAE 0.0161 (`05-results.md`, H5). The matching rules may differ.
  - **Bears on:** R21, R22.
- **The project's own public repo** came up in a general web search for the challenge, along with the B1 F1 of 0.904 on 53 development images. This bears on anonymity (R25).

## Local facts used

- **Separation shares on TEM1** (`results/paper/h4_tem1.json`): B1 12.4% [8.6, 16.6]; Cellpose+B1 3.2%; AxonPath 28.3%; in-domain reference 30.6%. On TEM2 B1 has 23.6% (`05-results.md` §11). Bears on R1.
- **Challenge-site snapshot** (`docs/references/challenge-site-snapshot/challenge.md`): the motivation stresses paired output and generalisation, not touching fibers. The AxonPath README (`external/axonpath`) has no mention of touching, adjacent or merged fibers. Bears on R7.
- **Existing TEM1 predictions for the H4 models** are in `data/predictions/h4_tem1/{axonpath,cellpose_b1}`. `h4_tem1.json` has no thin-fiber field, so the AxonPath thin/normal gap was never computed. Bears on R21.
- **Realism table:** 25.5% of B1's unlabelled-real predictions fall in the simulated stratum, so 74.5% do not. Bears on R17.
