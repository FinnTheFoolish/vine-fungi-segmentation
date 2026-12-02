# Project Proposal: Fungi Segmentation in Vine Wood Microscopy

Dec 1, 2026 · @Someone

## Summary

This project compares three segmentation approaches for fungal filaments in fluorescence micrographs of vine wood: a swarm-optimised filter pipeline, a feature-based random forest, and a U-Net. It evaluates them with overlap and topology metrics rather than pixel accuracy alone.

**Working title:** *Beyond Pixel Accuracy: Swarm-Optimised, Feature-Based and Deep Segmentation of Fungal Pathogens in Vine Wood Fluorescence Microscopy*

**Candidate research question:** How do a particle-swarm-optimised, interpretable filament pipeline, a random forest and a U-Net compare when the results are scored with class-balanced and topology-aware metrics? And what does each cost in compute and labelled data?

The gap this targets is concrete. The dataset's own paper reports only pixel accuracy. On images where fungi cover a small fraction of the pixels, that metric can look high even when most of the fungus is missed (see Background).

## Background and related work

There is one prior paper on this exact data. It is a reasonable baseline to reproduce, but it leaves clear methodological gaps.

**The biological problem.** Grapevine trunk diseases (GTDs) such as Esca are caused by fungi that colonise and degrade the wood. They are a major cause of vine decline worldwide and are hard to detect before late stages ([Fernandez et al., 2024](https://doi.org/10.1038/s41598-024-55186-3)). The dataset authors inoculate vine cuttings and image them with fluorescence microscopy. In these images, the pathogen shows up as green-yellow filaments against yellow-brown wood autofluorescence ([Munsch et al., 2024](https://journals.hs-offenburg.de/index.php/urai/article/view/6)).

**The source paper (Munsch et al., 2024).** The authors generate synthetic training images with an image-formation model. Filament shapes come from DRIVE retinal-vessel masks. Spatially varying blur comes from a depth map modelled as a Gaussian Markov random field. Their findings:

- They compare a random forest (80 trees, 57 hand-crafted filter channels selected in Ilastik) with a U-Net (Adam optimiser, binary cross-entropy loss, batch size 1). The best accuracies were around 92–97%.
- Training on synthetic images alone transferred very poorly to real images. The random forest scored 2.69% accuracy on subset B1 and 6.58% on B3.
- Adding synthetic images to real ones gave a gain of about 1.6 points, but only on the hard, blurry subset.
- They report **pixel accuracy only**, with no Dice, IoU or variance across folds.

**Gaps this project can exploit:**

1. *Metric gap.* Fungi occupy a small share of pixels, so a model that predicts "no fungus" everywhere can still score high accuracy. Class-balanced metrics (Dice, MCC) are needed to show whether filaments are actually found.
2. *Topology gap.* For filaments, what matters is whether the network stays connected, not just pixel overlap. clDice is a topology-preserving measure and loss for tubular structures. It improved connectivity and Dice on vessel, road and neuron datasets ([Shit et al., 2021](https://arxiv.org/abs/2003.07311)), but it has not been applied to this dataset.
3. *Swarm-intelligence gap.* Particle swarm optimisation (PSO) and ant colony optimisation (ACO) are widely used for multilevel threshold selection, usually with unsupervised objectives such as Otsu or Kapur entropy ([Ma et al., 2024](https://doi.org/10.1371/journal.pone.0306283); [Yin, 2007](https://core.ac.uk/works/100910242)). ACO has also been used to trace curvilinear structures ([Tan et al., 2010](https://doi.org/10.1609/aaai.v24i1.7665)). No published work applies swarm methods to this problem.
4. *Sim-to-real gap.* The paper shows the failure of synthetic-only training but does not explain it. The same sim-to-real problem appears in other plant fluorescence imaging work ([Sapoukhina et al., 2022](https://doi.org/10.3389/fpls.2022.969205)).

**Adjacent work worth citing:** CNN classification of grapevine fungal spores with up to 97.4% accuracy ([Crespo-Michel et al., 2023](https://doi.org/10.1016/j.jafr.2023.100805)). Also CNN detection of powdery-mildew hyphae on grape leaf disks, at 94.3% validation accuracy ([PMC7706338](https://pmc.ncbi.nlm.nih.gov/articles/PMC7706338)).

## Dataset

The dataset is an image segmentation dataset: microscope images paired with binary masks marking the fungus. It is not a table of features, which changes how the preprocessing requirements apply (see Preprocessing).

| Property | Value | Source |
| --- | --- | --- |
| Instances | 1,308 images | [UCI](https://archive.ics.uci.edu/dataset/966/an+eye+on+the+vine+-+a+dataset+for+fungi+segmentation+in+microscopic+vine+wood+images) |
| Download | One zip archive, 156.4 MB | UCI |
| Licence | CC BY 4.0 (cite DOI 10.24432/C5WK7G) | UCI |
| Labels | Binary pathogen mask per image | [Munsch et al., 2024](https://journals.hs-offenburg.de/index.php/urai/article/view/6) |
| Synthetic image size | 256 × 256 RGB | Munsch et al. |
| Real image source | 15 microscope acquisitions at x10 and x40 magnification | Munsch et al. |

**Subsets described in the paper:**

| Subset | Contents | Images |
| --- | --- | --- |
| A | Synthetic images (DRIVE filament shapes, modelled blur) | 427 |
| B1 | Real images with fungi, lower quality and more blur | 247 |
| B2 | Real images without fungi (control plants) | 312 |
| B3 | Real images with fungi | 569 |
| C | Mix of A, B1 and B3 | 128 |

A + B1 + B2 + B3 = 1,555, which does not match the 1,308 listed on UCI. However, A + B2 + B3 = 1,308 exactly. That suggests the hard B1 subset may not be in the public release, or that it overlaps with the others. **Milestone 1 must establish what the zip actually contains** before any other design decision is locked in.

**What "no missing values" means here.** UCI's flag is written for tabular data. For images, the equivalent checks are:

- every image has a mask
- mask and image sizes match
- masks are strictly binary
- no file is corrupt
- B2 masks are empty, as they should be

The report should run and state each of these checks rather than relying on the UCI flag.

**A leakage risk to design around.** The synthetic filaments were made by cropping DRIVE masks and rotating them by 90°, 180° and 270°. Real images come from only 15 acquisitions. A random split can therefore put near-copies of the same filament, or tiles from the same slide, in both train and test. That would inflate every score. Splits must be grouped (see Evaluation).

## Research questions and novel contribution

The recommended novel contribution has two parts:

- the first swarm-intelligence method applied to this dataset
- the first evaluation of this dataset with class-balanced and topology-aware metrics

These are measured against reproduced baselines from the source paper.

| ID | Question | Hypothesis (to be tested, not assumed) |
| --- | --- | --- |
| RQ1 | Does pixel accuracy rank the methods differently from Dice, MCC and clDice? | Yes. Accuracy will overstate methods that under-segment thin filaments. |
| RQ2 | Can a PSO-tuned, interpretable filament pipeline with about 6 parameters match a random forest or U-Net on Dice? | It will trail the U-Net on clean images but stay competitive on blurry ones, at a fraction of the training cost. |
| RQ3 | Does a topology-aware loss (soft-clDice) improve filament connectivity over Dice + BCE for the U-Net? | clDice improves; Dice changes little. |
| RQ4 | Why does training on synthetic images alone fail on real images? | Intensity and colour statistics differ measurably between A and B. Exploratory analysis will show this. |
| RQ5 | What does each method cost in training time, inference time and labelled images? | The ordering is PSO pipeline < random forest < U-Net on compute. The U-Net needs the most labels. |

With the 2-week deadline, RQ1–RQ3 are core. RQ4 is answered from the exploratory analysis only, with no extra training runs. RQ5 costs nothing extra, because every run logs its own time and memory.

The novelty claim must be re-checked just before writing up, with a fresh literature search for this dataset's DOI. A 2025–2026 paper may have filled the gap since this proposal was written.

## Approaches

The recommendation is three main approaches plus a zero-training baseline. Approach 1 is the swarm-intelligence method.

**Verdict on swarm intelligence: applicable, with one caveat.** PSO cannot sensibly classify individual pixels. Its strength is searching a small, non-differentiable parameter space, which is exactly what a hand-built filament pipeline has. So the swarm is used as the *learner* for an interpretable pipeline, rather than replacing a neural network.

The weaker option is the common one in the literature: PSO choosing Otsu or Kapur thresholds with no labels. It would likely fail here, because wood autofluorescence also has bright regions that a threshold would pick up. Showing that failure is still worth a short ablation.

| # | Approach | How it works | Why it should be effective | Portfolio value | Main weakness |
| --- | --- | --- | --- | --- | --- |
| 0 | Unsupervised baseline | A Frangi or Sato vesselness filter, then Otsu thresholding. No training. | Vesselness filters are designed for tube-like structures, which these filaments are. | Sets a performance floor; shows you know classical image processing | Picks up wood texture as false filaments |
| 1 | **PSO-tuned filament pipeline** (swarm intelligence) | Particles search about 6 parameters: vesselness scales, threshold, hue window, minimum object size and morphological closing. Fitness is mean Dice on training images. | Only a handful of parameters, so it needs few labels. Every learned value can be read and explained. | Novel for this dataset. Shows optimisation from first principles if PSO is written by hand. | Fitness evaluation is expensive: particles × iterations × training images. Limited by what the filters can express. |
| 2 | Random forest on filter features | Per-pixel classifier on a filter bank: Gaussian, Hessian, Laplacian of Gaussian, structure tensor and Gabor responses. | Reproduces the source paper's strongest model, giving a direct comparison | Shows you can reproduce published work, an underrated research skill | Large memory use (pixels × 57 channels). Ignores spatial context beyond the filters. |
| 3 | U-Net | Encoder–decoder CNN trained with Dice + BCE loss, with a soft-clDice variant for RQ3 | Standard architecture for biomedical segmentation with small datasets ([Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597)) | Expected by any ML reviewer; the topology-aware loss adds depth | Needs a GPU for reasonable training times. Less interpretable. Overfits easily with about 15 acquisitions. |

**Optional swarm extension:** use ACO to trace and reconnect broken filament fragments in Approach 1's output, inspired by ACO curve extraction ([Tan et al., 2010](https://doi.org/10.1609/aaai.v24i1.7665)). It is novel but risky, so it is out of scope for the 2-week plan and goes under Future Work.

**Why not PSO for U-Net hyperparameters?** It is possible, but each fitness evaluation is a full training run, which is too expensive here. It also makes the swarm a side tool rather than a method being studied. Mention it under Future Work instead.

&#91;embedded content: experimental pipeline · 4 methods, 1 shared evaluation\]

All four methods see the same grouped folds and are scored by the same evaluation code, so differences come from the methods, not the setup.

## Preprocessing and exploratory analysis

Preprocessing is a full chapter of the report. Each step is stated, justified and, where it could change results, tested as an ablation. The main adjustment to the brief: for images, "outliers", "skew" and "encoding" mean something different than for tables.

**1. Integrity audit.** Run the checks listed under Dataset and report the counts in a table.

**2. Outlier and anomaly analysis.** Compute a feature vector for each image, then look for unusual images:

- *Per-image features:* mean and standard deviation of each RGB and HSV channel, contrast, blur (variance of the Laplacian), signal-to-noise estimate, foreground fraction from the mask, and number of connected filament pieces.
- *Plots:* box and violin plots per subset, a scatter matrix, and a 2-D UMAP or PCA embedding coloured by subset.
- *Detection:* flag images with Isolation Forest and the IQR rule, and show a gallery of the flagged images.
- *Near-duplicates:* detect them with perceptual hashing. This matters because of the rotated DRIVE crops.
- *Decision rule, set in advance:* keep outliers unless they are corrupt. Report results with and without them, since microscopy outliers are often real but hard cases.

**3. Skew and imbalance.** Pixel-level class imbalance (fungus vs background) is the skew that matters most, because it drives the choice of loss and metric. Measure:

- the distribution of foreground fraction per image
- skewness and kurtosis of the per-image features
- image-level balance, i.e. fungus present vs absent (B2)

Plot each as a histogram. Then compare the synthetic and real distributions with Kolmogorov–Smirnov tests. This answers RQ4.

**4. Encoding — discussed, mostly not applied.** One-hot and ordinal encoding transform categorical *features*. Pixels are continuous intensities, so the report should explain why these techniques do not apply rather than force them in. The encoding decisions that *do* exist:

| Decision | Options | Recommendation and reason |
| --- | --- | --- |
| Mask values | {0, 255} vs {0, 1} vs one-hot two-channel | {0, 1} with a single sigmoid output; for binary segmentation, one-hot adds nothing |
| Colour space | RGB vs HSV vs CIELAB | Test it: fungus (green-yellow) and wood (yellow-brown) differ mainly in hue, so HSV or Lab may separate them better |
| Intensity scaling | \[0, 1\] vs per-image z-score vs dataset z-score | Ablation: per-image scaling may cancel out brightness differences between acquisitions |
| Subset or magnification metadata | One-hot as model input vs grouping only | Grouping only: feeding it to the model would let it learn the source rather than the fungus |

**5. Augmentation (training data only).** Flips, 90° rotations, small brightness and contrast jitter, and blur. Keep colour shifts mild so the hue cue is not destroyed. Using the source paper's synthetic set A as augmentation is itself a variable to test.

**6. Tiling.** If real images are larger than 256 × 256, cut them into overlapping tiles, and when predicting, blend the tile outputs back together. All tiles from one acquisition stay in the same fold.

## Evaluation metrics and protocol

The headline metric is Dice (equal to F1 for segmentation). Every method is reported on the same grouped folds, as mean ± standard deviation, with paired significance tests. Pixel accuracy is still reported so the results can be compared with the source paper.

| Metric | What it measures | Why include it |
| --- | --- | --- |
| **Dice / F1** | Overlap between predicted and true fungus pixels | Standard headline metric for segmentation; robust to class imbalance |
| IoU (Jaccard) | Overlap, penalising errors more strictly | Commonly reported alongside Dice; reviewers expect it |
| Precision and recall | False positives vs missed fungus | Shows *how* a method fails (wood picked up vs filaments missed) |
| Pixel accuracy | Share of pixels labelled correctly | Only for comparison with Munsch et al.; expected to be inflated |
| Matthews correlation coefficient (MCC) | Correlation between prediction and truth, balanced across classes | Stays meaningful under heavy imbalance |
| Area under the precision–recall curve | Ranking quality across all thresholds | Removes the choice of threshold as a source of bias (Approaches 2 and 3) |
| **clDice** | Overlap of skeletons (centrelines) | Measures whether filament *connectivity* is kept; the topology novelty |
| 95th-percentile Hausdorff distance | Worst-case boundary error | Optional; catches stray far-off detections |
| False-positive rate on B2 | Fungus predicted on healthy wood | Important in practice: a detector must stay silent on control plants |
| Compute | Training time, inference ms per image, peak memory | Answers RQ5; hardware is stated alongside |

**Protocol:**

- 5-fold cross-validation, matching the source paper. Folds are **grouped by acquisition** for real images and by **DRIVE source image** for synthetic ones, using scikit-learn's `StratifiedGroupKFold`. Stratify on fungus present vs absent.
- A final hold-out test set is fixed in milestone 1 and used **once**. Model selection uses only the validation folds.
- Paired Wilcoxon signed-rank tests on per-image Dice, Holm-corrected for multiple comparisons. Report bootstrap 95% confidence intervals.
- 3 random seeds per configuration for the U-Net and PSO, since both are stochastic. Report the spread.
- Prediction thresholds are tuned on validation data, never on the test set.
- **Pre-register:** commit the metrics, splits and hypotheses to the repository *before* running the experiments. This guards against unconscious cherry-picking and makes a strong point in the paper.

## Technology stack

Use Python 3.12 for everything. Keep heavy computation in vectorised NumPy, PyTorch on the GPU and Numba, so slow pure-Python loops are kept out of the critical path. Pin exact versions in a `uv.lock` file on day one.

**Language choice:**

| Language | Strengths here | Shortcomings | Verdict |
| --- | --- | --- | --- |
| **Python** | Best ecosystem for segmentation and computer vision (PyTorch, scikit-image, scikit-learn); what reviewers expect | Pure-Python loops are slow, and the GIL limits threads. Mitigate with NumPy, Numba and joblib processes. | **Use** |
| Julia | Fast native loops, a good fit for a hand-written PSO | Much smaller deep-learning ecosystem; fewer readers can run it | Mention as an alternative only |
| R | Strong statistics and plotting | Weak for deep learning and image segmentation | Not needed: SciPy and statsmodels cover the tests |
| C++ / CUDA | Fastest possible | Development cost far outweighs the benefit at 1,308 images | No |

**Libraries.** The two versions below were checked; the others should be pinned to the current release when the environment is created.

| Library | Role | Version | Shortcomings and notes |
| --- | --- | --- | --- |
| PyTorch + torchvision | U-Net training (Approach 3) | 2.15.0 ([released Oct 2026](https://dev-discuss.pytorch.org/t/pytorch-2-15-0-general-availability/3470); requires Python 3.11+) | GPU kernels are not deterministic by default; set `torch.use_deterministic_algorithms` and seeds, and note the remaining variance |
| scikit-learn | Random forest, grouped folds, metrics | 1.9.1 ([Sep 2026](https://pepy.tech/projects/scikit-learn); Python 3.11–3.14) | Random forest on millions of pixel rows is memory-heavy; subsample pixels in a stratified way and document it |
| scikit-image | Frangi/Sato filters, morphology, skeletons (for clDice) | Pin at setup | CPU only; the multi-scale Hessian is the main cost inside PSO fitness, so cache filter responses |
| NumPy, SciPy | Arrays, statistics tests (Wilcoxon, KS) | Pin at setup | — |
| Numba | Speeding up the hand-written PSO and fitness loop | Pin at setup | Often lags new Python releases, one reason for 3.12 rather than 3.13+ |
| PSO implementation | Approach 1 | Write it yourself (about 100 lines of NumPy), checked against [mealpy](https://pypi.org/project/mealpy) | [PySwarms](https://github.com/ljvmiranda921/pyswarms) is the best-known library, but its last code push was Aug 2024. Your own implementation is also more valuable for the portfolio. |
| segmentation-models-pytorch | Optional ready-made U-Net | Pin at setup | Building the U-Net yourself is more explainable; this library is a cross-check |
| pandas, matplotlib, seaborn, umap-learn | Exploratory analysis and figures | Pin at setup | UMAP is stochastic, so seed it |
| imagehash | Near-duplicate detection | Pin at setup | — |
| Hydra or plain YAML | Experiment configs | Pin at setup | Keeps every run reproducible from one config file |
| MLflow or Weights & Biases | Experiment tracking | Pin at setup | W&B needs an account; MLflow runs locally |

**Compute considerations:**

- *PSO cost* = particles × iterations × training images × cost of one pipeline run. Pre-compute filter responses at a fixed set of scales, so particles only search thresholds and weights. Evaluate fitness on a stratified subset, run particles in parallel with joblib, and use early stopping when the best score plateaus.
- *Random forest cost* is dominated by the pixel rows. Subsample pixels with balanced classes and set `n_jobs=-1`.
- *U-Net cost* needs a GPU in practice. Use mixed precision (AMP). Batch size 1 as in the source paper is slow and makes training noisy; use 8–16 if memory allows and justify the change.
- Record wall-clock time and peak memory for every run, as data for RQ5.

**Hardware plan:**

- **PC, RTX 2060 SUPER, under Linux** — all reported experiments and timings. The card has 8 GB of memory, which is enough for a 256 × 256 U-Net at batch size 8–16 with mixed precision. Turing GPUs accelerate fp16, not bf16, so use fp16 autocast with a gradient scaler. After installing, check that `torch.cuda.get_arch_list()` includes `sm_75`, which confirms the PyTorch build supports this card.
- **M1 Mac** — exploratory analysis, writing and quick debug runs. PyTorch's `mps` backend works for small tests, but never mix Mac and PC timings in the results.
- **Random forest and PSO** run on the PC's CPU. Record the CPU model and core count in the paper's setup section.

## Repository structure and report outline

The README is a plain-language abstract for recruiters. The paper is written in LaTeX in `paper/`, and CI compiles it to `paper/paper.pdf` on every push. GitHub shows committed PDFs directly in the browser, including their figures, but it does not render `.tex` source. Every figure and table is generated by a script, never pasted in by hand.

```text
vine-fungi-segmentation/
├── README.md            # plain-language abstract, results table, one figure, how to reproduce
├── LICENSE              # MIT
├── PREREGISTRATION.md   # hypotheses, metrics, splits, committed before experiments
├── CITATION.cff
├── pyproject.toml / uv.lock
├── .github/workflows/   # tests + LaTeX build of paper.pdf
├── paper/
│   ├── main.tex         # the full paper
│   ├── references.bib
│   ├── figures/         # vector PDFs written by the plotting scripts
│   └── paper.pdf        # built by CI, committed so GitHub displays it
├── configs/             # one YAML per experiment
├── data/                # gitignored; scripts/download.py fetches the UCI zip
├── docs/decisions.md    # decision log, feeds the "what I would change" section
├── src/vinefungi/
│   ├── data/            # loading, integrity checks, grouped splits
│   ├── eda/             # per-image features, outliers, skew, plots
│   ├── methods/         # baseline, pso_pipeline, random_forest, unet
│   ├── swarm/           # hand-written PSO
│   └── eval/            # metrics, clDice, statistics tests
├── notebooks/           # exploration only; nothing the paper depends on
├── results/             # metrics CSVs (generated)
└── tests/               # unit tests for metrics, splits, PSO on known functions
```

**README contents, written for a recruiter:** a one-sentence hook ("Teaching a computer to find fungal disease in grapevine wood"). Then a 150-word plain-English summary, one before-and-after image of the best model's prediction, a short results table with a one-line explanation of Dice, a "skills shown" list, a link to `paper/paper.pdf`, and a one-command reproduction.

**Paper outline (`paper/main.tex`), following a conference-paper structure:**

1. Abstract
2. Introduction: grapevine trunk diseases, why segmentation matters, contributions listed as bullets
3. Related work: the source paper, filament and vessel segmentation, swarm methods for segmentation, topology-aware metrics
4. Data: description, integrity audit, exploratory analysis (outliers, skew, synthetic vs real), encoding discussion
5. Methods: each approach with the reason for every design choice; a diagram of the experimental pipeline
6. Experimental setup: splits, metrics, statistical tests, hardware, seeds
7. Results: tables (mean ± standard deviation), box plots of per-image Dice, PSO convergence curves, precision–recall curves, example predictions
8. Discussion: answers to RQ1–RQ5, failure cases, interpretation of the parameters PSO learned
9. Limitations and threats to validity
10. What I would do differently: research shortcomings and analysis approaches not considered
11. Conclusion
12. References

**Figures and diagrams in LaTeX:**

- Draw flowcharts such as the pipeline diagram in TikZ, directly in the `.tex` file.
- Have matplotlib save plots as vector PDFs into `paper/figures/` and include them with `\includegraphics`.
- Manage citations with BibTeX and `references.bib`.
- Build with a LaTeX GitHub Action (latexmk) and commit the PDF, so both recruiters and academics can read the paper without installing anything.

## Milestones

There are seven milestones, each with a gate that must pass before the next starts. The plan runs from 2 to 15 Dec 2026. The paper is written alongside the work from milestone 2 onward, not left to the end.

&#91;embedded content: two-week plan · 2–15 Dec 2026\]

The PSO search can run on the CPU while you learn PyTorch, so milestones 5 and 6 overlap by a day.

1. **Data and audit.** Download, run the integrity checks, settle the subset question, and fix the grouped folds and hold-out set. If acquisition IDs or subset B1 are missing, email the dataset authors from your careers address on day one, since a reply may take several days. *Gate:* the split file is committed and the integrity table is generated.
2. **Exploratory analysis.** Per-image features, outlier gallery, skew histograms, synthetic vs real comparison. *Gate:* the Data chapter of the report is drafted.
3. **Pre-registration and metrics.** Write `PREREGISTRATION.md` and implement all metrics, with unit tests against hand-checked masks. *Gate:* tests pass; pre-registration committed.
4. **Baselines.** Approach 0 and Approach 2 (the random forest reproduction). *Gate:* the random forest's pixel accuracy is in the same range as the source paper. If not, investigate before going further.
5. **Swarm method.** Hand-written PSO, tested on standard benchmark functions first (sphere, Rastrigin), then the filament pipeline, with convergence plots. *Gate:* PSO beats Approach 0 on validation Dice.
6. **U-Net.** Start with a half-day PyTorch ramp-up: rebuild a small Keras model you know in PyTorch. That teaches the parts TensorFlow hid from you: the explicit training loop, Dataset/DataLoader and moving tensors to the GPU. Then train with Dice + BCE, then the soft-clDice variant. *Gate:* the training curves are stable across 3 seeds.
7. **Final evaluation and write-up.** Run the hold-out test once, run the statistical tests, generate all figures, finish the LaTeX paper and README. *Gate:* someone else can reproduce the README results table from a clean clone with one command.

Stretch goal, only if milestone 7 finishes early: a synthetic-data training ablation for RQ4.

## Risks, limitations and planned reflection

The biggest risk is the data, not the models. Milestone 1 is designed to surface it early.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| The zip's contents differ from the paper (e.g. no B1, or no acquisition IDs) | Grouped splits become impossible; comparison with the paper weakens | Reconstruct groups from filenames or image hashes; if impossible, say so as a threat to validity |
| Data leakage across folds | Inflated scores, which an expert reader would catch | Grouped folds plus near-duplicate detection before splitting |
| PSO pipeline performs poorly | The swarm result looks weak | A negative result is still a finding if the analysis is honest; explain *why* via the parameters it learned |
| 8 GB GPU memory runs out | U-Net training crashes or must be shrunk | fp16 mixed precision, batch size 8, 256 × 256 tiles; fewer channels if still short, reported in the paper |
| Scope creep | Unfinished repository | Fixed 15 Dec deadline; RQ4 limited to the exploratory analysis; ACO dropped |

**Limitations to state from the outset:**

- Only one dataset, from one laboratory.
- The ground truth was labelled by experts whose agreement with each other is unknown.
- The synthetic filaments are shaped like retinal vessels, not fungal hyphae.
- 15 acquisitions limit how far conclusions generalise.

**Keep a decision log from day one** (`docs/decisions.md`): each choice, the alternatives and the reason. That log becomes the "What I would do differently" chapter almost for free. Candidates already visible for that chapter:

- self-supervised pretraining
- foundation-model segmenters such as Segment Anything
- instance segmentation of individual hyphae
- graph-based filament metrics
- measuring agreement between annotators

## Decisions

All eight open questions were answered on 1 Dec 2026. The project ships by 15 Dec 2026, with the U-Net trained on the RTX 2060 SUPER and the paper written in LaTeX.

| Question | Answer | What changes in the plan |
| --- | --- | --- |
| Time budget | 2 weeks, hours not limited | Deadline 15 Dec 2026. RQ1–RQ3 are core, RQ4 is answered from the exploratory analysis only, RQ5 is logged automatically. ACO is dropped to Future Work. |
| Hardware | M1 Mac; Windows/Linux PC with an RTX 2060 SUPER | Train and time all reported experiments on the PC under Linux. Use the Mac for exploratory analysis, writing and small debug runs. |
| Agentic-AI angle | Saved for a separate project; Claude usage not tracked here | This is a pure ML research repository. |
| Audience | README for recruiters with little background; paper for academics | README in plain language with one picture and one results table; the paper stays technical. |
| Contacting authors | Yes, from the careers email, if IDs are missing | Added to milestone 1 as a conditional step. |
| Report format | LaTeX, viewable on GitHub with figures | `paper/main.tex` compiled to `paper/paper.pdf` by CI; GitHub shows PDFs in the browser (see Repository structure). |
| PyTorch experience | None; TensorFlow only | Half-day PyTorch ramp-up before the U-Net milestone (see Milestones). |
| Code licence | MIT | MIT for code; the dataset stays CC BY 4.0 with attribution. |

## Sources

- [UCI dataset page](https://archive.ics.uci.edu/dataset/966/an+eye+on+the+vine+-+a+dataset+for+fungi+segmentation+in+microscopic+vine+wood+images)
- [Munsch et al., 2024 — source paper (URAI)](https://journals.hs-offenburg.de/index.php/urai/article/view/6) and [poster](https://events.hs-offenburg.de/event/355/contributions/122/attachments/55/268/Poster_URAI_2024.pdf)
- [Shit et al. — clDice](https://arxiv.org/abs/2003.07311)
- [Fernandez et al., 2024 — grapevine trunk disease imaging](https://doi.org/10.1038/s41598-024-55186-3)
- [Ma et al., 2024 — improved PSO for medical thresholding](https://doi.org/10.1371/journal.pone.0306283)
- [Yin, 2007 — PSO for minimum cross-entropy thresholding](https://core.ac.uk/works/100910242)
- [Tan et al., 2010 — ACO curve extraction](https://doi.org/10.1609/aaai.v24i1.7665)
- [Sapoukhina et al., 2022 — synthetic data for plant fluorescence segmentation](https://doi.org/10.3389/fpls.2022.969205)
- [Crespo-Michel et al., 2023 — grapevine fungal spore classification](https://doi.org/10.1016/j.jafr.2023.100805)
- [PyTorch 2.15 release](https://dev-discuss.pytorch.org/t/pytorch-2-15-0-general-availability/3470) · [scikit-learn 1.9](https://zenodo.org/records/20510517)
