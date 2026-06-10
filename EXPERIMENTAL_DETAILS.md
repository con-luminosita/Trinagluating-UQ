# Experimental Details

## Dataset

We evaluate on the validation split of **CoQA** (`stanfordnlp/coqa`), flattened to
one example per question–answer turn. Each example is a prompt of the form
`{story}\nQ:{question}\nA:` paired with the gold free-form answer, giving
**7,983 examples**. The first **1,000** examples are held out as a *fit set* (for
fitting aggregation weights and standardization statistics) and the remaining
**6,983** form the *evaluation set*; all reported metrics are computed on the
evaluation set only.

## Model and generation

The reported results use **Llama-3.2-1B** (Qwen2.5-3B and Llama-3.2-3B were used
during development). All generation is performed with HuggingFace Transformers.
For each prompt we draw **N i.i.d. samples** in a single batched `generate()` call
with nucleus-free temperature sampling (`temperature = 0.7`), `max_new_tokens = 16`,
left-padding, and stop strings `{"\nQ:", "\nA:", "\n"}` so that the base model
halts at the end of its answer rather than continuing into the next turn. A single
reference generation per prompt (`temperature = 0.1`) provides the answer used for
correctness labeling.

**Shared sampling.** The three uncertainty signals are all computed from the
*same* set of N samples. Consequently the cost of the aggregated estimator is N
generations per prompt — identical to that of any single signal — rather than 3N.
This removes the confound of a larger sampling budget when comparing the
aggregate against individual methods. We report N ∈ {5, 10, 15}.

## Correctness labeling

An answer is labeled **correct** if its token-level F1 against the gold answer is
≥ 0.5, using SQuAD-style normalization (lowercasing, punctuation removal, article
removal, whitespace collapse). The positive class for error detection is the
**incorrect** answer. Under Llama-3.2-1B the evaluation set contains 5,351 errors
and 1,632 correct answers (accuracy ≈ 23%).

## Uncertainty signals

Given the N samples `{y_1, …, y_N}` for a prompt x:

- **Lexical Similarity (LS).** The mean pairwise Rouge-L F-measure over all sample
  pairs, clipped to (0,1) and logit-transformed. As a *confidence* measure it is
  negated to align with the uncertainty convention (higher ⇒ more likely wrong).

- **Semantic Entropy (SE).** Samples are clustered by bidirectional entailment
  using a `cross-encoder/nli-deberta-v3-base` NLI model (two samples are merged
  iff each entails the other). The semantic entropy is computed from the
  cluster-aggregated sequence probabilities, where each sample's sequence
  log-probability is length-normalized (mean per-token log-prob); the entropy is
  normalized by `log N` and logit-transformed.

- **EigenScore.** The hidden state of the final token of `prompt + sample` at
  layer 16 is extracted for each sample, giving Z ∈ ℝ^{N×d}. EigenScore is the
  mean log-eigenvalue (log-determinant up to scale) of the regularized sample
  covariance `Σ = Z̄Z̄ᵀ/N + αI` with `α = 0.001`. Higher values indicate greater
  dispersion of internal representations across samples.

- **Perplexity (baseline).** The mean length-normalized negative log-likelihood
  of the N samples; a cheap signal requiring only the logits produced during
  generation.

## Aggregation

The three signals are oriented as uncertainty and z-standardized using fit-set
statistics (their raw scales differ by an order of magnitude). They are then
combined as a weighted sum `ẑ = Σ_i w_i s_i`. We treat the correctness label as a
latent class z and fit weights on the fit set under three schemes:

- **Bhattacharyya (primary).** Per-signal cost `q_i = (σ_{0,i}² + σ_{1,i}²) /
  (μ_{1,i} − μ_{0,i})²` — the inverse of the Bhattacharyya mean-separation term,
  with `μ_{c,i}, σ_{c,i}²` the class-conditional mean and variance of signal i —
  and `w_i ∝ 1/q_i = (μ_{1,i} − μ_{0,i})² / (σ_{0,i}² + σ_{1,i}²)`, normalized to
  sum to one. This rewards class separation rather than low variance alone and is
  invariant to each signal's scale.
- **Inverse-variance (IPW).** `w_i ∝ 1/(pooled within-class variance)`.
- **Mean.** Equal weights (ablation).

## Evaluation metrics

- **AUROC.** Area under the ROC curve for detecting incorrect answers, computed
  with the rank-based Mann–Whitney statistic with tie correction.
- **PRR (Prediction Rejection Ratio).** Examples are rejected in decreasing order
  of uncertainty; the area under the resulting retained-error curve is normalized
  between the random-rejection baseline (0) and the oracle that rejects true
  errors first (1): `PRR = (AR_rand − AR_unc)/(AR_rand − AR_oracle)`.

## Convergent-validity analysis

To quantify the redundancy among the three signals we fit a single-factor model
(`sklearn` `FactorAnalysis`) to the standardized, oriented signals and report the
**Average Variance Extracted** `AVE = (1/n)Σλ_i²` and **Composite Reliability**
`CR = (Σλ_i)² / [(Σλ_i)² + Σ(1 − λ_i²)]` from the standardized loadings λ_i, along
with the pairwise Pearson/Spearman correlation matrices.

## Main results (Llama-3.2-1B, evaluation set)

Individual signals vs. the Bhattacharyya aggregation, all from the same N shared
samples:

| N | LS | SE | EigenScore | **Bhatt-agg** |
|---|---|---|---|---|
| **AUROC** | | | | |
| 5  | 0.721 | 0.750 | 0.758 | **0.771** |
| 10 | 0.754 | 0.797 | 0.796 | **0.808** |
| 15 | 0.762 | 0.806 | 0.803 | **0.813** |
| **PRR** | | | | |
| 5  | 0.465 | 0.500 | 0.499 | **0.530** |
| 10 | 0.520 | 0.570 | 0.562 | **0.586** |
| 15 | 0.538 | 0.584 | 0.576 | **0.596** |

The aggregation improves over the best single signal at every sampling budget on
both metrics, at no additional sampling cost. Convergent-validity statistics are
stable across N (AVE ≈ 0.72, CR ≈ 0.88; standardized loadings 0.77–0.97 with SE
loading highest), indicating the three signals strongly share one latent
"uncertainty" construct — which simultaneously explains the moderate (rather than
large) magnitude of the aggregation gain.

## Implementation notes

Generation and hidden-state extraction are batched (prompt batch sized so that
`batch × N` sequences fit in memory). AUROC is implemented without external
dependencies; AVE/CR use `scikit-learn`. The perplexity baseline is produced with
vLLM (`VLLM_USE_FLASHINFER_SAMPLER=0` on the Blackwell GPU); all other generation
uses HuggingFace Transformers. Experiments ran on NVIDIA RTX PRO 6000 (Blackwell)
GPUs.
