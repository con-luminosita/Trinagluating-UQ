# Aggregating Sampling-Based Uncertainty Signals for LLM Error Detection

This repository studies whether **combining** several sampling-based uncertainty
signals improves error detection for a language model over using any single
signal alone. The key constraint is a **shared sampling budget**: for each
question we draw one set of `N` samples and compute *all* signals from it, so the
aggregated estimator costs exactly `N` generations per prompt — the same as a
single signal, not `3N`.

We evaluate on **CoQA** with **Llama-3.2-1B** and report results at
`N ∈ {5, 10, 15}` samples per question.

## Method

For each question, draw `N` i.i.d. samples from the model and compute three
uncertainty signals — **Lexical Similarity (LS)**, **Semantic Entropy (SE)**, and
a **Hidden-State Variance** signal — from that shared set:

| Signal | Definition | Direction |
|---|---|---|
| **Lexical Similarity (LS)** | logit of the mean pairwise Rouge-L F1 across the `N` samples | confidence → negated |
| **Semantic Entropy (SE)** | bidirectional-NLI entailment clustering (`cross-encoder/nli-deberta-v3-base`), entropy of cluster probabilities from length-normalized sequence log-probs, normalized by `log N`, logit-transformed | uncertainty (+) |
| **Hidden-State Variance** | mean log-eigenvalue of the regularized covariance (α=0.001) of layer-16 last-token hidden states of `prompt + sample` — an EigenScore-style variant measuring the spread of internal representations across the `N` samples | uncertainty (+) |

Each signal is oriented so that higher means *more likely wrong*, z-standardized
using fit-set statistics, and the three are combined into a single score by a
weighted sum `ẑ = Σ_i w_i s_i`. Weights are fit on a held-out set using the
correctness label as the latent class:

- **Fisher criterion (default).** `w_i ∝ (μ1 − μ0)²/(σ0² + σ1²)` — the per-signal
  Fisher discriminant ratio (between-class separation over within-class
  variance). This rewards class *separation*, not just low noise, and is
  invariant to each signal's scale.
- **Inverse-variance (IPW).** `w_i ∝ 1/σ²_i` (pooled within-class variance).
- **Mean.** Equal weights (ablation).

Detection quality is reported as error-detection **AUROC** and the **Prediction
Rejection Ratio (PRR)**. Redundancy among the signals is checked with a
one-factor **AVE / CR** analysis and the Pearson/Spearman correlation matrix.

## Repository layout

```
src/
  prepare_coqa.py   # build data/coqa_val.jsonl from stanfordnlp/coqa (validation)
  inference.py      # batched shared-sampling: refs (labels) + 3 signals -> pred/
  uncertainty.py    # LS / SE / EigenScore + HF generation & hidden-state helpers
  estimate_std.py   # within-class variance (IPW) + Bhattacharyya cost + weights
  auroc.py          # AUROC + PRR + Fisher-criterion aggregation
  correlation.py    # Pearson/Spearman correlation matrix of the 3 signals
  ave.py            # AVE / CR convergent-validity (1-factor FactorAnalysis)
data/  coqa_val.jsonl      # prompts + gold answers (7,983 turns)
refs/  preds_{T}.jsonl     # reference generation + correctness label
pred/  preds_{N}.jsonl     # 3 signals from N shared samples
backup_llama3b/            # archived earlier outputs
```

## Setup

```bash
uv venv && uv pip install -r requirements.txt
export HF_TOKEN=...        # for gated Llama checkpoints
```

## Pipeline

Run from `src/` with the project venv. Pass `--limit N` for a quick subset.

```bash
# 1. build the dataset (once)
python prepare_coqa.py

# 2. reference generation -> correctness labels (token-F1 >= 0.5, SQuAD-normalized)
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.1 --n_sampling 1 --dataset coqa

# 3. uncertainty signals from N shared samples, for each N in {5, 10, 15}
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.7 --n_sampling 5  --dataset coqa
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.7 --n_sampling 10 --dataset coqa
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.7 --n_sampling 15 --dataset coqa

# 4. evaluation (first 1000 rows = fit set, remainder = eval set)
python auroc.py
python correlation.py --start 1000
python ave.py --start 1000
```

`auroc.py`, `correlation.py`, and `ave.py` default to `pred/preds_{5,10,15}.jsonl`
and `refs/preds_0.1.jsonl`; override with `--pred` / `--refs`.

## Results (Llama-3.2-1B, evaluation set)

Individual signals vs. the Fisher-criterion aggregation, all from the same `N`
shared samples:

| N | LS | SE | Hidden-State Var. | **Fisher-agg** |
|---|---|---|---|---|
| **AUROC** | | | | |
| 5  | 0.721 | 0.750 | 0.758 | **0.771** |
| 10 | 0.754 | 0.797 | 0.796 | **0.808** |
| 15 | 0.762 | 0.806 | 0.803 | **0.813** |
| **PRR** | | | | |
| 5  | 0.465 | 0.500 | 0.499 | **0.530** |
| 10 | 0.520 | 0.570 | 0.562 | **0.586** |
| 15 | 0.538 | 0.584 | 0.576 | **0.596** |

The aggregation beats the best single signal at every sampling budget on both
metrics, at no additional sampling cost. The gain is moderate rather than large,
consistent with the convergent-validity analysis (AVE ≈ 0.72, CR ≈ 0.88): the
three signals strongly share one latent "uncertainty" construct.

See [`EXPERIMENTAL_DETAILS.md`](EXPERIMENTAL_DETAILS.md) for the full setup
(dataset construction, correctness labeling, generation hyperparameters, and
metric definitions).

## Notes

- `inference.py` writes with `w` (overwrite). Archive prior outputs before
  re-running; earlier runs are kept in `backup_llama3b/`.
- All generation in this pipeline uses HuggingFace Transformers.
</content>
</invoke>
