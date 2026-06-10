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
uncertainty signals from that shared set:

| Signal | Definition | Direction |
|---|---|---|
| **Lexical Similarity (LS)** | logit of the mean pairwise Rouge-L F1 across the `N` samples | confidence → negated |
| **Semantic Entropy (SE)** | bidirectional-NLI entailment clustering (`cross-encoder/nli-deberta-v3-base`), entropy of cluster probabilities from length-normalized sequence log-probs, normalized by `log N`, logit-transformed | uncertainty (+) |
| **Hidden-State Variance** | mean log-eigenvalue of the regularized covariance (α=0.001) of layer-16 last-token hidden states of `prompt + sample` — an EigenScore-style variant measuring the spread of internal representations across the `N` samples | uncertainty (+) |

Each signal is oriented so that higher means *more likely wrong*, z-standardized
on a held-out fit set, and combined into a single score `ẑ = Σ_i w_i s_i` with
**Fisher-criterion** weights `w_i ∝ (μ1 − μ0)²/(σ0² + σ1²)` — the per-signal
Fisher discriminant ratio (between-class separation over within-class variance),
fit using the correctness label as the latent class.

## Repository layout

```
src/
  prepare_coqa.py   # build data/coqa_val.jsonl from stanfordnlp/coqa (validation)
  inference.py      # batched shared-sampling: refs (labels) + 3 signals -> pred/
  uncertainty.py    # signal definitions + HF generation & hidden-state helpers
  estimate_std.py   # Fisher-criterion cost + weight normalization
  auroc.py          # AUROC + PRR + Fisher-criterion aggregation
  correlation.py    # Pearson/Spearman correlation matrix of the 3 signals
  ave.py            # AVE / CR convergent-validity (1-factor FactorAnalysis)
data/  coqa_val.jsonl      # prompts + gold answers (7,983 turns)
refs/  preds_{T}.jsonl     # reference generation + correctness label
pred/  preds_{N}.jsonl     # 3 signals from N shared samples
```

## Setup

```bash
uv venv && uv pip install -r requirements.txt
export HF_TOKEN=...        # for gated Llama checkpoints
```

## Generating the data

Run from `src/` with the project venv. This produces the `refs/` and `pred/`
files the evaluation scripts read; the repository already ships them for
`N ∈ {5, 10, 15}`, so this step is only needed to regenerate or change `N`.

```bash
python prepare_coqa.py                                                                    # build data/coqa_val.jsonl (once)
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.1 --n_sampling 1  --dataset coqa   # refs -> correctness labels
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.7 --n_sampling 5  --dataset coqa   # 3 signals, N=5
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.7 --n_sampling 10 --dataset coqa   # N=10
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.7 --n_sampling 15 --dataset coqa   # N=15
```

## Evaluation

The three evaluation scripts are the main entry points. Each defaults to
`pred/preds_{5,10,15}.jsonl` and `refs/preds_0.1.jsonl`, and reserves the first
`--start` rows (default 1000) as the fit set, reporting on the rest. Run them
from `src/`.

### `auroc.py` — detection performance

Reports error-detection **AUROC** and **PRR** for each signal and for the
Fisher-criterion aggregation, at every sampling count, plus the fitted weights.

```bash
python auroc.py                                              # defaults (N = 5, 10, 15)
python auroc.py --start 1000 --refs ../refs/preds_0.1.jsonl \
    --pred 5:../pred/preds_5.jsonl 10:../pred/preds_10.jsonl # custom files; --pred is N:PATH
```

### `correlation.py` — redundancy between signals

Prints the Pearson and Spearman correlation matrices among the three signals
(oriented as uncertainty). High correlation ⇒ the signals are redundant and
aggregation gains little; low/negative ⇒ they are complementary.

```bash
python correlation.py --start 1000                  # exclude the fit rows
python correlation.py --pred ../pred/preds_15.jsonl # a single file
```

### `ave.py` — convergent validity

Fits a one-factor model to the standardized signals and reports **AVE** and
**CR** (with the standardized loadings), quantifying how strongly the three
signals share one latent "uncertainty" construct.

```bash
python ave.py --start 1000
python ave.py --pred ../pred/preds_15.jsonl
```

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

## Notes

- `inference.py` writes with `w` (overwrite); archive prior outputs before
  regenerating.
- All generation uses HuggingFace Transformers.
- In the on-disk `pred/` files the Hidden-State Variance signal is stored under
  the key `EigenScore`.
</content>
