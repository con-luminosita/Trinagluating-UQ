# Aggregating Sampling-Based Uncertainty Signals for LLM Error Detection

Three complementary sampling-based uncertainty signals are computed for an
LLM on CoQA, then **aggregated** into a single error-detection score. The central
claim: under a **shared sampling budget** (all signals drawn from the *same* set
of `N` samples, so the aggregate costs no more than a single method), a
**Bhattacharyya-weighted aggregation** beats every individual signal on both
AUROC and PRR.

## Method in one paragraph

For each question we draw `N` i.i.d. samples from the model. From that single
shared set we compute three uncertainty signals — **Lexical Similarity (LS)**,
**Semantic Entropy (SE)**, and **EigenScore** — orient them all as "higher ⇒ more
likely wrong", z-standardize them, and combine them with weights derived from how
well each signal separates correct from incorrect answers on a held-out fit set.
A separate **Perplexity** signal is available as a cheap, sampling-light baseline.
Quality is measured by error-detection AUROC and the Prediction Rejection Ratio
(PRR); convergent validity of the three signals as one latent "uncertainty"
construct is checked with AVE / CR.

## Signals (`src/uncertainty.py`)

| Signal | Definition | Orientation |
|---|---|---|
| **Lexical Similarity** | logit of the mean pairwise Rouge-L F1 across the `N` samples | confidence → **negated** |
| **Semantic Entropy** | bidirectional-NLI entailment clustering (`cross-encoder/nli-deberta-v3-base`), cluster entropy from length-normalized sequence log-probs, normalized by `log N`, logit | uncertainty (+) |
| **EigenScore** | `mean(log eigenvalues)` of the covariance of layer-16 last-token hidden states of `prompt+sample` (regularized, α=0.001) | uncertainty (+) |
| **Perplexity** | mean length-normalized NLL over the `N` samples (`src/perplexity.py`) | uncertainty (+) |

All `N` samples are generated in one batched HuggingFace `generate()` call
(temperature 0.7, `max_new_tokens=16`, stop strings `["\nQ:", "\nA:", "\n"]`,
left-padding) — see `generate_batch`. EigenScore hidden states are extracted in
one batched forward pass (`get_hidden_states`).

## Aggregation (`src/estimate_std.py`, `src/auroc.py`)

Signals are oriented and z-standardized on the fit set, then combined:

- **Bhatt** (default/final): per-signal cost `q_i = (σ0² + σ1²)/(μ1 − μ0)²`
  estimated on the fit set; weights `w_i ∝ (μ1 − μ0)²/(σ0² + σ1²)` reward class
  *separation*, not just low noise.
- **IPW** (alt): inverse within-class variance, `w_i ∝ 1/σ²_i`.
- **Mean** (ablation): equal weights.

## Repository layout

```
src/
  prepare_coqa.py   # build data/coqa_val.jsonl from stanfordnlp/coqa (validation)
  inference.py      # HF batched shared-sampling: refs (labels) + 3 signals -> pred/
  uncertainty.py    # LS / SE / EigenScore + HF generation & hidden-state helpers
  perplexity.py     # Perplexity signal (vLLM)  -> pred/perplexity_{N}.jsonl
  estimate_std.py   # within-class variance (IPW) + Bhattacharyya cost + weights
  auroc.py          # AUROC + PRR + Bhatt aggregation, single shared-sample file
  correlation.py    # Pearson/Spearman correlation matrix of the 3 signals
  ave.py            # AVE / CR convergent-validity (1-factor FactorAnalysis)
data/   coqa_val.jsonl                 # prompts + gold answers (7,983)
refs/   preds_{T}.jsonl                # reference generation + correctness label
pred/   preds_{N}.jsonl                # 3 signals from N shared samples
        perplexity_{N}.jsonl
backup_llama3b/                        # archived earlier (Llama-3.2-3B) outputs
```

## Setup

```bash
uv venv && uv pip install -r requirements.txt
export HF_TOKEN=...        # for gated Llama checkpoints
```

## Pipeline

Run from `src/` with the project venv. `--limit N` runs a quick subset.

```bash
# 1. data (once)
python prepare_coqa.py

# 2. reference generation -> correctness labels (token-F1 >= 0.5, SQuAD-normalized)
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.1 --n_sampling 1 --dataset coqa

# 3. uncertainty signals from N shared samples (e.g. N = 5, 10, 15)
python inference.py --model meta-llama/Llama-3.2-1B --temperature 0.7 --n_sampling 15 --dataset coqa

# 4. (optional) perplexity baseline
python perplexity.py --model meta-llama/Llama-3.2-1B --n_sampling 15 --dataset coqa

# 5. evaluation (first 1000 rows = fit set, rest = eval)
python auroc.py
python correlation.py --start 1000
python ave.py --start 1000
```

## Notes

- **Backups**: `inference.py` / `perplexity.py` write with `w` (overwrite). Archive
  prior outputs before re-running (earlier Llama-3.2-3B results are in
  `backup_llama3b/`).
- **vLLM on Blackwell**: `perplexity.py` uses vLLM and needs
  `VLLM_USE_FLASHINFER_SAMPLER=0` on this RTX PRO 6000 (Blackwell) box, or engine
  init crashes. `inference.py` is pure HuggingFace and is unaffected.
- **Models explored**: Qwen2.5-3B and Llama-3.2-3B during development; final
  results use **Llama-3.2-1B**.
