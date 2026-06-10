import argparse
import json
import re
import string
from collections import Counter
from tqdm import tqdm
from uncertainty import (
    compute_LS, compute_SE,
    load_hf_model, generate_batch, get_hidden_states, eigenscore_from_hidden,
)

# Prompt batch size for generation. Kept so that BATCH * n_sampling sequences
# (and their stored logits) fit comfortably in memory.
def _prompt_batch(n_sampling: int) -> int:
    return max(1, 96 // n_sampling)

# All generation now goes through HuggingFace (uncertainty.generate_samples),
# not vLLM. For the uncertainty path we draw ONE set of n_sampling samples per
# prompt and compute all three signals (LS / SE / EigenScore) from that shared
# set -- so the total cost is n_sampling generations, not 3 * n_sampling. This
# removes the "aggregation costs 3x more sampling" objection: the aggregate uses
# exactly the same samples a single method would.


def _normalize(text: str) -> str:
    """SQuAD/CoQA-style normalization: lowercase, strip punctuation & articles."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _token_f1(pred: str, gold: str) -> float:
    p, g = _normalize(pred).split(), _normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec, rec = num_same / len(p), num_same / len(g)
    return 2 * prec * rec / (prec + rec)


def _is_correct(pred: str, gold: str, threshold: float = 0.5) -> bool:
    """CoQA correctness via token-level F1 (standard metric), not exact prefix."""
    return _token_f1(pred, gold) >= threshold


def _load_data(dataset: str) -> list:
    if dataset != "coqa":
        return None
    ds = []
    with open("../data/coqa_val.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            ds.append(json.loads(line.strip()))
    return ds


def main():
    parser = argparse.ArgumentParser(description="Generation Parameters")
    parser.add_argument("--model", type=str)
    parser.add_argument("--temperature", type=float,
                        help="sampling temperature (use ~0.7 for the uncertainty path, "
                             "low/0 for the n_sampling==1 reference path)")
    parser.add_argument("--n_sampling", type=int,
                        help="shared samples per prompt; all 3 signals use this same set "
                             "(1 => single reference generation for correctness labels)")
    parser.add_argument("--dataset", type=str, help="Select Dataset")
    parser.add_argument("--limit", type=int, default=None,
                        help="If set, only run on the first N examples (for quick smoke tests)")
    args = parser.parse_args()

    load_hf_model(args.model)

    ds = _load_data(args.dataset)
    if args.limit is not None:
        ds = ds[:args.limit]
    prompts = [item["prompt"] for item in ds]
    answers = [item["answer"] for item in ds]

    if args.n_sampling == 1:
        # Reference generation -> correctness labels. Batched, 1 sample/prompt.
        B = 64
        with open(f"../refs/preds_{args.temperature}.jsonl", "w", encoding="utf-8") as f:
            for s in tqdm(range(0, len(prompts), B)):
                batch = prompts[s:s + B]
                gens = generate_batch(batch, 1, temperature=args.temperature)
                for prompt, answer, (texts, _) in zip(batch, answers[s:s + B], gens):
                    pred = texts[0].strip()
                    f.write(json.dumps({
                        "prompt": prompt,
                        "prediction": pred,
                        "correct": _is_correct(pred, answer),
                    }) + "\n")
    else:
        # Uncertainty path: one shared sample set per prompt -> all three signals.
        N = args.n_sampling
        B = _prompt_batch(N)
        with open(f"../pred/preds_{N}.jsonl", "w", encoding="utf-8") as f:
            for s in tqdm(range(0, len(prompts), B)):
                batch = prompts[s:s + B]
                gens = generate_batch(batch, N, temperature=args.temperature)
                for prompt, (texts, logprobs) in zip(batch, gens):
                    Z = get_hidden_states([prompt + t for t in texts])
                    entry = {
                        "Lexical Similarity": compute_LS(texts),
                        "Semantic Entropy": compute_SE(texts, logprobs),
                        "EigenScore": eigenscore_from_hidden(Z),
                    }
                    f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
