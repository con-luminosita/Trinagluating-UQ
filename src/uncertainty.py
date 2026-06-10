from sentence_transformers import CrossEncoder
from rouge_score import rouge_scorer
import scipy
import numpy as np
_model = CrossEncoder("cross-encoder/nli-deberta-v3-base")

def compute_LS(preds: list[str]) -> float:
    # Rouge-L Lexical Similarity, logit-normalized.
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    n = len(preds)
    scores = []
    for i in range(n):
        for j in range(i + 1, n):
            r = scorer.score(preds[i], preds[j])["rougeL"].fmeasure
            scores.append(r)
    mean_sim = np.mean(scores)  # [0, 1]
    mean_sim = np.clip(mean_sim, 1e-6, 1 - 1e-6)
    return float(np.log(mean_sim / (1 - mean_sim)))  # logit


def compute_SE(preds: list[str], seq_logprobs: list[float]) -> float:
    n = len(preds)
    
    pairs = []
    pair_indices = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            pairs.append((preds[i], preds[j]))
            pair_indices.append((i, j))
    
    scores = _model.predict(pairs)  # (N*(N-1), 3)
    
    entailed = np.zeros((n, n), dtype=bool)
    for k, (i, j) in enumerate(pair_indices):
        entailed[i, j] = (scores[k].argmax() == 1)
    
    bidir = entailed & entailed.T
    
    cluster_ids = list(range(n))
    def find(x):
        while cluster_ids[x] != x:
            cluster_ids[x] = cluster_ids[cluster_ids[x]]
            x = cluster_ids[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            cluster_ids[rx] = ry

    for i in range(n):
        for j in range(i + 1, n):
            if bidir[i, j]:
                union(i, j)
    
    clusters = {}
    for idx in range(n):
        root = find(idx)
        clusters.setdefault(root, []).append(idx)
    
    log_probs = np.array(seq_logprobs)
    total_log = scipy.special.logsumexp(log_probs)
    entropy = 0.0
    for indices in clusters.values():
        log_pc = scipy.special.logsumexp(log_probs[list(indices)]) - total_log
        entropy -= np.exp(log_pc) * log_pc

    # Normalize by log(n) where n is the (fixed) sample count, NOT
    # log(num_clusters): a constant denominator keeps the value in [0, 1] for
    # the logit transform while preserving the cluster-count signal (raw entropy
    # ordering). Higher => more semantic uncertainty.
    max_entropy = np.log(n) if n > 1 else 1.0
    norm_entropy = np.clip(entropy / max_entropy, 1e-6, 1 - 1e-6)
    return float(np.log(norm_entropy / (1 - norm_entropy)))

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import numpy as np

_hf_model = None
_tokenizer = None

# Stop generations at the end of the answer (base model would otherwise run on
# into the next Q:/A: turn). Same convention as the old vLLM path.
_STOP = ["\nQ:", "\nA:", "\n"]


def load_hf_model(model_path: str):
    global _hf_model, _tokenizer
    _tokenizer = AutoTokenizer.from_pretrained(model_path)
    if _tokenizer.pad_token_id is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    _hf_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="cuda",
    )
    _hf_model.eval()


def _truncate(text: str) -> str:
    """Cut a decoded sample at the first stop marker."""
    for st in _STOP:
        i = text.find(st)
        if i != -1:
            text = text[:i]
    return text


def generate_batch(prompts: list, n: int, max_new_tokens: int = 16,
                   temperature: float = 0.7):
    """Draw `n` i.i.d. samples for EACH prompt in one batched HF generate() call.

    Returns a list (one entry per prompt) of (texts, seq_logprobs), where
    seq_logprobs is the length-normalized mean per-token log-prob of each sample.
    All three uncertainty signals are computed from this one shared sample set,
    so the cost is n generations per prompt (not 3n). Batching across prompts is
    the main speed-up over per-prompt generation."""
    _tokenizer.padding_side = "left"  # causal LM generation needs left padding
    enc = _tokenizer(prompts, return_tensors="pt", padding=True).to(_hf_model.device)
    plen = enc.input_ids.shape[1]
    with torch.no_grad():
        out = _hf_model.generate(
            **enc,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            max_new_tokens=max_new_tokens,
            num_return_sequences=n,
            return_dict_in_generate=True,
            output_scores=True,
            stop_strings=_STOP,
            tokenizer=_tokenizer,
            pad_token_id=_tokenizer.pad_token_id,
        )
    gen = out.sequences[:, plen:]  # (B*n, T) generated tokens only
    trans = _hf_model.compute_transition_scores(
        out.sequences, out.scores, normalize_logits=True)  # (B*n, T)

    results = []
    for b in range(len(prompts)):
        texts, logprobs = [], []
        for s in range(n):
            i = b * n + s  # HF orders sequences as [prompt0 x n, prompt1 x n, ...]
            ts = trans[i]
            finite = torch.isfinite(ts)
            L = int(finite.sum().item())  # real (non-pad) generated length
            texts.append(_truncate(_tokenizer.decode(gen[i, :max(L, 1)],
                                                     skip_special_tokens=True)).strip())
            logprobs.append(float(ts[finite].mean().item()) if L > 0 else 0.0)
        results.append((texts, logprobs))
    return results


def get_hidden_states(texts: list, layer: int = 16) -> np.ndarray:
    """Batched layer-`layer` last-(real)-token hidden states for a list of texts.
    One forward pass instead of one-per-text. Returns (len(texts), d)."""
    _tokenizer.padding_side = "right"
    enc = _tokenizer(texts, return_tensors="pt", padding=True).to(_hf_model.device)
    with torch.no_grad():
        out = _hf_model(**enc, output_hidden_states=True)
    h = out.hidden_states[layer]                       # (B, T, d)
    last = enc.attention_mask.sum(1) - 1               # (B,) last non-pad index
    idx = last.view(-1, 1, 1).expand(-1, 1, h.shape[-1])
    return h.gather(1, idx).squeeze(1).float().cpu().numpy()  # (B, d)


def eigenscore_from_hidden(Z: np.ndarray, alpha: float = 0.001) -> float:
    """EigenScore from precomputed hidden states Z (K, d)."""
    K = Z.shape[0]
    if K <= 1:
        return 0.0
    Zc = Z - Z.mean(axis=0, keepdims=True)
    Sigma = (Zc @ Zc.T) / K + alpha * np.eye(K)
    eigvals = np.maximum(np.linalg.eigvalsh(Sigma), 1e-10)
    return float(np.sum(np.log(eigvals)) / K)

def get_hidden_state(text: str) -> np.ndarray:
    """last layer, last token position pooling"""
    inputs = _tokenizer(text, return_tensors="pt").to(_hf_model.device)
    with torch.no_grad():
        out = _hf_model(**inputs, output_hidden_states=True)
    return out.hidden_states[16][0, -1, :].float().cpu().numpy()

def compute_eigenscore(prompts: list[str], texts: list[str], alpha=0.001, batch_size: int = 32) -> float:
    K = len(texts)
    if K <= 1:
        return 0.0
    
    Z = np.array([get_hidden_state(p + t) for p, t in zip(prompts, texts)]) # (K, d)
    Z_centered = Z - Z.mean(axis=0, keepdims=True)
    
    Sigma = (Z_centered @ Z_centered.T) / K
    Sigma += alpha * np.eye(K)

    eigvals = np.linalg.eigvalsh(Sigma)
    eigvals = np.maximum(eigvals, 1e-10)

    return float(np.sum(np.log(eigvals)) / K)
