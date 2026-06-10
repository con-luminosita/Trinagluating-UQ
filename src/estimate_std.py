import numpy as np
from typing import Dict

EPS = 1e-8


def estimate_sigma2(
        signals: Dict[str, np.ndarray],
        labels: np.ndarray,
        eps: float = EPS,
) -> Dict[str, float]:
    """
    Estimate σ²_i as the pooled within-class variance for each signal, treating
    the correctness label as the latent class z (1 = incorrect / positive class).

    A signal that separates the two classes well has small within-class spread
    relative to its between-class shift, so 1/σ²_i is a natural precision weight.
    """
    labels = np.asarray(labels).astype(bool)
    n = len(labels)
    n1 = int(labels.sum())
    n0 = n - n1
    w0, w1 = n0 / n, n1 / n

    sigma2 = {}
    for name, s in signals.items():
        s = np.asarray(s, dtype=float)
        var0 = np.var(s[~labels], ddof=1) if n0 > 1 else 0.0
        var1 = np.var(s[labels], ddof=1) if n1 > 1 else 0.0
        pooled = w0 * var0 + w1 * var1
        sigma2[name] = max(pooled, eps)

    return sigma2


def fisher_criterion(
        signals: Dict[str, np.ndarray],
        labels: np.ndarray,
        eps: float = EPS,
) -> Dict[str, float]:
    """
    Per-signal "cost" q_i = (σ0² + σ1²) / (μ1 − μ0)², the inverse of the
    per-signal Fisher discriminant ratio F_i ∝ (μ1 − μ0)² / (σ0² + σ1²)
    (between-class separation over within-class variance).

    Feeding this into `compute_weights` (which inverts) yields a weight
    w_i ∝ (μ1 − μ0)² / (σ0² + σ1²): signals whose two classes are well separated
    relative to their within-class spread get more weight. Unlike pure inverse
    variance, this rewards class *separation*, not just low noise, and the ratio
    is invariant to the signal's scale/shift (so standardization is irrelevant).
    """
    labels = np.asarray(labels).astype(bool)
    cost = {}
    for name, s in signals.items():
        s = np.asarray(s, dtype=float)
        s0, s1 = s[~labels], s[labels]
        var0 = np.var(s0, ddof=1) if len(s0) > 1 else 0.0
        var1 = np.var(s1, ddof=1) if len(s1) > 1 else 0.0
        gap2 = (s1.mean() - s0.mean()) ** 2 if len(s0) and len(s1) else 0.0
        cost[name] = max((var0 + var1) / (gap2 + eps), eps)
    return cost


def compute_weights(sigma2: Dict[str, float]) -> Dict[str, float]:
    """
    Convert σ²_i → normalized precision weights w_i = σ⁻²_i / Σ_j σ⁻²_j.
    """
    precisions = {k: 1.0 / v for k, v in sigma2.items()}
    total = sum(precisions.values())
    return {k: p / total for k, p in precisions.items()}


def aggregate(
    signals: Dict[str, np.ndarray],
    weights: Dict[str, float],
) -> np.ndarray:
    """
    Compute z_hat = Σ_i w_i * s_i  (precision-weighted aggregation).
    """
    keys = list(weights.keys())
    W = np.array([weights[k] for k in keys])              # (K,)
    S = np.stack([np.asarray(signals[k], dtype=float) for k in keys], axis=1)  # (N, K)
    return S @ W


def fit_ipw(
        signals: Dict[str, np.ndarray],
        labels: np.ndarray,
        eps: float = EPS,
) -> Dict[str, float]:
    """
    Fit IPW precision weights from a labelled set. Returns the weight dict so the
    caller can apply it to a held-out set via `aggregate`.
    """
    sigma2 = estimate_sigma2(signals, labels, eps=eps)
    return compute_weights(sigma2)
