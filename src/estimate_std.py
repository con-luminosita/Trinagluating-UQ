import numpy as np
from typing import Dict

EPS = 1e-8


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


def compute_weights(cost: Dict[str, float]) -> Dict[str, float]:
    """
    Convert per-signal costs q_i → normalized weights w_i = q⁻¹_i / Σ_j q⁻¹_j.
    """
    precisions = {k: 1.0 / v for k, v in cost.items()}
    total = sum(precisions.values())
    return {k: p / total for k, p in precisions.items()}


def aggregate(
    signals: Dict[str, np.ndarray],
    weights: Dict[str, float],
) -> np.ndarray:
    """
    Compute z_hat = Σ_i w_i * s_i  (weighted aggregation).
    """
    keys = list(weights.keys())
    W = np.array([weights[k] for k in keys])              # (K,)
    S = np.stack([np.asarray(signals[k], dtype=float) for k in keys], axis=1)  # (N, K)
    return S @ W
