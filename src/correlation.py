"""Correlation matrix of the three uncertainty signals.

Loads a pred jsonl, orients each signal to the uncertainty direction (higher =>
more likely error, same convention as auroc.py), and prints the Pearson and
Spearman correlation matrices among Lexical Similarity / Semantic Entropy /
EigenScore.

High correlation => the signals are redundant (aggregating them gains little);
low or negative correlation => they are complementary, so the Fisher-criterion
aggregation has more to exploit. Spearman is the rank-based counterpart and is
the more relevant one for AUROC.

Usage:
    python3 correlation.py
    python3 correlation.py --pred ../pred/preds_36.jsonl ../pred/preds_72.jsonl
    python3 correlation.py --start 1000   # exclude the fit rows
"""
import argparse
import numpy as np
from scipy.stats import spearmanr

from auroc import METRICS, load_metrics, orient

SHORT = {"Lexical Similarity": "LS", "Semantic Entropy": "SE", "EigenScore": "Eigen"}
DEFAULT_PREDS = [
    "../pred/preds_5.jsonl",
    "../pred/preds_10.jsonl",
    "../pred/preds_15.jsonl",
]


def corr_matrix(signals: dict, method: str) -> np.ndarray:
    """3x3 correlation matrix among the oriented signals (column order = METRICS)."""
    M = np.stack([signals[m] for m in METRICS], axis=1)  # (N, 3)
    if method == "pearson":
        return np.corrcoef(M, rowvar=False)
    if method == "spearman":
        rho, _ = spearmanr(M)
        return np.atleast_2d(rho)
    raise ValueError(method)


def print_matrix(C: np.ndarray, title: str) -> None:
    labels = [SHORT[m] for m in METRICS]
    print(title)
    print("        " + "  ".join(f"{l:>7}" for l in labels))
    for i, l in enumerate(labels):
        print(f"{l:>7} " + "  ".join(f"{C[i, j]:>7.3f}" for j in range(len(labels))))
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", nargs="+", default=DEFAULT_PREDS,
                        help="pred jsonl file(s) to correlate (default: preds_36/54/72)")
    parser.add_argument("--start", type=int, default=0,
                        help="drop the first `start` rows before correlating (default 0)")
    args = parser.parse_args()

    for path in args.pred:
        oriented = orient(load_metrics(path))
        signals = {m: v[args.start:] for m, v in oriented.items()}
        n = len(next(iter(signals.values())))
        print(f"=== {path}  (n = {n}, oriented as uncertainty) ===")
        print_matrix(corr_matrix(signals, "pearson"), "Pearson")
        print_matrix(corr_matrix(signals, "spearman"), "Spearman")


if __name__ == "__main__":
    main()
