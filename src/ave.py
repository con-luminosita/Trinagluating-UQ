"""Average Variance Extracted (AVE) for the three uncertainty signals.

Treats the three signals (Lexical Similarity / Semantic Entropy / EigenScore) as
indicators of one latent construct ("uncertainty") and reports the convergent-
validity statistics from SEM/CFA:

    AVE = (1/n) * sum_i lambda_i^2          # avg squared standardized loading
    CR  = (sum_i lambda_i)^2 / [ (sum_i lambda_i)^2 + sum_i (1 - lambda_i^2) ]

where lambda_i are the standardized loadings of a one-factor model (fit with
sklearn FactorAnalysis on the z-scored, uncertainty-oriented signals).

Thresholds: AVE >= 0.50 (construct explains >=50% of indicator variance),
CR >= 0.70 (composite reliability). sqrt(AVE) is the quantity compared against
inter-construct correlations in the Fornell-Larcker discriminant-validity check.

Note: in this project a HIGH AVE also means the signals are largely redundant
(they share one strong common factor), which bounds how much aggregating them
can help -- the flip side of convergent validity. See correlation.py.

Usage:
    python3 ave.py
    python3 ave.py --pred ../pred/preds_15.jsonl --start 1000
"""
import argparse
import numpy as np
from sklearn.decomposition import FactorAnalysis

from auroc import METRICS, load_metrics, orient

SHORT = {"Lexical Similarity": "LS", "Semantic Entropy": "SE", "EigenScore": "Eigen"}
DEFAULT_PREDS = [
    "../pred/preds_5.jsonl",
    "../pred/preds_10.jsonl",
    "../pred/preds_15.jsonl",
]


def standardized_loadings(signals: dict) -> np.ndarray:
    """One-factor standardized loadings for the oriented signals (column order =
    METRICS). Sign is fixed so the common factor loads positively."""
    X = np.stack([signals[m] for m in METRICS], axis=1)        # (N, 3)
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)                   # z-score
    fa = FactorAnalysis(n_components=1, random_state=0).fit(X)
    load = fa.components_[0]                                    # (3,) standardized
    if load.sum() < 0:                                         # resolve sign ambiguity
        load = -load
    return load


def ave_cr(load: np.ndarray):
    ave = float(np.mean(load ** 2))
    s = float(load.sum())
    err = float(np.sum(1.0 - load ** 2))
    cr = s ** 2 / (s ** 2 + err)
    return ave, cr


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", nargs="+", default=DEFAULT_PREDS,
                        help="pred jsonl file(s) (default: preds_5/10/15)")
    parser.add_argument("--start", type=int, default=0,
                        help="drop the first `start` rows before fitting (default 0)")
    args = parser.parse_args()

    for path in args.pred:
        oriented = orient(load_metrics(path))
        signals = {m: v[args.start:] for m, v in oriented.items()}
        n = len(next(iter(signals.values())))
        load = standardized_loadings(signals)
        ave, cr = ave_cr(load)

        print(f"=== {path}  (n = {n}, oriented as uncertainty) ===")
        print("  standardized loadings: " +
              ", ".join(f"{SHORT[m]}={load[i]:.3f}" for i, m in enumerate(METRICS)))
        print(f"  AVE      = {ave:.3f}   ({'OK >=0.50' if ave >= 0.50 else 'LOW <0.50'})")
        print(f"  sqrt(AVE)= {np.sqrt(ave):.3f}")
        print(f"  CR       = {cr:.3f}   ({'OK >=0.70' if cr >= 0.70 else 'LOW <0.70'})")
        print()


if __name__ == "__main__":
    main()
