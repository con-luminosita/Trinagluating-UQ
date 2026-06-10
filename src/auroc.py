"""Compute error-detection AUROC and PRR for uncertainty metrics on CoQA.

Reads per-example uncertainty values from pred jsonl files (each line:
{"Lexical Similarity": ..., "Semantic Entropy": ..., "EigenScore": ...}) and
correctness labels from a refs jsonl file (each line has a "correct" bool), then
reports both AUROC and PRR (Prediction Rejection Ratio) per metric per sampling
count, plus a Fisher-criterion-weighted aggregation of the three signals:

  * Fisher - per-signal cost q_i = (sigma0^2 + sigma1^2) / (mu1 - mu0)^2 (the
             inverse of the per-signal Fisher discriminant ratio) is estimated
             on the held-out fit set (first `--start` rows), treating the
             correctness label as the latent class z; weights
             w_i ∝ (mu1-mu0)^2/(sigma0^2+sigma1^2) reward class separation, not
             just low noise. See estimate_std.py.

Positive class = INCORRECT answer (error detection). Each metric is oriented as
an uncertainty score (higher => more likely wrong). Lexical Similarity is a
confidence measure (higher similarity => more confident), so it is negated.
Before aggregating, oriented signals are z-score standardized with fit-set
statistics so the disparate raw scales (LS ~[-1,1], SE ~[-13,1]) don't dominate.

AUROC is computed with the rank-based Mann-Whitney formula (with tie handling),
so no sklearn dependency is required.

The first `--start` rows (default 1000) are reserved for fitting the Fisher-criterion
weights and standardization stats; AUROC is reported on the remaining held-out rows.

Each row is one sampling count n: the three signals (single-method baselines) and
their Fisher-criterion aggregation are all computed from the SAME n shared samples,
so the aggregation costs no extra sampling over a single method.

Usage:
    python3 auroc.py
    python3 auroc.py --start 1000 --refs ../refs/preds_0.1.jsonl \
        --pred 5:../pred/preds_5.jsonl 10:../pred/preds_10.jsonl
"""
import argparse
import json
import numpy as np

from estimate_std import fisher_criterion, compute_weights, aggregate

METRICS = ["Lexical Similarity", "Semantic Entropy", "EigenScore"]
# Orientation as uncertainty (higher => more likely error).
# LS is a confidence (higher similarity => more confident) => negate.
SIGN = {"Lexical Similarity": -1.0, "Semantic Entropy": 1.0, "EigenScore": 1.0}

# {n_sampling: pred file}. With shared sampling, all three signals are computed
# from the SAME n_sampling samples, so the single-method baselines and the
# aggregations come from one file -- there is no separate budget pairing.
DEFAULT_PREDS = {
    5: "../pred/preds_5.jsonl",
    10: "../pred/preds_10.jsonl",
    15: "../pred/preds_15.jsonl",
}
DEFAULT_REFS = "../refs/preds_0.1.jsonl"
EPS = 1e-8


def auroc(score: np.ndarray, y_true: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U) with average ranks for ties."""
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0  # ranks 1..n
        i = j + 1
    yt = y_true[order]
    n_pos = yt.sum()
    n_neg = len(yt) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (ranks[yt].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def prr(score: np.ndarray, y_true: np.ndarray) -> float:
    """Prediction Rejection Ratio.

    Reject examples from most to least uncertain; track the mean error over the
    retained set. PRR normalizes the area under that rejection curve between the
    random baseline (0) and the oracle that rejects true errors first (1):
        PRR = (AR_random - AR_uncertainty) / (AR_random - AR_oracle)
    Higher is better; 1 == oracle ordering, 0 == no better than random.
    """
    e = np.asarray(y_true, dtype=float)
    n = len(e)
    p = e.mean()
    if p == 0 or p == 1:
        return float("nan")

    def area(order):
        ee = e[order]                              # rejected first .. last
        retained = np.cumsum(ee[::-1])[::-1] / np.arange(n, 0, -1)  # mean err of kept set
        return retained.mean()

    ar_unc = area(np.argsort(-score, kind="mergesort"))   # by uncertainty (desc)
    ar_orc = area(np.argsort(-e, kind="mergesort"))        # oracle: true errors first
    ar_rnd = p                                             # random ordering => flat at base rate
    denom = ar_rnd - ar_orc
    return float("nan") if denom == 0 else (ar_rnd - ar_unc) / denom


def load_labels(refs_path: str) -> np.ndarray:
    """Returns boolean array, True == answer is INCORRECT (positive class)."""
    labels = []
    with open(refs_path) as f:
        for line in f:
            labels.append(not json.loads(line)["correct"])
    return np.array(labels, dtype=bool)


def load_metrics(pred_path: str) -> dict:
    cols = {m: [] for m in METRICS}
    with open(pred_path) as f:
        for line in f:
            d = json.loads(line)
            for m in METRICS:
                cols[m].append(d[m])
    return {m: np.asarray(v, dtype=float) for m, v in cols.items()}


def orient(cols: dict) -> dict:
    """Flip each signal to the uncertainty direction (higher => more error)."""
    return {m: SIGN[m] * cols[m] for m in METRICS}


def standardize(signals: dict, fit_idx: slice) -> dict:
    """z-score each signal using statistics from the fit slice only."""
    out = {}
    for m, s in signals.items():
        mu = s[fit_idx].mean()
        sd = s[fit_idx].std() + EPS
        out[m] = (s - mu) / sd
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refs", default=DEFAULT_REFS, help="refs jsonl with 'correct' labels")
    parser.add_argument("--pred", nargs="+", default=None,
                        help="entries of the form N:PATH (e.g. 5:../pred/preds_5.jsonl)")
    parser.add_argument("--start", type=int, default=1000,
                        help="evaluate on examples [start:]; the first `start` rows are "
                             "reserved for parameter fitting (default 1000)")
    args = parser.parse_args()

    if args.pred:
        preds = {}
        for item in args.pred:
            n, path = item.split(":", 1)
            preds[int(n)] = path
    else:
        preds = DEFAULT_PREDS

    y_full = load_labels(args.refs)
    fit = slice(0, args.start)        # held-out set for fitting weights / scaling
    ev = slice(args.start, None)      # evaluation set
    y_fit = y_full[fit]
    y = y_full[ev]

    def load_checked(path):
        cols = load_metrics(path)
        if len(cols[METRICS[0]]) != len(y_full):
            raise ValueError(f"row mismatch: {path} has {len(cols[METRICS[0]])} rows, refs has {len(y_full)}")
        return cols

    columns = METRICS + ["Fisher-agg"]

    # Build the eval-set score for every method at every sampling count once.
    results = {}   # n -> {column: eval-set score array}
    weights = {}   # n -> Fisher-criterion weight dict
    for n in sorted(preds):
        # All signals come from the SAME shared-sample file -> oriented as
        # uncertainty. Individual columns are the single-method baselines.
        oriented = orient(load_checked(preds[n]))

        # standardize for aggregate stability (comparable scales in the sum).
        z = standardize(oriented, fit)

        # Fisher-criterion weighting: cost q_i = (σ0²+σ1²)/(μ1−μ0)² on the fit
        # set; compute_weights inverts -> w_i ∝ (μ1−μ0)²/(σ0²+σ1²). (scale-invariant)
        cost = fisher_criterion({m: z[m][fit] for m in METRICS}, y_fit)
        weights[n] = compute_weights(cost)

        scores = {m: oriented[m] for m in METRICS}
        scores["Fisher-agg"] = aggregate(z, weights[n])
        results[n] = {c: scores[c][ev] for c in columns}

    print("Error detection: positive class = incorrect answer")
    print("3 signals + their Fisher-criterion aggregation, all from the SAME n shared samples")
    print(f"fit on examples [:{args.start}]  |  eval on examples [{args.start}:]")
    print(f"n_fit = {len(y_fit)}  n_eval = {len(y)}  | "
          f"errors = {int(y.sum())}  correct = {int((~y).sum())}")

    def report(metric_fn, title):
        header = f"{'sampling':>8} | " + " | ".join(f"{c:>18}" for c in columns)
        print(f"\n{title}")
        print(header)
        print("-" * len(header))
        for n in sorted(preds):
            row = [f"{metric_fn(results[n][c], y):>18.4f}" for c in columns]
            print(f"{n:>8} | " + " | ".join(row))

    report(auroc, "AUROC (higher = better)")
    report(prr, "PRR  (higher = better; 1 = oracle, 0 = random)")

    print("\nFisher-criterion weights (fit set):")
    for n in sorted(preds):
        w_str = ", ".join(f"{m.split()[0]}={weights[n][m]:.3f}" for m in METRICS)
        print(f"{n:>8} |   {w_str}")


if __name__ == "__main__":
    main()
