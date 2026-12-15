"""Metrics shared by every experiment.

Two conventions for LLM outputs that could not be parsed (label UNKNOWN/ERROR):

* ``strict``  - unparsed rows count as wrong; denominator is the full test set.
                This is the headline number used in the README.
* ``parsed``  - unparsed rows are dropped; this is what the original notebooks
                printed, and why some tables showed e.g. 70.75% vs 70.41%.

We report balanced accuracy instead of "AUC-ROC" for hard labels: for a binary
classifier that outputs only 0/1, ROC-AUC equals balanced accuracy, and calling
it AUC invites comparison with the probabilistic AUC of RF/XGBoost.
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

LABELS = ["college", "not_college"]


def wilson_ci(correct: int, n: int, z: float = 1.96) -> tuple:
    """95% Wilson score interval for an accuracy of ``correct / n``."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = correct / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def evaluate_predictions(y_true, y_pred) -> dict:
    """Score string labels (``college`` / ``not_college`` / anything else = unparsed)."""
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    n = len(y_true)
    parsed = np.isin(y_pred, LABELS)
    correct = int((y_true == y_pred).sum())
    lo, hi = wilson_ci(correct, n)
    # For strict F1 / balanced accuracy, an unparsed answer is a wrong answer.
    strict_pred = np.where(parsed, y_pred, "UNPARSED")
    return {
        "n": n,
        "unparsed": int((~parsed).sum()),
        "accuracy": correct / n,
        "acc_ci_low": lo,
        "acc_ci_high": hi,
        "macro_f1": f1_score(y_true, strict_pred, labels=LABELS, average="macro"),
        "balanced_accuracy": float(np.mean([
            (strict_pred[y_true == c] == c).mean() for c in LABELS
        ])),
        "accuracy_parsed_only": accuracy_score(y_true[parsed], y_pred[parsed]) if parsed.any() else float("nan"),
        "balanced_accuracy_parsed_only": balanced_accuracy_score(y_true[parsed], y_pred[parsed]) if parsed.any() else float("nan"),
    }


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: are models A and B wrong on different numbers of rows?

    Only rows where exactly one model is right carry information. Returns the
    two discordant counts and a two-sided p-value.
    """
    y_true = np.asarray(y_true, dtype=object)
    a_right = np.asarray(pred_a, dtype=object) == y_true
    b_right = np.asarray(pred_b, dtype=object) == y_true
    a_only = int((a_right & ~b_right).sum())
    b_only = int((~a_right & b_right).sum())
    k = a_only + b_only
    p = binomtest(a_only, k, 0.5).pvalue if k else 1.0
    return {"a_only_right": a_only, "b_only_right": b_only, "p_value": p}
