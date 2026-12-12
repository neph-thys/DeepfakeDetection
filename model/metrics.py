"""Metrics with NumPy only (no scikit-learn needed).

Convention: y_true = 1 means FAKE, p_fake = predicted probability of fake.
"""

import numpy as np


def roc_auc(y_true, scores) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks_sorted = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks_sorted[i:j + 1] = (i + j) / 2.0 + 1  # average rank for ties
        i = j + 1
    ranks = np.empty(len(s))
    ranks[order] = ranks_sorted
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def summarize(y_true, p_fake, threshold: float = 0.5) -> dict:
    """Accuracy / precision / recall / F1 (fake = positive class) at a threshold."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_fake, dtype=float)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n = len(y)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n": int(n),
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / n) if n else float("nan"),
        "precision": float(precision),
        "recall": float(recall),            # share of fakes caught
        "f1": float(f1),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,   # real images wrongly flagged fake
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,   # fakes missed
        "auc": roc_auc(y, p),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def roc_points(y_true, p_fake, n_points: int = 200):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_fake, dtype=float)
    thr = np.unique(np.quantile(p, np.linspace(0, 1, n_points)))
    pos, neg = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    tpr = np.array([((p >= t) & (y == 1)).sum() / pos for t in thr])
    fpr = np.array([((p >= t) & (y == 0)).sum() / neg for t in thr])
    return fpr, tpr, thr


def youden_threshold(y_true, p_fake) -> float:
    """Threshold maximising TPR - FPR (balances missed fakes and false alarms)."""
    fpr, tpr, thr = roc_points(y_true, p_fake, n_points=1001)
    return float(thr[int(np.argmax(tpr - fpr))])


def threshold_for_fpr(y_true, p_fake, target_fpr: float = 0.05) -> float:
    """Smallest threshold that flags at most ~target_fpr of REAL images as fake."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_fake, dtype=float)
    real_scores = p[y == 0]
    if len(real_scores) == 0:
        return 0.5
    return float(np.quantile(real_scores, 1 - target_fpr))
