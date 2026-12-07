"""Repo-level evaluation against StarScout labels."""
import numpy as np
from sklearn.metrics import average_precision_score


def prf(pred, truth):
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def precision_at_k(score, truth, ks=(100, 500, 1000)):
    order = np.argsort(-np.asarray(score, dtype=float))
    truth = np.asarray(truth, dtype=bool)[order]
    return {f"p@{k}": round(float(truth[:k].mean()), 4) for k in ks if k <= len(truth)}


def pr_auc(score, truth):
    truth = np.asarray(truth, dtype=bool)
    if truth.sum() == 0:
        return float("nan")
    return round(float(average_precision_score(truth, np.asarray(score, dtype=float))), 4)
