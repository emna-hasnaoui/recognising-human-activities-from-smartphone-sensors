"""Test-time evaluation: metrics, comparable timing, subject-level bootstrap."""
import time
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             f1_score, confusion_matrix)
from threadpoolctl import threadpool_limits


def fit_and_time(pipe, X, y, repeats=3):
    """Median single-thread fit time over `repeats` fits; returns the fitted pipeline."""
    times = []
    with threadpool_limits(limits=1):
        for _ in range(repeats):
            p = clone(pipe)
            t0 = time.perf_counter(); p.fit(X, y); times.append(time.perf_counter() - t0)
    return p, float(np.median(times))


def inference_time(pipe, X, repeats=7):
    """Median time to predict the whole of X (scaler + selector + classifier), after a warm-up."""
    with threadpool_limits(limits=1):
        pipe.predict(X)
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter(); pipe.predict(X); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def test_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"acc": accuracy_score(y_true, y_pred), "prec_macro": p, "rec_macro": r, "f1_macro": f}


def per_class(y_true, y_pred, labels=range(1, 7)):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(labels),
                                                 average=None, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=list(labels))


def subject_bootstrap_ci(y_true, y_pred, groups, n_boot=1000, seed=42):
    """95 % CI of the macro F1, resampling TEST SUBJECTS (not windows)."""
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    rng = np.random.default_rng(seed)
    subs = np.unique(groups)
    idx_by = {s: np.where(groups == s)[0] for s in subs}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(subs, size=len(subs), replace=True)
        idx = np.concatenate([idx_by[s] for s in pick])
        out.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    return tuple(np.percentile(out, [2.5, 97.5]))