"""Validation protocol: subject-aware cross-validation + logging."""
import json, platform
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import GroupKFold, cross_validate

N_SPLITS = 5
SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy"}


def get_cv() -> GroupKFold:
    return GroupKFold(n_splits=N_SPLITS)


def check_folds(X, y, groups, cv=None):
    """Prints and asserts that no subject appears in both train and validation parts."""
    cv = cv or get_cv()
    for i, (tr, va) in enumerate(cv.split(X, y, groups=groups)):
        s_tr, s_va = set(groups.iloc[tr]), set(groups.iloc[va])
        assert not (s_tr & s_va), f"fold {i}: subject leakage {s_tr & s_va}"
        print(f"fold {i}: train={len(tr)} val={len(va)} | val subjects={sorted(s_va)} "
              f"| val class counts={y.iloc[va].value_counts().sort_index().tolist()}")


def evaluate_cv(pipe, X, y, groups, cv=None) -> dict:
    """Mean/std of F1-macro and accuracy, plus fit and score times (per fold)."""
    cv = cv or get_cv()
    r = cross_validate(pipe, X, y, groups=groups, cv=cv, scoring=SCORING,
                       return_train_score=False, n_jobs=-1)
    return {
        "f1_macro_mean": r["test_f1_macro"].mean(), "f1_macro_std": r["test_f1_macro"].std(),
        "acc_mean": r["test_accuracy"].mean(),
        "fit_time_mean": r["fit_time"].mean(), "score_time_mean": r["score_time"].mean(),
    }


def save_config(path="../results/config.json", **extra):
    """Traceability: seed, versions, CV settings (+ anything you pass in)."""
    cfg = {
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "cv": f"GroupKFold(n_splits={N_SPLITS}), groups=subject_train",
        "metric": "f1_macro", **extra,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, indent=2, default=str))
    return cfg

from sklearn.base import clone

def sweep(pipe, param, values, X, y, groups, cv=None, n_jobs=-1):
    """Validation curve on subject-aware folds. param is e.g. 'clf__n_neighbors'."""
    cv = cv or get_cv()
    rows = []
    for v in values:
        p = clone(pipe).set_params(**{param: v})
        r = cross_validate(p, X, y, groups=groups, cv=cv, scoring=SCORING,
                           return_train_score=True, n_jobs=n_jobs)
        rows.append({
            "value": v,
            "f1_val": r["test_f1_macro"].mean(), "f1_val_std": r["test_f1_macro"].std(),
            "f1_train": r["train_f1_macro"].mean(),
            "acc_val": r["test_accuracy"].mean(),
            "fit_time": r["fit_time"].mean(), "score_time": r["score_time"].mean(),
        })
    return pd.DataFrame(rows)