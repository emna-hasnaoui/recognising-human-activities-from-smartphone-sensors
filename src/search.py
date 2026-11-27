"""Subject-aware GridSearchCV + one-standard-error selection rule."""
import time
import numpy as np, pandas as pd
from sklearn.model_selection import GridSearchCV
from src.pipelines import make_pipeline
from src.cv import get_cv, SCORING, N_SPLITS

# key -> (model, scale override, grid). Grids come from the Step 3 sweeps.
KNN_GRID = {"clf__n_neighbors": [5, 11, 21, 31, 51], "clf__weights": ["uniform", "distance"]}
GRIDS = {
    "knn_scaled": ("knn", True,  KNN_GRID),
    "knn_raw":    ("knn", False, KNN_GRID),
    "logreg":     ("logreg", None, {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}),
    "svm_linear": ("svm_linear", None, {"clf__C": [0.01, 0.03, 0.1, 0.3, 1]}),
    "svm_rbf":    ("svm_rbf", None, {"clf__C": [1, 10, 100, 1000],
                                     "clf__gamma": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]}),
    "rf":         ("rf", None, {"clf__n_estimators": [100, 300],
                                "clf__max_depth": [8, 12, None],
                                "clf__min_samples_leaf": [1, 5, 10]}),
}


def complexity(model, p):
    """Smaller tuple = simpler model (used to break ties in the one-SE rule)."""
    if model == "knn":
        return (-p["clf__n_neighbors"], p["clf__weights"] == "distance")
    if model in ("logreg", "svm_linear"):
        return (p["clf__C"],)
    if model == "svm_rbf":
        return (p["clf__C"], p["clf__gamma"])
    if model == "rf":
        depth = p["clf__max_depth"] if p["clf__max_depth"] is not None else 10**6
        return (p["clf__n_estimators"], depth, -p["clf__min_samples_leaf"])
    raise ValueError(model)


def one_se_refit(model):
    """refit callable: simplest config whose CV F1 is within one standard error of the best."""
    def refit(cv_results):
        m = np.asarray(cv_results["mean_test_f1_macro"])
        s = np.asarray(cv_results["std_test_f1_macro"])
        best = int(np.argmax(m))
        threshold = m[best] - s[best] / np.sqrt(N_SPLITS)
        candidates = [i for i in range(len(m)) if m[i] >= threshold]
        return min(candidates, key=lambda i: complexity(model, cv_results["params"][i]))
    return refit


def run_search(key, X, y, groups, n_jobs=-1):
    model, scale, grid = GRIDS[key]
    gs = GridSearchCV(make_pipeline(model, scale=scale), grid, scoring=SCORING,
                      refit=one_se_refit(model), cv=get_cv(), n_jobs=n_jobs, verbose=1)
    t0 = time.perf_counter()
    gs.fit(X, y, groups=groups)               # groups here, NOT in the constructor
    elapsed = time.perf_counter() - t0

    res = pd.DataFrame(gs.cv_results_)
    i, i_max = gs.best_index_, int(res["mean_test_f1_macro"].idxmax())
    info = {
        "model": model, "scale": scale, "grid": grid,
        "n_candidates": len(res), "n_splits": N_SPLITS, "search_seconds": round(elapsed, 1),
        "best_params": gs.best_params_,
        "cv_f1_mean": float(res.loc[i, "mean_test_f1_macro"]),
        "cv_f1_std": float(res.loc[i, "std_test_f1_macro"]),
        "cv_acc_mean": float(res.loc[i, "mean_test_accuracy"]),
        "argmax_params": res.loc[i_max, "params"],      # for comparison with the one-SE choice
        "argmax_f1": float(res.loc[i_max, "mean_test_f1_macro"]),
    }
    return gs, res, info