"""Pipeline factory: every learned transformation is inside the Pipeline."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

SEED = 42

NEEDS_SCALING = {
    "knn": True,
    "logreg": True,
    "rf": False,
    "svm_linear": True,
    "svm_rbf": True,
}


def get_classifier(name: str, seed: int = SEED):
    if name == "knn":
        return KNeighborsClassifier()
    if name == "logreg":
        # multinomial by default with lbfgs; do not pass multi_class (deprecated in recent versions)
        return LogisticRegression(max_iter=3000, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=1)
    if name == "svm_linear":
        return SVC(kernel="linear", random_state=seed)
    if name == "svm_rbf":
        return SVC(kernel="rbf", random_state=seed)
    raise ValueError(f"unknown model: {name}")


def make_pipeline(name: str, k: int | None = None, scale: bool | None = None) -> Pipeline:
    """scale=None -> use the default for this model (NEEDS_SCALING)."""
    use_scaler = NEEDS_SCALING[name] if scale is None else scale
    steps = []
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    if k is not None:
        steps.append(("select", SelectKBest(score_func=f_classif, k=k)))
    steps.append(("clf", get_classifier(name)))
    return Pipeline(steps)