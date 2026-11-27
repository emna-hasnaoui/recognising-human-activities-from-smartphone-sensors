from pathlib import Path
import numpy as np
import pandas as pd

# Resolved from this file's location, so it works from any working directory
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "UCI HAR Dataset"


def load_feature_names(root: Path = DEFAULT_ROOT) -> list[str]:
    """561 unique feature names (features.txt contains duplicates)."""
    feat = pd.read_csv(root / "features.txt", sep=r"\s+", header=None, names=["id", "name"])
    dup = feat["name"].duplicated(keep=False)
    unique = np.where(dup, feat["name"] + "_" + feat["id"].astype(str), feat["name"])
    cols = unique.tolist()
    assert len(set(cols)) == 561, "feature names are not unique"
    return cols

def load_feature_table(root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    """DataFrame with columns: id, name (original), unique (deduplicated name)."""
    feat = pd.read_csv(root / "features.txt", sep=r"\s+", header=None, names=["id", "name"])
    dup = feat["name"].duplicated(keep=False)
    feat["unique"] = np.where(dup, feat["name"] + "_" + feat["id"].astype(str), feat["name"])
    return feat

def load_activity_labels(root: Path = DEFAULT_ROOT) -> dict[int, str]:
    lab = pd.read_csv(root / "activity_labels.txt", sep=r"\s+", header=None, names=["id", "activity"])
    return dict(zip(lab["id"], lab["activity"]))


def load_split(split: str, root: Path = DEFAULT_ROOT):
    """split in {'train', 'test'} -> X (DataFrame), y (Series), groups (Series of subject ids)."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    cols = load_feature_names(root)
    X = pd.read_csv(root / split / f"X_{split}.txt", sep=r"\s+", header=None, names=cols)
    y = pd.read_csv(root / split / f"y_{split}.txt", header=None)[0]
    g = pd.read_csv(root / split / f"subject_{split}.txt", header=None)[0]
    return X, y, g

