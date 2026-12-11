"""Train the baseline and the three proposal models, tuning each on the validation set.

Models (all wrapped in scikit-learn Pipelines so preprocessing is fitted on training data only):
- Dummy classifier (majority class, BENIGN)          -> baseline
- Logistic Regression: median imputer + StandardScaler + LogisticRegression
- Decision Tree:       median imputer + DecisionTreeClassifier
- Random Forest:       median imputer + RandomForestClassifier

Each model has a small hyperparameter grid. Every setting is trained on the training set
and scored on the validation set. The setting with the highest validation malicious-class
F1 is kept (ties broken by the lower false-positive rate). The test set is not touched here.

Usage:
    python src/train.py --data-dir data/processed --models-dir models --reports-dir reports
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from metrics import binary_metrics, features_and_target

SEED = 42


def build_pipeline(model_name: str, params: dict, seed: int = SEED) -> Pipeline:
    """Return an unfitted pipeline for one model and one hyperparameter setting.

    `seed` sets the model's random_state (used by src/experiments.py for the seed runs).
    Note: LogisticRegression with the default lbfgs solver does not use random_state.
    """
    imputer = ("imputer", SimpleImputer(strategy="median"))
    if model_name == "dummy":
        return Pipeline([imputer, ("clf", DummyClassifier(strategy="most_frequent"))])
    if model_name == "logistic_regression":
        clf = LogisticRegression(max_iter=2000, random_state=seed, **params)
        return Pipeline([imputer, ("scaler", StandardScaler()), ("clf", clf)])
    if model_name == "decision_tree":
        clf = DecisionTreeClassifier(random_state=seed, **params)
        return Pipeline([imputer, ("clf", clf)])
    if model_name == "random_forest":
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed, **params)
        return Pipeline([imputer, ("clf", clf)])
    raise ValueError(f"Unknown model: {model_name}")


# Hyperparameter grids searched on the validation set.
GRIDS = {
    "dummy": {},
    "logistic_regression": {"C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
    "decision_tree": {"max_depth": [10, 20, None], "class_weight": [None, "balanced"]},
    "random_forest": {"max_depth": [20, None], "class_weight": [None, "balanced_subsample"]},
}


def expand_grid(grid: dict) -> list[dict]:
    """Turn {'a': [1, 2], 'b': [3]} into [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = features_and_target(pd.read_parquet(args.data_dir / "train.parquet"))
    X_val, y_val = features_and_target(pd.read_parquet(args.data_dir / "val.parquet"))
    print(f"Train {X_train.shape}, validation {X_val.shape}", flush=True)

    tuning_rows, selected = [], {}
    for model_name, grid in GRIDS.items():
        best = None
        for params in expand_grid(grid):
            pipe = build_pipeline(model_name, params)
            start = time.time()
            pipe.fit(X_train, y_train)
            fit_seconds = time.time() - start
            val_scores = binary_metrics(y_val, pipe.predict(X_val))
            row = {"model": model_name, "params": json.dumps(params),
                   "fit_seconds": round(fit_seconds, 1)}
            row.update({f"val_{k}": v for k, v in val_scores.items()})
            tuning_rows.append(row)
            print(f"{model_name:<20} {json.dumps(params):<50} "
                  f"val F1={val_scores['f1']:.4f} FPR={val_scores['false_positive_rate']:.4f} "
                  f"({fit_seconds:.0f}s)", flush=True)

            key = (val_scores["f1"], -val_scores["false_positive_rate"])
            if best is None or key > best["key"]:
                best = {"key": key, "params": params, "pipe": pipe, "val": val_scores}
            pd.DataFrame(tuning_rows).to_csv(args.reports_dir / "tuning_results.csv", index=False)

        # Keep the best setting; also record training-set scores for the overfitting check.
        train_scores = binary_metrics(y_train, best["pipe"].predict(X_train))
        joblib.dump(best["pipe"], args.models_dir / f"{model_name}.joblib", compress=3)
        selected[model_name] = {"params": best["params"], "train": train_scores, "val": best["val"]}
        print(f"--> selected {model_name}: {best['params']}", flush=True)

    # Overall best model by validation F1 (lower FPR breaks ties). Dummy is only a baseline.
    candidates = {k: v for k, v in selected.items() if k != "dummy"}
    best_name = max(candidates, key=lambda k: (candidates[k]["val"]["f1"],
                                               -candidates[k]["val"]["false_positive_rate"]))
    info = {
        "seed": SEED,
        "selection_metric": "validation malicious-class F1 (ties: lower FPR)",
        "best_model": best_name,
        "feature_names": list(X_train.columns),
        "selected": selected,
    }
    with open(args.models_dir / "model_info.json", "w") as f:
        json.dump(info, f, indent=2)

    rows = []
    for name, s in selected.items():
        for split_name in ("train", "val"):
            rows.append({"model": name, "split": split_name, **s[split_name]})
    pd.DataFrame(rows).to_csv(args.reports_dir / "train_val_metrics.csv", index=False)
    print(f"Best model on validation: {best_name}", flush=True)


if __name__ == "__main__":
    main()
