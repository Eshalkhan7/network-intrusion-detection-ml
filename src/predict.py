"""Predict BENIGN / MALICIOUS for a CSV of CICIDS2017-style flow features.

The CSV must contain the 78 feature columns used in training (column names are stripped of
spaces, so the original CICIDS2017 headers work). A Label column, if present, is ignored.

Usage:
    python src/predict.py --input flows.csv --output predictions.csv
    (uses the best model recorded in models/model_info.json; pass --model to choose another)
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def load_features(path: Path, feature_names: list[str]) -> pd.DataFrame:
    """Read a CSV, keep the training feature columns in training order."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing {len(missing)} feature columns, e.g. {missing[:5]}")
    X = df[feature_names].apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--info", type=Path, default=Path("models/model_info.json"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()

    info = json.loads(args.info.read_text())
    feature_names = info["feature_names"]
    model_path = args.model or args.info.parent / f"{info['best_model']}.joblib"
    pipe = joblib.load(model_path)
    print(f"Model: {model_path}")
    X = load_features(args.input, feature_names)
    out = pd.DataFrame({
        "prediction": np.where(pipe.predict(X) == 1, "MALICIOUS", "BENIGN"),
        "p_malicious": pipe.predict_proba(X)[:, 1].round(4),
    })
    out.to_csv(args.output, index=False)
    print(out["prediction"].value_counts().to_string())


if __name__ == "__main__":
    main()
