"""Shared helpers: feature/target split and the evaluation metrics used in the proposal."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LABEL_COL = "Label"
TARGET_COL = "target"


def features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the 78 feature columns and the binary target (1 = MALICIOUS)."""
    X = df.drop(columns=[LABEL_COL, TARGET_COL])
    y = df[TARGET_COL].to_numpy()
    return X, y


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Metrics for the malicious class (positive = 1).

    false_positive_rate = FP / (FP + TN): share of benign flows flagged as attacks.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
