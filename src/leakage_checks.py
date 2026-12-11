"""Data-level leakage checks for the seed-42 random split (no model training).

1. Capture order: are rows in each CSV roughly in time order? If the attack labels appear
   in the order of CIC's published attack schedule, row position can stand in for time
   (needed for the time-block split in src/experiments.py).
2. Label conflicts: flows whose 78 features are identical but whose labels differ.
   No model can classify both copies correctly.
3. Near-duplicate twins: test flows whose non-timing features (packet counts, sizes,
   flags, header and window sizes, port) exactly match a training flow. These are
   repeats of the same kind of connection, often from the same attack run, and make a
   random split look easier than new traffic would be.
4. Error rates of the saved seed-42 Decision Tree and Random Forest on test flows with and
   without a training twin.

Outputs (reports/experiments/):
    row_order_check.csv, leakage_twins_summary.csv, leakage_twins_by_label.csv,
    leakage_error_by_twin.csv, test_row_flags.parquet (per test row, used by error_analysis.py)

Usage:
    python src/leakage_checks.py
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from experiments import random_split
from metrics import LABEL_COL, TARGET_COL, binary_metrics

# Features that depend on timing (durations, inter-arrival times, rates, active/idle).
TIMING_FEATURES = [
    "Flow Duration", "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd Packets/s", "Bwd Packets/s",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]


def row_hash(path: Path, columns: list[str]) -> np.ndarray:
    """64-bit hash of each row over `columns`, reading one column at a time."""
    h = None
    for c in columns:
        col_hash = pd.util.hash_array(pd.read_parquet(path, columns=[c])[c].to_numpy())
        h = col_hash if h is None else (h * np.uint64(1_000_003)) ^ col_hash
    return h


def capture_order(meta: pd.DataFrame) -> pd.DataFrame:
    """Position of each attack label inside its file (0% = first row, 100% = last row)."""
    sizes = meta.groupby("source_file", observed=True)["row_in_file"].max() + 1
    attacks = meta[meta[LABEL_COL] != "BENIGN"].copy()
    attacks["pos_pct"] = attacks["row_in_file"] / attacks["source_file"].map(sizes).astype(float) * 100
    out = attacks.groupby(["source_file", LABEL_COL], observed=True)["pos_pct"] \
                 .agg(first_pct="min", median_pct="median", last_pct="max", n="size")
    return out.round(1).reset_index().sort_values(["source_file", "median_pct"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/processed/clean.parquet"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/experiments"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    features = json.loads((args.models_dir / "model_info.json").read_text())["feature_names"]
    non_timing = [f for f in features if f not in TIMING_FEATURES]
    meta = pd.read_parquet(args.data, columns=["source_file", "row_in_file", LABEL_COL, TARGET_COL])
    y = meta[TARGET_COL].to_numpy()
    split = random_split(meta[LABEL_COL].to_numpy(), 42)
    tr, te = split["train"], split["test"]

    # 1. Capture order
    capture_order(meta).to_csv(args.out_dir / "row_order_check.csv", index=False)

    # 2. Label conflicts on all 78 features
    full = row_hash(args.data, features)
    by_hash = pd.DataFrame({"h": full, "y": y})
    n_labels = by_hash.groupby("h")["y"].transform("nunique").to_numpy()
    conflict_rows = n_labels > 1
    full_label = full ^ pd.util.hash_array(y.astype(np.int64))
    test_exact_conflict = np.isin(full[te], full[tr]) & ~np.isin(full_label[te], full_label[tr])

    # 3. Near-duplicate twins on non-timing features
    sig = row_hash(args.data, non_timing)
    sig_label = sig ^ pd.util.hash_array(y.astype(np.int64))
    twin_any = np.isin(sig[te], sig[tr])
    twin_same = np.isin(sig_label[te], sig_label[tr])
    twin_status = np.where(twin_same, "twin_same_label",
                           np.where(twin_any, "twin_other_label_only", "no_twin"))

    flags = pd.DataFrame({
        "test_position": np.arange(len(te)), "clean_row": te,
        "source_file": meta["source_file"].to_numpy()[te],
        "row_in_file": meta["row_in_file"].to_numpy()[te],
        LABEL_COL: meta[LABEL_COL].to_numpy()[te], TARGET_COL: y[te],
        "exact_conflict_with_train": test_exact_conflict, "twin_status": twin_status,
    })

    summary = pd.DataFrame([
        {"check": "rows in a group of identical features with different labels (all data)",
         "count": int(conflict_rows.sum()), "pct": conflict_rows.mean() * 100},
        {"check": "test flows whose exact features appear in train with the opposite label",
         "count": int(test_exact_conflict.sum()), "pct": test_exact_conflict.mean() * 100},
        {"check": "test flows with a non-timing twin in train, same label",
         "count": int(twin_same.sum()), "pct": twin_same.mean() * 100},
        {"check": "test flows with a non-timing twin in train, only with the other label",
         "count": int((twin_any & ~twin_same).sum()), "pct": (twin_any & ~twin_same).mean() * 100},
        {"check": "test flows with no non-timing twin in train",
         "count": int((~twin_any).sum()), "pct": (~twin_any).mean() * 100},
    ])
    summary["pct"] = summary["pct"].round(2)
    summary.to_csv(args.out_dir / "leakage_twins_summary.csv", index=False)

    by_label = flags.groupby(LABEL_COL)["twin_status"].value_counts(normalize=True) \
                    .unstack(fill_value=0).mul(100).round(1)
    by_label.insert(0, "n_test", flags.groupby(LABEL_COL).size())
    by_label.sort_values("n_test", ascending=False).to_csv(args.out_dir / "leakage_twins_by_label.csv")

    # 4. Error rates of the saved seed-42 models, with vs without a training twin
    X_test = pd.read_parquet(Path(args.data).parent / "test.parquet", columns=features)
    rows = []
    for model in ["decision_tree", "random_forest"]:
        pred = joblib.load(args.models_dir / f"{model}.joblib").predict(X_test)
        flags[f"pred_{model}"] = pred
        for status in ["twin_same_label", "twin_other_label_only", "no_twin"]:
            m = twin_status == status
            r = binary_metrics(y[te][m], pred[m])
            rows.append({"model": model, "twin_status": status, "n_test": int(m.sum()),
                         "malicious_pct": round(float(y[te][m].mean() * 100), 2),
                         "error_rate_pct": round(float((pred[m] != y[te][m]).mean() * 100), 3),
                         "recall": r["recall"], "false_positive_rate": r["false_positive_rate"],
                         "f1": r["f1"], "fp": r["fp"], "fn": r["fn"]})
    pd.DataFrame(rows).to_csv(args.out_dir / "leakage_error_by_twin.csv", index=False)
    flags.to_parquet(args.out_dir / "test_row_flags.parquet", index=False)

    print(summary.to_string(index=False))
    print(pd.DataFrame(rows)[["model", "twin_status", "n_test", "error_rate_pct",
                              "recall", "false_positive_rate"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
