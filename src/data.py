"""Load, clean and split the CICIDS2017 MachineLearningCVE CSV files.

Steps (matching the Week 11-12 plan in the proposal):
1. Read the eight CSV files and combine them.
2. Strip spaces from column names and replace +/-inf with NaN.
3. Remove exact duplicate rows.
4. Clean attack label names and create the binary target (0 = BENIGN, 1 = MALICIOUS).
5. Stratified 70 / 15 / 15 train / validation / test split with a fixed seed.
6. Save the full cleaned table as clean.parquet, with two extra columns that record where
   each flow came from: source_file (capture session) and row_in_file (its position in
   that file, which is roughly the order in which the flows were captured). The
   experiments in src/experiments.py use these columns for other seeds and for the
   leakage splits. They are not model features and are left out of train/val/test.parquet.

Missing values are NOT filled here. They are filled by a SimpleImputer inside each
model pipeline, fitted on the training set only, so nothing leaks from validation/test.

Usage:
    python src/data.py --raw-dir data/raw --out-dir data/processed
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
LABEL_COL = "Label"
META_COLS = ["source_file", "row_in_file"]
EXPECTED_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]


def load_raw(raw_dir: Path) -> tuple[pd.DataFrame, dict, dict]:
    """Read the eight CSV files one at a time and combine them.

    To stay within about 6 GB of RAM, each file is processed on its own: infinities are
    replaced with NaN, a 64-bit hash of the full-precision row (features + label) is stored
    for duplicate detection, and features are then stored as float32.
    """
    frames, per_file = [], {}
    info = {"infinite_values": 0, "missing_values_after_inf_replacement": 0}
    for name in EXPECTED_FILES:
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip()
        per_file[name] = {"rows": int(len(df)), "columns": int(df.shape[1])}
        feature_cols = [c for c in df.columns if c != LABEL_COL]

        values = df[feature_cols].to_numpy(dtype=np.float64)
        info["infinite_values"] += int(np.isinf(values).sum())
        values[np.isinf(values)] = np.nan
        df[feature_cols] = values
        info["missing_values_after_inf_replacement"] += int(np.isnan(values).sum())
        del values

        df["_row_hash"] = pd.util.hash_pandas_object(df[feature_cols + [LABEL_COL]], index=False)
        df[feature_cols] = df[feature_cols].astype(np.float32)
        df["source_file"] = pd.Categorical([name] * len(df), categories=EXPECTED_FILES)
        df["row_in_file"] = np.arange(len(df), dtype=np.int32)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    return combined, per_file, info


def clean_label(label: str) -> str:
    """Fix the broken dash character in the web-attack labels and trim spaces."""
    label = str(label).strip()
    label = label.replace("�", "-").replace("\x96", "-")
    return " ".join(label.split())


def clean(df: pd.DataFrame, info: dict) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates (features + label), clean labels, add binary target.

    Infinities were already replaced with NaN in load_raw. A row is a duplicate when its
    full-precision features and label hash to the same value as an earlier row; the first
    occurrence is kept.
    """
    info = {"rows_before_cleaning": int(len(df)), **info}
    feature_cols = [c for c in df.columns
                    if c not in (LABEL_COL, "_row_hash") and c not in META_COLS]

    before = len(df)
    df = df.loc[~df["_row_hash"].duplicated(keep="first")].drop(columns="_row_hash")
    df = df.reset_index(drop=True)
    info["duplicates_removed"] = int(before - len(df))

    df[LABEL_COL] = df[LABEL_COL].map(clean_label)
    df["target"] = (df[LABEL_COL] != "BENIGN").astype(np.int8)

    info["rows_after_cleaning"] = int(len(df))
    info["n_features"] = len(feature_cols)
    info["label_counts"] = {k: int(v) for k, v in df[LABEL_COL].value_counts().items()}
    info["benign_pct"] = round(float((df["target"] == 0).mean() * 100), 2)
    info["malicious_pct"] = round(float((df["target"] == 1).mean() * 100), 2)
    return df, info


def split(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Stratified 70/15/15 split.

    Stratified on the original attack label so that every attack type, including the
    rare ones (Heartbleed, Infiltration, SQL Injection), appears in all three sets.
    This also keeps the benign/malicious ratio the same in each set.
    """
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df[LABEL_COL], random_state=seed
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp[LABEL_COL], random_state=seed
    )
    return {"train": train, "val": val, "test": test}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    df, per_file, load_info = load_raw(args.raw_dir)
    print(f"Loaded {len(df):,} rows from {len(per_file)} files")
    df, info = clean(df, load_info)
    info["files"] = per_file
    print(f"Duplicates removed: {info['duplicates_removed']:,}")
    print(f"Rows after cleaning: {info['rows_after_cleaning']:,}")
    print(f"Benign {info['benign_pct']}%  Malicious {info['malicious_pct']}%")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_dir / "clean.parquet", index=False)

    parts = split(df, seed=args.seed)
    info["split_seed"] = args.seed
    info["split_sizes"] = {}
    for name, part in parts.items():
        part.drop(columns=META_COLS).to_parquet(args.out_dir / f"{name}.parquet", index=False)
        info["split_sizes"][name] = {
            "rows": int(len(part)),
            "malicious_pct": round(float(part["target"].mean() * 100), 2),
        }
        print(f"{name:>5}: {len(part):,} rows, malicious {part['target'].mean() * 100:.2f}%")

    with open(args.out_dir / "data_summary.json", "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
