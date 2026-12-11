"""Track A experiments: repeated seeds, feature ablation and session-leakage splits.

All runs use the hyperparameters selected on the seed-42 validation set (models/model_info.json).
Nothing is re-tuned and no choice is made from test results. Within one run, every model
gets the same training rows, the same evaluation rows and the same features.

Experiments
-----------
seeds                       Random stratified 70/15/15 split with seed 42, 123 and 2026.
                            The seed sets both the split and the model's random_state.
                            Seed 42 reuses the saved models in models/ (same split, same
                            settings), so they are not retrained.
ablation_packet_length      Same three splits, with the 16 per-packet size statistics removed.
ablation_destination_port   Same three splits, with Destination Port removed.
leakage_time_block          Inside every capture file and every label, flows are kept in
                            capture order: the first 70% go to training, the next 15% to
                            validation, the last 15% to test. Same proportions as the random
                            split, but test flows are never interleaved in time with training
                            flows from the same session.
leakage_day_holdout         Train on Monday-Thursday (5 files), test on the three Friday files.
                            No session is shared between training and test.

Outputs (reports/experiments/):
    runs.csv        one row per experiment x seed x model x evaluation split
    groups.csv      confusion counts on the test set per attack label and per source file

Usage:
    python src/experiments.py                       # run everything (skips finished runs)
    python src/experiments.py --only seeds          # one experiment
"""

import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from metrics import LABEL_COL, TARGET_COL, binary_metrics
from train import build_pipeline

SEEDS = [42, 123, 2026]
MODELS = ["dummy", "logistic_regression", "decision_tree", "random_forest"]
META_COLS = ["source_file", "row_in_file"]

# Per-packet size statistics: the feature family the tree models rely on most.
PACKET_LENGTH_FEATURES = [
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
    "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std", "Min Packet Length",
    "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance", "Average Packet Size", "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
]
FEATURE_SETS = {
    "all_features": [],
    "no_packet_length": PACKET_LENGTH_FEATURES,
    "no_destination_port": ["Destination Port"],
}
FRIDAY_FILES = [
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]


# ----------------------------------------------------------------------------- splits
def random_split(labels: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Row indices of the stratified 70/15/15 split (same as src/data.py split())."""
    idx = np.arange(len(labels))
    train, temp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=seed)
    val, test = train_test_split(temp, test_size=0.50, stratify=labels[temp],
                                 random_state=seed)
    return {"train": train, "val": val, "test": test}


def time_block_split(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """First 70% / next 15% / last 15% of each (capture file, label) group, in capture order."""
    order = df.sort_values(["source_file", "row_in_file"]).index.to_numpy()
    keys = df.loc[order, ["source_file", LABEL_COL]]
    pos = keys.groupby(["source_file", LABEL_COL], observed=True).cumcount().to_numpy()
    size = keys.groupby(["source_file", LABEL_COL], observed=True)[LABEL_COL] \
               .transform("size").to_numpy()
    frac = pos / size
    return {"train": np.sort(order[frac < 0.70]),
            "val": np.sort(order[(frac >= 0.70) & (frac < 0.85)]),
            "test": np.sort(order[frac >= 0.85])}


def day_holdout_split(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Train on Monday-Thursday, test on Friday. No validation set (nothing is tuned)."""
    is_friday = df["source_file"].astype(str).isin(FRIDAY_FILES).to_numpy()
    idx = np.arange(len(df))
    return {"train": idx[~is_friday], "test": idx[is_friday]}


# ----------------------------------------------------------------------------- helpers
def group_counts(y_true, y_pred, groups: pd.Series, group_type: str) -> list[dict]:
    """Confusion counts per group (attack label or source file)."""
    rows = []
    frame = pd.DataFrame({"g": groups.to_numpy(), "t": y_true, "p": y_pred})
    for g, part in frame.groupby("g", observed=True):
        tn, fp, fn, tp = confusion_matrix(part["t"], part["p"], labels=[0, 1]).ravel()
        rows.append({"group_type": group_type, "group": str(g), "n": len(part),
                     "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return rows


def append_csv(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    d = pd.read_csv(path)
    return set(zip(d["experiment"], d["seed"], d["model"]))


def run(df, features, splits, *, experiment, feature_set, split_type, seed, params,
        models_dir, out_dir, models=MODELS, reuse_saved=False):
    """Train each model on splits['train'] and evaluate on the other splits."""
    runs_path, groups_path = out_dir / "runs.csv", out_dir / "groups.csv"
    finished = done_keys(runs_path)
    todo = [m for m in models if (experiment, seed, m) not in finished]
    if not todo:
        print(f"[skip] {experiment} seed={seed}: already done", flush=True)
        return
    y = df[TARGET_COL].to_numpy()
    X_train = df[features].iloc[splits["train"]]
    evals = {name: (df[features].iloc[ix], y[ix]) for name, ix in splits.items()
             if name != "train"}
    test_ix = splits["test"]

    for model in todo:
        start = time.time()
        if reuse_saved:
            pipe = joblib.load(models_dir / f"{model}.joblib")
            fit_seconds = float("nan")
        else:
            pipe = build_pipeline(model, params[model], seed=seed)
            pipe.fit(X_train, y[splits["train"]])
            fit_seconds = round(time.time() - start, 1)
        rows, group_rows = [], []
        for eval_name, (X_eval, y_eval) in evals.items():
            pred = pipe.predict(X_eval)
            rows.append({"experiment": experiment, "feature_set": feature_set,
                         "n_features": len(features), "split_type": split_type,
                         "seed": seed, "model": model, "eval_split": eval_name,
                         "n_train": len(splits["train"]), "n_eval": len(y_eval),
                         "reused_saved_model": reuse_saved, "fit_seconds": fit_seconds,
                         **binary_metrics(y_eval, pred)})
            if eval_name == "test":
                for gtype, col in (("label", LABEL_COL), ("source_file", "source_file")):
                    for r in group_counts(y_eval, pred, df[col].iloc[test_ix], gtype):
                        group_rows.append({"experiment": experiment, "seed": seed,
                                           "model": model, **r})
        append_csv(group_rows, groups_path)
        append_csv(rows, runs_path)   # written last: a run counts as done only when complete
        test_row = next(r for r in rows if r["eval_split"] == "test")
        print(f"{experiment:<26} seed={seed:<5} {model:<20} test F1={test_row['f1']:.4f} "
              f"FPR={test_row['false_positive_rate'] * 100:.3f}% "
              f"({fit_seconds}s fit)", flush=True)
        del pipe
        gc.collect()
    del X_train, evals
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/processed/clean.parquet"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/experiments"))
    parser.add_argument("--only", nargs="*", default=None,
                        help="subset of: seeds ablation_packet_length "
                             "ablation_destination_port leakage_time_block leakage_day_holdout")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((args.models_dir / "model_info.json").read_text())
    params = {name: s["params"] for name, s in info["selected"].items()}
    all_features = info["feature_names"]
    df = pd.read_parquet(args.data)
    labels = df[LABEL_COL].to_numpy()
    wanted = set(args.only) if args.only else None

    def want(name):
        return wanted is None or name in wanted

    common = dict(params=params, models_dir=args.models_dir, out_dir=args.out_dir)

    # Sanity check: the seed-42 split here must equal the saved test.parquet.
    s42 = random_split(labels, 42)
    saved_test = pd.read_parquet(Path(args.data).parent / "test.parquet", columns=[LABEL_COL])
    assert (saved_test[LABEL_COL].to_numpy() == labels[s42["test"]]).all(), \
        "seed-42 split differs from data/processed/test.parquet"
    del saved_test

    for seed in SEEDS:
        splits = s42 if seed == 42 else random_split(labels, seed)
        for fs_name, dropped in FEATURE_SETS.items():
            experiment = {"all_features": "seeds",
                          "no_packet_length": "ablation_packet_length",
                          "no_destination_port": "ablation_destination_port"}[fs_name]
            if not want(experiment):
                continue
            features = [f for f in all_features if f not in dropped]
            run(df, features, splits, experiment=experiment, feature_set=fs_name,
                split_type="random_stratified", seed=seed,
                models=MODELS if fs_name == "all_features" else MODELS[1:],
                reuse_saved=(seed == 42 and fs_name == "all_features"), **common)

    if want("leakage_time_block"):
        run(df, all_features, time_block_split(df), experiment="leakage_time_block",
            feature_set="all_features", split_type="time_block_per_file_and_label",
            seed=42, models=MODELS[1:], **common)
    if want("leakage_day_holdout"):
        run(df, all_features, day_holdout_split(df), experiment="leakage_day_holdout",
            feature_set="all_features", split_type="train_mon_thu_test_fri",
            seed=42, models=MODELS[1:], **common)
    print("All requested experiments finished.", flush=True)


if __name__ == "__main__":
    main()
