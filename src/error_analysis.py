"""Error analysis of the saved seed-42 Decision Tree (selected model) and Random Forest.

Uses the test set and the saved models only (no training, no tuning).

What it does
- Counts false positives (benign flagged as attack) and false negatives (missed attacks)
  per model, and how many errors the two models share.
- False negatives per attack type; false positives per destination port and source file.
- Confidence of errors (predicted probability of MALICIOUS).
- For the Decision Tree, finds which training flows share the leaf of each wrong test
  flow, so each error can be described as "looked like <label>".
- Assigns every Decision Tree error to one cause and lists example flows per cause.
- Flags errors whose exact 78 features appear in the training set with the opposite label
  (from src/leakage_checks.py): no model using these features can get those right.

Run src/leakage_checks.py first (it writes reports/experiments/test_row_flags.parquet).

Outputs: reports/error_analysis/*.csv and reports/figures/error_*.png

Usage:
    python src/error_analysis.py
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import LABEL_COL, TARGET_COL

MODELS = ["decision_tree", "random_forest"]
DISPLAY = {"decision_tree": "Decision Tree", "random_forest": "Random Forest"}
COLORS = {"decision_tree": "#f47230", "random_forest": "#00b894"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
INFILTRATION_FILE = "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"
EXAMPLE_COLS = ["Destination Port", "Flow Duration", "Total Fwd Packets",
                "Total Backward Packets", "Total Length of Fwd Packets",
                "Total Length of Bwd Packets", "Bwd Packet Length Std",
                "Init_Win_bytes_forward", "Init_Win_bytes_backward"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "figure.dpi": 150, "savefig.bbox": "tight",
})


def leaf_composition(pipe, X_train: pd.DataFrame, labels_train: np.ndarray,
                     chunk: int = 250_000) -> pd.DataFrame:
    """Training-label counts in every Decision Tree leaf (computed in chunks to save memory)."""
    prep, tree = pipe[:-1], pipe.named_steps["clf"]
    leaves = np.concatenate([tree.apply(prep.transform(X_train.iloc[i:i + chunk]))
                             for i in range(0, len(X_train), chunk)])
    counts = pd.crosstab(leaves, labels_train)
    return counts


def describe_leaf(counts: pd.DataFrame, leaf: int, want_attack: bool) -> tuple[str, float, int]:
    """Most common training label in a leaf (most common attack label when want_attack)."""
    row = counts.loc[leaf]
    total = int(row.sum())
    pool = row.drop("BENIGN", errors="ignore") if want_attack else row
    if pool.sum() == 0:
        pool = row
    label = pool.idxmax()
    return label, round(float(row[label] / total * 100), 1), total


def assign_cause(r) -> str:
    """One cause per Decision Tree error. Order matters: first matching rule wins."""
    if r[TARGET_COL] == 0:   # false positive
        if r["source_file"] == INFILTRATION_FILE and r["looks_like"] == "PortScan":
            return "FP: benign-labelled scan flows in the Thursday infiltration session"
        if r["Destination Port"] == 8080:
            return "FP: benign port-8080 traffic that looks like Bot"
        if r["Destination Port"] in (80, 443):
            return "FP: benign web traffic (80/443) that looks like DoS or web attacks"
        return "FP: other benign flows"
    if r[LABEL_COL] == "Bot":
        return "FN: Bot flows that look like benign traffic"
    if r[LABEL_COL].startswith("DoS") or r[LABEL_COL] == "DDoS":
        return "FN: DoS/DDoS flows that look like benign web requests"
    return "FN: other attacks (PortScan, web, brute force, infiltration)"


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_causes(causes: pd.DataFrame, path: Path) -> None:
    """Horizontal bars of Decision Tree error causes; dark part = identical-feature conflicts."""
    d = causes.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.barh(d["cause"], d["errors"], color=COLORS["decision_tree"], height=0.65,
            label="Other errors in this cause")
    ax.barh(d["cause"], d["exact_conflicts"], color="#7a2f0b", height=0.65,
            label="Identical features with the opposite label in training")
    for y, (n, c) in enumerate(zip(d["errors"], d["exact_conflicts"])):
        ax.annotate(f"{n}", (n, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xlabel("Test-set errors (Decision Tree, seed 42)")
    ax.set_title("Causes of the selected model's 421 test errors", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_fn_by_attack(fn: pd.DataFrame, path: Path) -> None:
    """Missed attacks per attack type, both models side by side."""
    pivot = fn.pivot(index="label", columns="model", values="missed").fillna(0)
    pivot = pivot[(pivot.sum(axis=1) > 0)]
    pivot = pivot.loc[pivot.sum(axis=1).sort_values().index]
    ys = np.arange(len(pivot))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    h = 0.38
    for k, m in enumerate(MODELS):
        vals = pivot[m].to_numpy()
        ax.barh(ys + (h / 2 + 0.02) * (1 if k == 0 else -1), vals, height=h,
                color=COLORS[m], label=DISPLAY[m])
    ax.set_yticks(ys, pivot.index)
    ax.set_xlabel("Missed attack flows on the test set (seed 42)")
    ax.set_title("False negatives by attack type", loc="left")
    ax.legend(frameon=False, loc="lower right")
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--flags", type=Path,
                        default=Path("reports/experiments/test_row_flags.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/error_analysis"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    features = json.loads((args.models_dir / "model_info.json").read_text())["feature_names"]
    flags = pd.read_parquet(args.flags)
    X_test = pd.read_parquet(args.data_dir / "test.parquet", columns=features)
    y = flags[TARGET_COL].to_numpy()
    pipes = {m: joblib.load(args.models_dir / f"{m}.joblib") for m in MODELS}
    for m, pipe in pipes.items():
        flags[f"p_{m}"] = pipe.predict_proba(X_test)[:, 1].round(4)
        flags[f"pred_{m}"] = pipe.predict(X_test)
        flags[f"error_{m}"] = flags[f"pred_{m}"] != y
    flags = flags.join(X_test[EXAMPLE_COLS])

    # Summary and overlap
    e_dt, e_rf = flags["error_decision_tree"], flags["error_random_forest"]
    summary = [{"model": DISPLAY[m], "false_positives": int((flags[f"error_{m}"] & (y == 0)).sum()),
                "false_negatives": int((flags[f"error_{m}"] & (y == 1)).sum()),
                "errors": int(flags[f"error_{m}"].sum()),
                "errors_with_identical_features_opposite_label_in_train":
                    int((flags[f"error_{m}"] & flags["exact_conflict_with_train"]).sum())}
               for m in MODELS]
    summary.append({"model": "Both models wrong (same flow)",
                    "false_positives": int((e_dt & e_rf & (y == 0)).sum()),
                    "false_negatives": int((e_dt & e_rf & (y == 1)).sum()),
                    "errors": int((e_dt & e_rf).sum())})
    pd.DataFrame(summary).to_csv(args.out_dir / "errors_summary.csv", index=False)

    # False negatives per attack type
    fn_rows = []
    for m in MODELS:
        for label, part in flags[y == 1].groupby(LABEL_COL):
            missed = int(part[f"error_{m}"].sum())
            fn_rows.append({"model": m, "label": label, "n_test": len(part), "missed": missed,
                            "miss_rate_pct": round(missed / len(part) * 100, 2)})
    fn = pd.DataFrame(fn_rows)
    fn.to_csv(args.out_dir / "fn_by_attack.csv", index=False)

    # False positives per destination port and per source file
    benign = flags[y == 0]
    for key, name in (("Destination Port", "fp_by_port.csv"), ("source_file", "fp_by_source_file.csv")):
        g = benign.groupby(key)
        t = pd.DataFrame({"benign_test_flows": g.size()})
        for m in MODELS:
            t[f"fp_{m}"] = g[f"error_{m}"].sum()
            t[f"fp_rate_pct_{m}"] = (t[f"fp_{m}"] / t["benign_test_flows"] * 100).round(2)
        t = t[(t[[f"fp_{m}" for m in MODELS]].sum(axis=1)) > 0]
        t.sort_values(f"fp_{MODELS[0]}", ascending=False).to_csv(args.out_dir / name)

    # Bot detection by port
    bot = flags[flags[LABEL_COL] == "Bot"].assign(on_8080=lambda d: d["Destination Port"] == 8080)
    bot_rows = [{"model": m, "port_group": "8080" if k else "other ports", "n_test": len(p),
                 "detected_pct": round(float((p[f"pred_{m}"] == 1).mean() * 100), 1)}
                for m in MODELS for k, p in bot.groupby("on_8080")]
    pd.DataFrame(bot_rows).to_csv(args.out_dir / "bot_detection_by_port.csv", index=False)

    # Confidence of errors
    bins, names = [-0.001, 0.1, 0.4, 0.6, 0.9, 1.0], ["0-0.1", "0.1-0.4", "0.4-0.6", "0.6-0.9", "0.9-1"]
    conf = pd.DataFrame({m: pd.cut(flags.loc[flags[f"error_{m}"], f"p_{m}"], bins, labels=names)
                         .value_counts().reindex(names) for m in MODELS})
    conf.index.name = "p_malicious_of_wrong_predictions"
    conf.to_csv(args.out_dir / "error_confidence.csv")

    # Decision Tree leaf composition -> what each error "looked like"
    train = pd.read_parquet(args.data_dir / "train.parquet", columns=features + [LABEL_COL])
    counts = leaf_composition(pipes["decision_tree"], train[features], train[LABEL_COL].to_numpy())
    del train
    errs = flags[flags["error_decision_tree"]].copy()
    test_leaves = pipes["decision_tree"].named_steps["clf"].apply(
        pipes["decision_tree"][:-1].transform(X_test.loc[errs.index, features]))
    described = [describe_leaf(counts, leaf, want_attack=(t == 0))
                 for leaf, t in zip(test_leaves, errs[TARGET_COL])]
    errs["looks_like"] = [d[0] for d in described]
    errs["leaf_share_pct"] = [d[1] for d in described]
    errs["leaf_train_flows"] = [d[2] for d in described]
    errs["cause"] = errs.apply(assign_cause, axis=1)

    causes = errs.groupby("cause").agg(errors=("cause", "size"),
                                       exact_conflicts=("exact_conflict_with_train", "sum"),
                                       median_p_malicious=("p_decision_tree", "median"))
    causes["share_of_errors_pct"] = (causes["errors"] / len(errs) * 100).round(1)
    causes["top_looks_like"] = errs.groupby("cause")["looks_like"].agg(lambda s: s.value_counts().index[0])
    causes = causes.reset_index()
    causes.insert(0, "error_type", causes["cause"].str[:2])
    causes = causes.sort_values(["error_type", "errors"], ascending=[False, False])
    causes.to_csv(args.out_dir / "error_causes_decision_tree.csv", index=False)

    keep = ["cause", LABEL_COL, "source_file", "row_in_file", "p_decision_tree", "p_random_forest",
            "looks_like", "leaf_share_pct", "leaf_train_flows", "exact_conflict_with_train",
            "twin_status"] + EXAMPLE_COLS
    errs[keep].to_csv(args.out_dir / "all_errors_decision_tree.csv", index=False)
    examples = pd.concat([d.sample(min(3, len(d)), random_state=0)
                          for _, d in errs.groupby("cause")])[keep]
    examples.to_csv(args.out_dir / "error_examples_decision_tree.csv", index=False)

    plot_causes(causes, args.fig_dir / "error_causes_decision_tree.png")
    plot_fn_by_attack(fn, args.fig_dir / "error_fn_by_attack.png")

    pd.set_option("display.width", 220)
    print(pd.DataFrame(summary).to_string(index=False))
    print(causes.to_string(index=False))
    print(pd.DataFrame(bot_rows).to_string(index=False))
    print(f"{len(examples)} example errors written")


if __name__ == "__main__":
    main()
