"""Final evaluation on the held-out test set (run once, after model selection).

Outputs (in reports/):
- test_metrics.csv                 precision, recall, F1, FPR, accuracy and confusion counts per model
- per_attack_detection_test.csv    share of each attack type flagged as malicious, per model
- feature_importance_*.csv         Random Forest / Decision Tree importances, LR coefficients
- misclassified_examples_<best>.csv test flows the best model got wrong, for error analysis
- figures/*.png                    metric comparison, confusion matrices, feature importance,
                                   per-attack detection

Usage:
    python src/evaluate.py --data-dir data/processed --models-dir models --reports-dir reports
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
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from metrics import LABEL_COL, binary_metrics, features_and_target

MODELS = ["dummy", "logistic_regression", "decision_tree", "random_forest"]
DISPLAY = {
    "dummy": "Dummy (majority)",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}
# Fixed colour per model (same in every figure).
COLORS = {"logistic_regression": "#257de0", "decision_tree": "#f47230", "random_forest": "#00b894"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "figure.dpi": 150, "savefig.bbox": "tight",
})


def style_axis(ax, grid_axis="x"):
    """Recessive axes: hairline grid, no top/right spines."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_metric_comparison(metrics: pd.DataFrame, path: Path) -> None:
    """Dot plot, one panel per metric, so each metric keeps its own readable scale."""
    names = [m for m in MODELS if m != "dummy"]
    panels = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"),
              ("false_positive_rate", "False-positive rate (%)")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.8), sharey=True)
    for ax, (col, title) in zip(axes, panels):
        vals = metrics.set_index("model").loc[names, col].to_numpy()
        is_fpr = col == "false_positive_rate"
        if is_fpr:
            vals = vals * 100
            lo, hi = 0, max(vals.max() * 1.6, 0.1)
        else:
            lo, hi = max(0, vals.min() - 0.02), 1.0005
        ys = np.arange(len(names))[::-1]
        for y, v, n in zip(ys, vals, names):
            ax.plot([lo, v], [y, y], color=GRID, linewidth=2, zorder=1)
            ax.scatter(v, y, s=70, color=COLORS[n], edgecolor="white", linewidth=2, zorder=3)
            if is_fpr:  # values near zero: label to the right of the dot
                ax.annotate(f"{v:.3f}%", (v, y), xytext=(8, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=8.5, color=INK)
            else:
                ax.annotate(f"{v:.4f}", (v, y), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=8.5, color=INK)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.6, len(names) - 0.3)
        ax.set_yticks(ys, [DISPLAY[n] for n in names])
        ax.set_title(title, loc="left")
        style_axis(ax)
    fig.suptitle("Test-set performance on the malicious class (dummy baseline: precision, "
                 "recall and F1 = 0)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_matrices(metrics: pd.DataFrame, path: Path) -> None:
    """Counts on a log colour scale (counts range from tens to hundreds of thousands)."""
    names = [m for m in MODELS if m != "dummy"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    m = metrics.set_index("model")
    for ax, n in zip(axes, names):
        cm = np.array([[m.loc[n, "tn"], m.loc[n, "fp"]], [m.loc[n, "fn"], m.loc[n, "tp"]]])
        ax.imshow(np.maximum(cm, 1), cmap=BLUE_RAMP, norm=LogNorm(vmin=1, vmax=cm.max()))
        for i in range(2):
            for j in range(2):
                share = cm[i, j] / cm[i].sum() * 100
                dark = cm[i, j] > np.sqrt(cm.max())
                ax.text(j, i, f"{cm[i, j]:,}\n({share:.2f}% of row)", ha="center",
                        va="center", fontsize=9, color="white" if dark else INK)
        ax.set_xticks([0, 1], ["Benign", "Malicious"])
        ax.set_yticks([0, 1], ["Benign", "Malicious"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(DISPLAY[n], loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_feature_importance(imp: pd.DataFrame, path: Path, top: int = 15) -> None:
    """Horizontal bars, largest first."""
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(d["feature"], d["importance"], color=COLORS["random_forest"], height=0.7)
    ax.set_xlabel("Mean decrease in impurity (share of total)")
    ax.set_title(f"Random Forest: top {top} features", loc="left")
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_per_attack(per_attack: pd.DataFrame, path: Path) -> None:
    """Heatmap: share of each attack type's test flows flagged as malicious."""
    names = [m for m in MODELS if m != "dummy"]
    d = per_attack[per_attack["label"] != "BENIGN"].sort_values("n_test", ascending=False)
    grid = d[[f"{n}_detected_pct" for n in names]].to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(grid, cmap=BLUE_RAMP, vmin=0, vmax=100, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.1f}%", ha="center", va="center", fontsize=9,
                    color="white" if grid[i, j] > 55 else INK)
    ax.set_xticks(range(len(names)), [DISPLAY[n] for n in names])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(d)), [f"{r.label} (n={r.n_test:,})" for r in d.itertuples()])
    ax.set_title("Share of each attack type detected on the test set", loc="left", pad=28)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    fig_dir = args.reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    test = pd.read_parquet(args.data_dir / "test.parquet")
    X_test, y_test = features_and_target(test)
    info = json.loads((args.models_dir / "model_info.json").read_text())
    best = info["best_model"]

    rows, preds, probas, pipes = [], {}, {}, {}
    for name in MODELS:
        pipe = joblib.load(args.models_dir / f"{name}.joblib")
        pipes[name] = pipe
        preds[name] = pipe.predict(X_test)
        probas[name] = pipe.predict_proba(X_test)[:, 1]
        rows.append({"model": name, **binary_metrics(y_test, preds[name])})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.reports_dir / "test_metrics.csv", index=False)
    print(metrics.round(5).to_string(index=False))

    # Per attack type: share of that type's flows predicted malicious.
    per_attack = test[[LABEL_COL]].copy()
    for name in MODELS:
        per_attack[name] = preds[name]
    grouped = per_attack.groupby(LABEL_COL)
    per_attack_df = pd.DataFrame({"label": grouped.size().index, "n_test": grouped.size().values})
    for name in MODELS:
        per_attack_df[f"{name}_detected_pct"] = (grouped[name].mean().values * 100).round(2)
    per_attack_df = per_attack_df.sort_values("n_test", ascending=False)
    per_attack_df.to_csv(args.reports_dir / "per_attack_detection_test.csv", index=False)

    # Feature importance and coefficients.
    features = info["feature_names"]
    rf_imp = pd.DataFrame({"feature": features,
                           "importance": pipes["random_forest"].named_steps["clf"].feature_importances_})
    rf_imp = rf_imp.sort_values("importance", ascending=False)
    rf_imp.to_csv(args.reports_dir / "feature_importance_random_forest.csv", index=False)
    dt_imp = pd.DataFrame({"feature": features,
                           "importance": pipes["decision_tree"].named_steps["clf"].feature_importances_})
    dt_imp.sort_values("importance", ascending=False).to_csv(
        args.reports_dir / "feature_importance_decision_tree.csv", index=False)
    coef = pipes["logistic_regression"].named_steps["clf"].coef_[0]
    lr_coef = pd.DataFrame({"feature": features, "coefficient_standardised": coef,
                            "abs_coefficient": np.abs(coef)})
    lr_coef.sort_values("abs_coefficient", ascending=False).to_csv(
        args.reports_dir / "coefficients_logistic_regression.csv", index=False)

    # Errors of the best model, for the SOP-8.6 error analysis (grouped by original label).
    wrong = test.loc[preds[best] != y_test, [LABEL_COL]].copy()
    wrong["predicted"] = np.where(preds[best][preds[best] != y_test] == 1, "MALICIOUS", "BENIGN")
    wrong["p_malicious"] = probas[best][preds[best] != y_test].round(4)
    top_feats = rf_imp["feature"].head(10).tolist()
    wrong = wrong.join(test.loc[wrong.index, top_feats])
    wrong.to_csv(args.reports_dir / f"misclassified_examples_{best}.csv", index=False)
    wrong[LABEL_COL].value_counts().rename_axis("true_label").rename("errors").to_csv(
        args.reports_dir / f"error_counts_by_label_{best}.csv")

    plot_metric_comparison(metrics, fig_dir / "metric_comparison_test.png")
    plot_confusion_matrices(metrics, fig_dir / "confusion_matrices_test.png")
    plot_feature_importance(rf_imp, fig_dir / "feature_importance_random_forest.png")
    plot_per_attack(per_attack_df, fig_dir / "per_attack_detection_test.png")
    print(f"Best model (chosen on validation): {best}; {len(wrong):,} test errors")


if __name__ == "__main__":
    main()
