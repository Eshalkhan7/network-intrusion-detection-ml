"""Summarise reports/experiments/runs.csv into tables and figures.

Tables (reports/experiments/):
    seeds_summary.csv       mean and standard deviation over seeds 42, 123, 2026 (validation and test)
    seeds_per_run.csv       every seed's test metrics side by side
    ablation_summary.csv    each feature set, mean and std over seeds, and the paired change
                            from the full feature set (mean and std of the per-seed differences)
    leakage_summary.csv     random split vs time-block split vs Monday-Thursday -> Friday
    leakage_per_attack.csv  attack detection rates under each split

Figures (reports/figures/):
    metric_comparison_seeds.png, ablation_effect.png, leakage_comparison.png

Standard deviation is the sample standard deviation (ddof = 1) over the three seeds.

Usage:
    python src/summarize_experiments.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["dummy", "logistic_regression", "decision_tree", "random_forest"]
DISPLAY = {"dummy": "Dummy (majority)", "logistic_regression": "Logistic Regression",
           "decision_tree": "Decision Tree", "random_forest": "Random Forest"}
COLORS = {"logistic_regression": "#257de0", "decision_tree": "#f47230", "random_forest": "#00b894"}
METRICS = ["accuracy", "precision", "recall", "f1", "false_positive_rate"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FRIDAY = ["Friday-WorkingHours-Morning.pcap_ISCX.csv",
          "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
          "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"]
FEATURE_SET_NAMES = {"all_features": "All 78 features",
                     "no_packet_length": "Without packet-length group (62)",
                     "no_destination_port": "Without Destination Port (77)"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "figure.dpi": 150, "savefig.bbox": "tight",
})


def metrics_from_counts(tn, fp, fn, tp) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": (tp + tn) / (tn + fp + fn + tp), "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0}


def mean_std(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = df.groupby(keys, sort=False)[METRICS]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    out["n_seeds"] = g.size()
    return out.reset_index()


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dot_whisker(ax, ys, means, stds, color, points=None, pct=False, decimals=4):
    """Mean as a dot, +/- 1 std as a whisker, individual seeds as small hollow dots."""
    scale = 100 if pct else 1
    for y, m, s in zip(ys, means, stds):
        if not np.isnan(s) and s > 0:
            ax.plot([(m - s) * scale, (m + s) * scale], [y, y], color=color, linewidth=2,
                    solid_capstyle="round", zorder=2)
        ax.scatter(m * scale, y, s=70, color=color, edgecolor="white", linewidth=2, zorder=3)
        label = f"{m * scale:.3f}%" if pct else f"{m:.{decimals}f}"
        if not np.isnan(s):
            label += f" ± {s * scale:.3f}" if pct else f" ± {s:.{decimals}f}"
        ax.annotate(label, (m * scale, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    if points is not None:
        for y, vals in zip(ys, points):
            ax.scatter(np.array(vals) * scale, [y] * len(vals), s=14, facecolor="none",
                       edgecolor=color, linewidth=1, zorder=4)


def plot_seeds(summary: pd.DataFrame, per_seed: pd.DataFrame, path: Path) -> None:
    names = ["logistic_regression", "decision_tree", "random_forest"]
    panels = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"),
              ("false_positive_rate", "False-positive rate (%)")]
    test = summary[summary["eval_split"] == "test"].set_index("model")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.0), sharey=True)
    ys = np.arange(len(names))[::-1]
    for ax, (col, title) in zip(axes, panels):
        pct = col == "false_positive_rate"
        for y, n in zip(ys, names):
            pts = per_seed[(per_seed["model"] == n)][col].to_numpy()
            dot_whisker(ax, [y], [test.loc[n, f"{col}_mean"]], [test.loc[n, f"{col}_std"]],
                        COLORS[n], points=[pts], pct=pct)
        vals = np.concatenate([per_seed[per_seed["model"].isin(names)][col].to_numpy()]) * (100 if pct else 1)
        lo = 0 if pct else max(0, vals.min() - 0.025)
        hi = vals.max() * 1.25 if pct else 1.003
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.6, len(names) - 0.3)
        ax.set_yticks(ys, [DISPLAY[n] for n in names])
        ax.set_title(title, loc="left")
        style_axis(ax)
    fig.suptitle("Test set, mean ± standard deviation over seeds 42, 123 and 2026 "
                 "(hollow dots = individual seeds)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_conditions(table: pd.DataFrame, conditions: list[str], cond_col: str,
                    metric_panels: list[tuple[str, str]], title: str, path: Path,
                    label_map: dict | None = None) -> None:
    """Rows of panels = metrics, columns = models; inside a panel one row per condition."""
    names = ["logistic_regression", "decision_tree", "random_forest"]
    fig, axes = plt.subplots(len(metric_panels), 3, figsize=(14, 1.15 * len(conditions) * len(metric_panels) + 1.2),
                             squeeze=False)
    ys = np.arange(len(conditions))[::-1]
    for i, (col, mtitle) in enumerate(metric_panels):
        pct = col == "false_positive_rate"
        for j, n in enumerate(names):
            ax = axes[i, j]
            sub = table[table["model"] == n].set_index(cond_col).reindex(conditions)
            means = sub[f"{col}_mean"].to_numpy()
            stds = sub[f"{col}_std"].to_numpy() if f"{col}_std" in sub else np.full(len(sub), np.nan)
            dot_whisker(ax, ys, means, stds, COLORS[n], pct=pct, decimals=4)
            span = np.nanmax(means) - np.nanmin(means)
            scale = 100 if pct else 1
            if pct:
                ax.set_xlim(0, np.nanmax(means + np.nan_to_num(stds)) * 100 * 1.35 + 1e-3)
            else:
                lo = np.nanmin(means - np.nan_to_num(stds)) - max(span * 0.35, 0.002)
                hi = np.nanmax(means + np.nan_to_num(stds)) + max(span * 0.35, 0.002)
                ax.set_xlim(max(lo, 0), min(hi, 1.0005) if hi > 0.99 else hi)
            ax.set_ylim(-0.6, len(conditions) - 0.25)
            ax.set_yticks(ys, [(label_map or {}).get(c, c) for c in conditions] if j == 0 else [])
            ax.set_title(f"{DISPLAY[n]}: {mtitle}", loc="left", fontsize=10)
            style_axis(ax)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exp-dir", type=Path, default=Path("reports/experiments"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    runs = pd.read_csv(args.exp_dir / "runs.csv")
    groups = pd.read_csv(args.exp_dir / "groups.csv")

    # ---------------------------------------------------------------- seeds
    seeds = runs[runs["experiment"] == "seeds"]
    seed_summary = mean_std(seeds, ["model", "eval_split"])
    seed_summary["model"] = pd.Categorical(seed_summary["model"], MODELS)
    seed_summary = seed_summary.sort_values(["eval_split", "model"])
    seed_summary.to_csv(args.exp_dir / "seeds_summary.csv", index=False)
    per_seed = seeds[seeds["eval_split"] == "test"][["model", "seed"] + METRICS]
    per_seed.to_csv(args.exp_dir / "seeds_per_run.csv", index=False)
    plot_seeds(seed_summary, per_seed, args.fig_dir / "metric_comparison_seeds.png")

    # ---------------------------------------------------------------- ablation
    abl = runs[runs["experiment"].isin(["seeds", "ablation_packet_length",
                                        "ablation_destination_port"])
               & (runs["model"] != "dummy")]
    abl_summary = mean_std(abl, ["feature_set", "model", "eval_split"])
    base = abl[abl["feature_set"] == "all_features"].set_index(["model", "eval_split", "seed"])[METRICS]
    deltas = []
    for fs in ["no_packet_length", "no_destination_port"]:
        part = abl[abl["feature_set"] == fs].set_index(["model", "eval_split", "seed"])[METRICS]
        diff = (part - base.loc[part.index]).reset_index()
        g = diff.groupby(["model", "eval_split"])[METRICS]
        d = g.mean().add_suffix("_change_mean").join(g.std(ddof=1).add_suffix("_change_std"))
        d["feature_set"] = fs
        deltas.append(d.reset_index())
    abl_summary = abl_summary.merge(pd.concat(deltas), on=["feature_set", "model", "eval_split"],
                                    how="left")
    abl_summary.to_csv(args.exp_dir / "ablation_summary.csv", index=False)
    plot_conditions(abl_summary[abl_summary["eval_split"] == "test"],
                    list(FEATURE_SET_NAMES), "feature_set",
                    [("f1", "F1"), ("recall", "Recall"), ("false_positive_rate", "FPR (%)")],
                    "Feature ablation on the test set (mean ± std over seeds 42, 123, 2026)",
                    args.fig_dir / "ablation_effect.png", FEATURE_SET_NAMES)

    # ---------------------------------------------------------------- leakage
    rows = []
    for m in ["logistic_regression", "decision_tree", "random_forest"]:
        s = seed_summary[(seed_summary["model"] == m) & (seed_summary["eval_split"] == "test")].iloc[0]
        rows.append({"condition": "random_split_all_test", "model": m,
                     **{f"{k}_mean": s[f"{k}_mean"] for k in METRICS},
                     **{f"{k}_std": s[f"{k}_std"] for k in METRICS}})
        # Random split, Friday test flows only (same traffic as the day hold-out test set)
        fr = groups[(groups["experiment"] == "seeds") & (groups["model"] == m)
                    & (groups["group_type"] == "source_file") & groups["group"].isin(FRIDAY)]
        per = []
        for seed, part in fr.groupby("seed"):
            per.append(metrics_from_counts(*part[["tn", "fp", "fn", "tp"]].sum().to_numpy()))
        per = pd.DataFrame(per)
        rows.append({"condition": "random_split_friday_only", "model": m,
                     **{f"{k}_mean": per[k].mean() for k in METRICS},
                     **{f"{k}_std": per[k].std(ddof=1) for k in METRICS}})
        for exp, cond in [("leakage_time_block", "time_block_split"),
                          ("leakage_day_holdout", "train_mon_thu_test_friday")]:
            r = runs[(runs["experiment"] == exp) & (runs["model"] == m) & (runs["eval_split"] == "test")]
            if len(r):
                r = r.iloc[0]
                rows.append({"condition": cond, "model": m,
                             **{f"{k}_mean": r[k] for k in METRICS},
                             **{f"{k}_std": np.nan for k in METRICS}})
    leak = pd.DataFrame(rows)
    leak.to_csv(args.exp_dir / "leakage_summary.csv", index=False)

    lab = groups[(groups["group_type"] == "label")
                 & groups["experiment"].isin(["seeds", "leakage_time_block", "leakage_day_holdout"])
                 & ((groups["experiment"] != "seeds") | (groups["seed"] == 42))].copy()
    lab["detected_pct"] = np.where(lab["group"] == "BENIGN",
                                   lab["fp"] / lab["n"] * 100, lab["tp"] / lab["n"] * 100).round(2)
    lab = lab.pivot_table(index=["group", "model"], columns="experiment",
                          values=["n", "detected_pct"], aggfunc="first")
    lab.columns = [f"{a}_{b}" for a, b in lab.columns]
    lab.reset_index().rename(columns={"group": "label"}).to_csv(
        args.exp_dir / "leakage_per_attack.csv", index=False)

    conds = [c for c in ["random_split_all_test", "random_split_friday_only", "time_block_split",
                         "train_mon_thu_test_friday"] if c in set(leak["condition"])]
    plot_conditions(leak, conds, "condition",
                    [("f1", "F1"), ("recall", "Recall"), ("false_positive_rate", "FPR (%)")],
                    "Leakage check: random split vs splits that keep test traffic away from "
                    "training traffic",
                    args.fig_dir / "leakage_comparison.png",
                    {"random_split_all_test": "Random split (3 seeds)",
                     "random_split_friday_only": "Random split, Friday flows",
                     "time_block_split": "Time-block split",
                     "train_mon_thu_test_friday": "Train Mon-Thu, test Friday"})

    pd.set_option("display.width", 220)
    show = seed_summary[seed_summary["eval_split"] == "test"]
    print(show[["model", "precision_mean", "precision_std", "recall_mean", "recall_std",
                "f1_mean", "f1_std", "false_positive_rate_mean", "false_positive_rate_std",
                "n_seeds"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
