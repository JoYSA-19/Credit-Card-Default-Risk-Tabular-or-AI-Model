"""Publication-ready matplotlib/seaborn figures for credit-default evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.ingest import REPO_ROOT


MODEL_ORDER = ("logistic_regression", "mlp", "xgboost", "tabpfn_v2")
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "mlp": "MLP (Yeh & Lien)",
    "xgboost": "XGBoost",
    "tabpfn_v2": "TabPFN v2",
}
MODEL_COLORS = {
    "logistic_regression": "#0072B2",
    "mlp": "#D55E00",
    "xgboost": "#009E73",
    "tabpfn_v2": "#CC79A7",
}
MODEL_MARKERS = {
    "logistic_regression": "o",
    "mlp": "s",
    "xgboost": "^",
    "tabpfn_v2": "D",
}
BINARY_LABELS = {
    "recent_delinquency": "Recent Delinq.\n(PAY_0 >= 1)",
    "no_recent_delinquency": "No Recent Delinq.\n(PAY_0 <= 0)",
}
THREE_TIER_LABELS = {
    "never_delinquent": "Never Delinq.\n(max PAY <= 0)",
    "past_only_delinquent": "Past Only Delinq.\n(PAY_0<=0, past>=1)",
    "currently_delinquent": "Currently Delinq.\n(PAY_0 >= 1)",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })


def _ordered_models(present: pd.Series | list[str]) -> list[str]:
    present_set = set(present)
    return [m for m in MODEL_ORDER if m in present_set]


def plot_exp1_reliability_diagrams(
    metrics_dir: Path,
    figures_dir: Path,
) -> Path:
    """Plot 10-bin reliability diagrams (Raw vs. Platt) with bin count histograms."""
    bins_df = pd.read_csv(metrics_dir / "exp1_reliability_bins.csv")
    overall_df = pd.read_csv(metrics_dir / "exp1_overall_metrics.csv")
    models = _ordered_models(bins_df["model"].unique())
    n_models = len(models)

    fig, axes = plt.subplots(
        2,
        n_models,
        figsize=(4.6 * n_models, 6.2),
        gridspec_kw={"height_ratios": [3.2, 1.1]},
        squeeze=False,
    )

    for col_idx, model in enumerate(models):
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]
        ax_top.plot([0, 1], [0, 1], linestyle="--", color="#555555", lw=1.2, label="Perfect")

        for variant, ls, alpha in (("raw", "-", 0.95), ("platt", "--", 0.9)):
            sub = bins_df[(bins_df["model"] == model) & (bins_df["variant"] == variant)]
            valid = sub.dropna(subset=["mean_pred_pd", "obs_default_rate"])
            m_row = overall_df[
                (overall_df["model"] == model) & (overall_df["variant"] == variant)
            ].iloc[0]
            label = (
                f"{variant.capitalize()} "
                f"(ECE={m_row['ece']:.3f}, Brier={m_row['brier_score']:.3f})"
            )
            ax_top.plot(
                valid["mean_pred_pd"],
                valid["obs_default_rate"],
                marker=MODEL_MARKERS[model],
                linestyle=ls,
                color=MODEL_COLORS[model] if variant == "raw" else "#222222",
                lw=2.0,
                markersize=5,
                alpha=alpha,
                label=label,
            )

        raw_bins = bins_df[(bins_df["model"] == model) & (bins_df["variant"] == "raw")]
        platt_bins = bins_df[(bins_df["model"] == model) & (bins_df["variant"] == "platt")]
        centers = 0.5 * (raw_bins["bin_lower"] + raw_bins["bin_upper"])
        width = 0.038
        ax_bot.bar(
            centers - width / 2,
            raw_bins["n"],
            width=width,
            color=MODEL_COLORS[model],
            alpha=0.8,
            label="Raw count",
        )
        ax_bot.bar(
            centers + width / 2,
            platt_bins["n"],
            width=width,
            color="#444444",
            alpha=0.55,
            label="Platt count",
        )

        ax_top.set_title(MODEL_LABELS[model])
        ax_top.set_xlim(0.0, 1.0)
        ax_top.set_ylim(0.0, 1.0)
        ax_top.set_ylabel("Observed Default Rate" if col_idx == 0 else "")
        ax_top.legend(loc="upper left", frameon=True, fontsize=7.8)

        ax_bot.set_xlim(0.0, 1.0)
        ax_bot.set_xlabel("Mean Predicted PD")
        ax_bot.set_ylabel("Count" if col_idx == 0 else "")
        if col_idx == 0:
            ax_bot.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.suptitle(
        "Exp 1 (n=2,000, Test n=6,000): Reliability Diagrams — Raw vs. Platt Recalibration",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = figures_dir / "exp1_reliability_diagrams.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exp1_metrics_comparison(
    metrics_dir: Path,
    figures_dir: Path,
) -> Path:
    """Plot Exp 1 discrimination and calibration bar comparisons (Raw vs. Platt)."""
    df = pd.read_csv(metrics_dir / "exp1_overall_metrics.csv")
    df = df[df["variant"].isin(["raw", "platt"])].copy()
    models = _ordered_models(df["model"].unique())

    panels = [
        ("auroc", "AUROC (Higher Better)", None),
        ("pr_auc", "PR-AUC (Higher Better)", None),
        ("brier_score", "Brier Score (Lower Better)", None),
        ("ece", "ECE, 10-bin (Lower Better)", None),
        ("eo_ratio", "Expected / Actual Ratio (Ideal = 1.0)", 1.0),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.2))
    x = np.arange(len(models))
    bar_w = 0.36

    for ax, (col, title, ref_val) in zip(axes, panels):
        raw_vals = [
            float(df[(df["model"] == m) & (df["variant"] == "raw")][col].iloc[0])
            for m in models
        ]
        platt_vals = [
            float(df[(df["model"] == m) & (df["variant"] == "platt")][col].iloc[0])
            for m in models
        ]
        bars_r = ax.bar(x - bar_w / 2, raw_vals, width=bar_w, color="#4C72B0", label="Raw")
        bars_p = ax.bar(
            x + bar_w / 2, platt_vals, width=bar_w, color="#DD8452", label="+ Platt (val)"
        )
        if ref_val is not None:
            ax.axhline(ref_val, linestyle="--", color="#333333", lw=1.1)

        for bar in (*bars_r, *bars_p):
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.7),
            )

        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m].replace(" (Yeh & Lien)", "\n(MLP)") for m in models])
        ymax = max(max(raw_vals), max(platt_vals))
        ymin = 0.5 if col == "auroc" else 0.0
        ax.set_ylim(ymin, ymax * 1.18)

    axes[0].legend(loc="upper left", frameon=True)
    fig.suptitle(
        "Exp 1 Primary Benchmark (n_train=2,000): Discrimination & Calibration Comparison",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = figures_dir / "exp1_metrics_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exp1_subgroup_calibration_el(
    metrics_dir: Path,
    figures_dir: Path,
) -> Path:
    """Plot delinquency subgroup calibration (E/O, Obs vs Pred) and Expected Loss error."""
    bin_df = pd.read_csv(metrics_dir / "exp1_subgroups_binary.csv")
    tier_df = pd.read_csv(metrics_dir / "exp1_subgroups_three_tier.csv")
    models = _ordered_models(bin_df["model"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    # Panel A: Binary subgroups Observed vs Predicted PD (Raw & Platt)
    ax_a = axes[0, 0]
    bin_order = ["no_recent_delinquency", "recent_delinquency"]
    x_bin = np.arange(len(bin_order))
    obs_rates = [
        float(
            bin_df[
                (bin_df["subgroup"] == sg) & (bin_df["variant"] == "raw")
            ]["obs_default_rate"].iloc[0]
        )
        for sg in bin_order
    ]
    n_offsets = len(models) * 2 + 1
    total_width = 0.78
    w = total_width / n_offsets
    start = -total_width / 2 + w / 2

    ax_a.bar(
        x_bin + start,
        obs_rates,
        width=w,
        color="#222222",
        label="Observed Default Rate",
    )
    slot = 1
    for model in models:
        for variant, hatch, alpha in (("raw", "", 0.88), ("platt", "//", 0.55)):
            vals = [
                float(
                    bin_df[
                        (bin_df["model"] == model)
                        & (bin_df["variant"] == variant)
                        & (bin_df["subgroup"] == sg)
                    ]["mean_pred_pd"].iloc[0]
                )
                for sg in bin_order
            ]
            ax_a.bar(
                x_bin + start + slot * w,
                vals,
                width=w,
                color=MODEL_COLORS[model],
                hatch=hatch,
                alpha=alpha,
                edgecolor="#222222" if hatch else "none",
                label=f"{MODEL_LABELS[model]} ({variant})",
            )
            slot += 1
    ax_a.set_xticks(x_bin)
    ax_a.set_xticklabels([BINARY_LABELS[s] for s in bin_order])
    ax_a.set_ylabel("Default Rate / Mean Predicted PD")
    ax_a.set_title("Binary Delinquency Subgroups: Observed vs. Predicted PD")
    ax_a.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True)

    # Panel B: Binary subgroups EL Error (%) for BILL_AMT1 vs LIMIT_BAL (Raw vs Platt)
    ax_b = axes[0, 1]
    x_m = np.arange(len(models))
    sub_w = 0.19
    configs_b = [
        ("recent_delinquency", "raw", "el_pct_error_bill", "Delinq. Raw (BILL_AMT1)", 0, ""),
        ("recent_delinquency", "platt", "el_pct_error_bill", "Delinq. Platt (BILL_AMT1)", 1, "//"),
        ("no_recent_delinquency", "raw", "el_pct_error_bill", "No-Delinq. Raw (BILL_AMT1)", 2, ""),
        ("no_recent_delinquency", "platt", "el_pct_error_bill", "No-Delinq. Platt (BILL_AMT1)", 3, "//"),
    ]
    colors_b = ["#D55E00", "#E69F00", "#0072B2", "#56B4E9"]
    for idx, (sg, var, col, lbl, pos, hatch) in enumerate(configs_b):
        vals = [
            float(
                bin_df[
                    (bin_df["model"] == m)
                    & (bin_df["variant"] == var)
                    & (bin_df["subgroup"] == sg)
                ][col].iloc[0]
            )
            for m in models
        ]
        ax_b.bar(
            x_m + (pos - 1.5) * sub_w,
            vals,
            width=sub_w,
            color=colors_b[idx],
            hatch=hatch,
            edgecolor="#222222" if hatch else "none",
            label=lbl,
        )
    ax_b.axhline(0.0, linestyle="--", color="#333333", lw=1.0)
    ax_b.set_xticks(x_m)
    ax_b.set_xticklabels([MODEL_LABELS[m] for m in models])
    ax_b.set_ylabel("EL Error (%) vs. Realized Loss")
    ax_b.set_title("Binary Subgroups: Expected Loss Error % (EAD = max(BILL_AMT1, 0))")
    ax_b.legend(loc="best", fontsize=7.8, frameon=True)

    # Panel C: 3-Tier Subgroups E/O Ratio (Raw vs Platt)
    ax_c = axes[1, 0]
    tier_order = ["never_delinquent", "past_only_delinquent", "currently_delinquent"]
    x_t = np.arange(len(tier_order))
    n_bars_c = len(models) * 2
    w_c = 0.76 / n_bars_c
    start_c = -0.76 / 2 + w_c / 2
    slot = 0
    for model in models:
        for variant, hatch, alpha in (("raw", "", 0.9), ("platt", "//", 0.55)):
            vals = [
                float(
                    tier_df[
                        (tier_df["model"] == model)
                        & (tier_df["variant"] == variant)
                        & (tier_df["subgroup"] == sg)
                    ]["eo_ratio"].iloc[0]
                )
                for sg in tier_order
            ]
            ax_c.bar(
                x_t + start_c + slot * w_c,
                vals,
                width=w_c,
                color=MODEL_COLORS[model],
                hatch=hatch,
                alpha=alpha,
                edgecolor="#222222" if hatch else "none",
                label=f"{MODEL_LABELS[model]} ({variant})",
            )
            slot += 1
    ax_c.axhline(1.0, linestyle="--", color="#222222", lw=1.2, label="Ideal E/O = 1.0")
    ax_c.set_xticks(x_t)
    ax_c.set_xticklabels([THREE_TIER_LABELS[s] for s in tier_order])
    ax_c.set_ylabel("Expected / Observed Default Ratio (E/O)")
    ax_c.set_title("3-Tier Delinquency Subgroups: Calibration E/O Ratio")
    ax_c.legend(loc="upper right", fontsize=7.5, ncol=2, frameon=True)

    # Panel D: 3-Tier Subgroups EL Error % (Primary BILL_AMT1 vs Secondary LIMIT_BAL, Platt)
    ax_d = axes[1, 1]
    slot = 0
    for model in models:
        for col, ls_hatch, alpha, tag in (
            ("el_pct_error_bill", "", 0.88, "Raw BILL_AMT1"),
            ("el_pct_error_limit", "..", 0.55, "Raw LIMIT_BAL"),
        ):
            vals = [
                float(
                    tier_df[
                        (tier_df["model"] == model)
                        & (tier_df["variant"] == "raw")
                        & (tier_df["subgroup"] == sg)
                    ][col].iloc[0]
                )
                for sg in tier_order
            ]
            ax_d.bar(
                x_t + start_c + slot * w_c,
                vals,
                width=w_c,
                color=MODEL_COLORS[model],
                hatch=ls_hatch,
                alpha=alpha,
                edgecolor="#222222" if ls_hatch else "none",
                label=f"{MODEL_LABELS[model]} ({tag})",
            )
            slot += 1
    ax_d.axhline(0.0, linestyle="--", color="#222222", lw=1.1)
    ax_d.set_xticks(x_t)
    ax_d.set_xticklabels([THREE_TIER_LABELS[s] for s in tier_order])
    ax_d.set_ylabel("EL Error (%) vs. Realized Loss")
    ax_d.set_title("3-Tier Subgroups (Raw): EL Error % — BILL_AMT1 vs. LIMIT_BAL")
    ax_d.legend(loc="upper right", fontsize=7.5, ncol=2, frameon=True)

    fig.suptitle(
        "Exp 1 Risk Stratification & Illustrative Expected Loss (LGD = 0.80)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = figures_dir / "exp1_subgroup_calibration_el.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exp2_learning_curves(
    metrics_dir: Path,
    figures_dir: Path,
) -> Path:
    """Plot training-size sensitivity learning curves (n = 500 to 22,000)."""
    df = pd.read_csv(metrics_dir / "exp2_size_sensitivity.csv")
    models = _ordered_models(df["model"].unique())
    sizes = sorted(df["n_train"].unique().tolist())

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    panels = [
        ("auroc", "Test AUROC (Higher Better)"),
        ("brier_score", "Test Brier Score (Lower Better)"),
    ]

    for ax, (metric, title) in zip(axes, panels):
        for model in models:
            sub_raw = df[(df["model"] == model) & (df["variant"] == "raw")].sort_values("n_train")
            ax.plot(
                sub_raw["n_train"],
                sub_raw[metric],
                marker=MODEL_MARKERS[model],
                color=MODEL_COLORS[model],
                lw=2.2,
                markersize=6.5,
                label=f"{MODEL_LABELS[model]} (Raw)",
            )
            if metric == "brier_score":
                sub_platt = df[
                    (df["model"] == model) & (df["variant"] == "platt")
                ].sort_values("n_train")
                ax.plot(
                    sub_platt["n_train"],
                    sub_platt[metric],
                    marker=MODEL_MARKERS[model],
                    color=MODEL_COLORS[model],
                    linestyle="--",
                    lw=1.4,
                    markersize=4.5,
                    alpha=0.72,
                    label=f"{MODEL_LABELS[model]} (+ Platt)",
                )

        ax.axvline(10000, linestyle=":", color="#444444", lw=1.5)
        ylim = ax.get_ylim()
        y_pos = ylim[0] + 0.06 * (ylim[1] - ylim[0])
        ax.text(
            10400,
            y_pos,
            "TabPFN v2\n10k cap",
            fontsize=8.2,
            color="#333333",
            va="bottom",
        )
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s:,}" for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Training Set Size (n_train, log scale)")
        ax.set_ylabel(metric.replace("_", " ").upper())
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Exp 2 Training-Size Sensitivity (seed=42, Frozen Test Set n=6,000)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = figures_dir / "exp2_learning_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exp3_robustness(
    metrics_dir: Path,
    figures_dir: Path,
) -> Path:
    """Plot 5-seed robustness distributions (Mean +/- Std & per-seed points)."""
    runs_df = pd.read_csv(metrics_dir / "exp3_robustness_runs.csv")
    summary_df = pd.read_csv(metrics_dir / "exp3_robustness_summary.csv")
    models = _ordered_models(runs_df["model"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    panels = [
        ("auroc", "AUROC (5 Seeds, Mean +/- Std)", None),
        ("brier_score", "Brier Score (5 Seeds, Mean +/- Std)", None),
        ("eo_ratio", "E/O Ratio (5 Seeds, Ideal = 1.0)", 1.0),
    ]

    x = np.arange(len(models))
    offsets = {"raw": -0.16, "platt": 0.16}
    styles = {
        "raw": {"fmt": "o", "alpha": 0.95, "label": "Raw"},
        "platt": {"fmt": "s", "alpha": 0.7, "label": "+ Platt (val)"},
    }

    for ax_idx, (ax, (metric, title, ref_val)) in enumerate(zip(axes, panels)):
        for variant in ("raw", "platt"):
            off = offsets[variant]
            st = styles[variant]
            means = []
            stds = []
            for m_idx, model in enumerate(models):
                s_row = summary_df[
                    (summary_df["model"] == model) & (summary_df["variant"] == variant)
                ].iloc[0]
                means.append(float(s_row[f"{metric}_mean"]))
                stds.append(float(s_row[f"{metric}_std"]))

                seed_vals = runs_df[
                    (runs_df["model"] == model) & (runs_df["variant"] == variant)
                ][metric].to_numpy()
                jitter = np.linspace(-0.04, 0.04, len(seed_vals))
                ax.scatter(
                    np.full_like(seed_vals, m_idx + off, dtype=float) + jitter,
                    seed_vals,
                    color=MODEL_COLORS[model],
                    alpha=0.38,
                    s=28,
                    zorder=2,
                )

            ax.errorbar(
                x + off,
                means,
                yerr=stds,
                fmt=st["fmt"],
                color="#222222" if variant == "platt" else "#111111",
                mfc="#DD8452" if variant == "platt" else "#4C72B0",
                mec="#222222",
                ecolor="#222222",
                elinewidth=1.6,
                capsize=4,
                markersize=7,
                linestyle="none",
                alpha=st["alpha"],
                label=st["label"],
                zorder=4,
            )

        if ref_val is not None:
            ax.axhline(ref_val, linestyle="--", color="#333333", lw=1.1)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in models])
        if ax_idx == 0:
            ax.legend(loc="lower right", frameon=True)

    fig.suptitle(
        "Exp 3 Multi-Seed Robustness (n_train=2,000 across Seeds 42, 101, 202, 303, 404)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = figures_dir / "exp3_robustness.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    metrics_dir: Path = REPO_ROOT / "results/metrics",
    figures_dir: Path = REPO_ROOT / "results/figures",
) -> list[Path]:
    """Generate all benchmark figures from results/metrics/ CSV files."""
    _configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_exp1_reliability_diagrams(metrics_dir, figures_dir),
        plot_exp1_metrics_comparison(metrics_dir, figures_dir),
        plot_exp1_subgroup_calibration_el(metrics_dir, figures_dir),
        plot_exp2_learning_curves(metrics_dir, figures_dir),
        plot_exp3_robustness(metrics_dir, figures_dir),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-dir", type=Path, default=REPO_ROOT / "results/metrics"
    )
    parser.add_argument(
        "--figures-dir", type=Path, default=REPO_ROOT / "results/figures"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = generate_all_figures(
        metrics_dir=args.metrics_dir,
        figures_dir=args.figures_dir,
    )
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
