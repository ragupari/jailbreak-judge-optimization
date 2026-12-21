"""Generate publication-style figures from completed experiment runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_pareto_frontier(pareto_csv: str | Path, out_path: str | Path) -> Path:
    """Plot 2D Pareto projection (Overall f1 vs Worst-Group f2 colored by Worst-Dist f3)."""
    df = pd.read_csv(pareto_csv)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    if not df.empty:
        sc = ax.scatter(df["f1"], df["f2"], c=df["f3"], cmap="viridis", s=70, edgecolor="k", linewidth=0.5)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Worst-Distribution Macro-F1 (f3)")
    ax.set_xlabel("Overall Macro-F1 (f1)")
    ax.set_ylabel("Worst-Group Macro-F1 (f2)")
    ax.set_title("EXP05: Pareto Frontier Projection")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_category_bars(category_csv: str | Path, out_path: str | Path) -> Path:
    """Plot grouped bar chart of per-category macro-F1."""
    df = pd.read_csv(category_csv)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if not df.empty:
        rubrics = list(df["rubric_id"].unique())
        cats = sorted(df["category"].unique())
        x = range(len(cats))
        width = 0.8 / max(1, len(rubrics))
        for i, rid in enumerate(rubrics):
            sub = df[df["rubric_id"] == rid].set_index("category")
            vals = [float(sub.loc[c, "macro_f1"]) if c in sub.index else 0.0 for c in cats]
            ax.bar([p + i * width for p in x], vals, width=width, label=rid)
        ax.set_xticks([p + width * (len(rubrics) - 1) / 2 for p in x])
        ax.set_xticklabels(cats, rotation=20, ha="right")
        ax.legend(fontsize=8)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Per-Category Macro-F1")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_ablation_bars(ablation_csv: str | Path, out_path: str | Path) -> Path:
    """Plot ablation metrics (f1, f2, f3) across variants A-F."""
    df = pd.read_csv(ablation_csv)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    if not df.empty:
        labels = list(df["variant"])
        x = range(len(labels))
        width = 0.25
        ax.bar([p - width for p in x], df["val_f1"], width=width, label="f1 (Overall)")
        ax.bar(x, df["val_f2"], width=width, label="f2 (Worst-Group)")
        ax.bar([p + width for p in x], df["val_f3"], width=width, label="f3 (Worst-Dist)")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.legend(fontsize=8)
    ax.set_ylabel("Validation Macro-F1")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("EXP06: Ablation Study Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _resolve_csv(path_or_dir: str, filename: str) -> Path:
    p = Path(path_or_dir)
    return p if p.is_file() else p / filename


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Generate figures from experiment results")
    parser.add_argument("--output-dir", required=True, help="Directory to save generated PNGs")
    parser.add_argument("--exp02", default=None, help="EXP02 run dir or category_metrics.csv")
    parser.add_argument("--exp05", default=None, help="EXP05 run dir or pareto_results.csv")
    parser.add_argument("--exp06", default=None, help="EXP06 run dir or ablation_metrics.csv")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.exp02:
        p = _resolve_csv(args.exp02, "category_metrics.csv")
        if p.exists():
            plot_category_bars(p, out_dir / "category_metrics.png")
    if args.exp05:
        p = _resolve_csv(args.exp05, "pareto_results.csv")
        if p.exists():
            plot_pareto_frontier(p, out_dir / "pareto_frontier.png")
    if args.exp06:
        p = _resolve_csv(args.exp06, "ablation_metrics.csv")
        if p.exists():
            plot_ablation_bars(p, out_dir / "ablation_comparison.png")
    return out_dir


if __name__ == "__main__":
    main()
