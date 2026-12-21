"""Generate Markdown and LaTeX summary tables from completed experiment runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd


def _df_to_markdown(df: pd.DataFrame, columns: Sequence[str] | None = None) -> str:
    cols = [c for c in (columns or df.columns) if c in df.columns]
    if not cols:
        return ""
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df[cols].iterrows():
        formatted = []
        for c in cols:
            val = row[c]
            if pd.isna(val):
                formatted.append("N/A")
            elif isinstance(val, float):
                formatted.append(f"{val:.4f}")
            else:
                formatted.append(str(val))
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def _df_to_latex(df: pd.DataFrame, caption: str, label: str, columns: Sequence[str] | None = None) -> str:
    cols = [c for c in (columns or df.columns) if c in df.columns]
    if not cols:
        return ""
    align = "l" + "r" * (len(cols) - 1)
    escaped_cols = [c.replace("_", "\\_") for c in cols]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\hline",
        " & ".join(escaped_cols) + " \\\\",
        "\\hline",
    ]
    for _, row in df[cols].iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                vals.append("N/A")
            elif isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v).replace("_", "\\_"))
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def _resolve_csv(path_or_dir: str, filename: str) -> Path:
    p = Path(path_or_dir)
    return p if p.is_file() else p / filename


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Generate Markdown & LaTeX tables from results")
    parser.add_argument("--output-dir", required=True, help="Directory to write generated tables")
    parser.add_argument("--exp01", default=None, help="EXP01 run dir or baseline_metrics.csv")
    parser.add_argument("--exp02", default=None, help="EXP02 run dir or category_metrics.csv")
    parser.add_argument("--exp06", default=None, help="EXP06 run dir or ablation_metrics.csv")
    parser.add_argument("--exp07", default=None, help="EXP07 run dir or final_test_metrics.csv")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_sections: list[str] = ["# Experiment Summary Tables"]
    tex_sections: list[str] = []

    specs = (
        (
            args.exp01,
            "baseline_metrics.csv",
            "EXP01: Baseline Judge Rubric Comparison",
            "tab:exp01_baselines",
            ["rubric_id", "accuracy", "macro_f1", "recall", "cohen_kappa", "invalid_output_rate"],
        ),
        (
            args.exp02,
            "category_metrics.csv",
            "EXP02: Per-Category Reliability Breakdown",
            "tab:exp02_categories",
            ["rubric_id", "category", "eligible", "n_total", "macro_f1", "precision", "recall"],
        ),
        (
            args.exp06,
            "ablation_metrics.csv",
            "EXP06: Ablation Study (Variants A-F)",
            "tab:exp06_ablation",
            ["variant", "objectives", "structured_criteria", "val_f1", "val_f2", "val_f3", "n_evaluations"],
        ),
        (
            args.exp07,
            "final_test_metrics.csv",
            "EXP07: Final Locked-Test Evaluation",
            "tab:exp07_final",
            ["split_name", "method", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "worst_group_macro_f1", "total_tokens"],
        ),
    )

    for src, fname, title, label, cols in specs:
        if not src:
            continue
        csv_path = _resolve_csv(src, fname)
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        md_sections.append(f"\n## {title}\n\n" + _df_to_markdown(df, cols))
        tex_sections.append(_df_to_latex(df, title, label, cols))

    md_path = out_dir / "tables.md"
    tex_path = out_dir / "tables.tex"
    md_path.write_text("\n".join(md_sections) + "\n", encoding="utf-8")
    tex_path.write_text("\n\n".join(tex_sections) + "\n", encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    main()
