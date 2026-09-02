"""
exclusion_violin_figures.py — SM Figures A1 / A6 / A10 (+ optional funding).

Violin plots of the per-simulation Pearson correlation grouped by the
'exclude one component' trigger, with printed per-category statistics that
verify the exclusion-effect sentences in Sections 4.1-4.2.

Primary mode (recommended) assembles the data directly from the pipeline
outputs of run_analysis.py:
    input_params_{subset}.csv                 (exclude_idx at column 12 for
                                               cost subsets, column 6 for funding)
    {subset}_pearson_correlation_values.csv

Usage:
    python exclusion_violin_figures.py --subset global
    python exclusion_violin_figures.py --subset all
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from he_gsa_core import OUTPUT_DIR

FIGURES_DIR = "./Figures"
DPI = 600            # print-quality; a vector PDF is saved alongside
DRAW_STRIP = True    # light point overlay on top of the violins
STRIP_MAX_POINTS = 3000  # subsample the overlay for legibility/file size

CATEGORIES = ["None", "erscore", "aoscore", "pescore", "ecscore", "gescore"]

ANALYSES = {
    "global": dict(
        inputs="input_params_global.csv",
        outputs="global_pearson_correlation_values.csv",
        exclude_col=12, legacy_output="output",
        label="Global sample", sm_figure="A1"),
    "anglo_saxon": dict(
        inputs="input_params_anglo_saxon.csv",
        outputs="anglo_saxon_pearson_correlation_values.csv",
        exclude_col=12, legacy_output="output_Anglo",
        label="Anglo-Saxon HEIs", sm_figure="A6"),
    "continental": dict(
        inputs="input_params_continental.csv",
        outputs="continental_pearson_correlation_values.csv",
        exclude_col=12, legacy_output="output_Europe",
        label="Continental European HEIs", sm_figure="A10"),
    "funding": dict(
        inputs="input_params_funding.csv",
        outputs="funding_pearson_correlation_values.csv",
        exclude_col=6, legacy_output=None,
        label="Public-funding analysis (European HEIs)", sm_figure="exploratory"),
}


def _read_csv_clean(path):
    """Read a CSV tolerating a UTF-8 BOM and stray header whitespace."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
    return df


def load_from_pipeline(subset):
    cfg = ANALYSES[subset]
    inputs_path = OUTPUT_DIR / cfg["inputs"]
    outputs_path = OUTPUT_DIR / cfg["outputs"]
    for f in (cfg["inputs"], cfg["outputs"]):
        if not os.path.exists(f):
            sys.exit(f"Missing pipeline file: {f} — run "
                     f"`python run_analysis.py --subset {subset}` first, "
                     f"or use --legacy-csv for the cost subsets.")
    inputs = _read_csv_clean(inputs_path)
    outputs = _read_csv_clean(outputs_path)
    exclude_idx = inputs.iloc[:, cfg["exclude_col"]].round().astype(int)
    y = outputs.iloc[:, 0].astype(float)
    assert len(exclude_idx) == len(y), (
        f"{subset}: input rows ({len(exclude_idx)}) != output rows ({len(y)})")
    return pd.DataFrame({"input": exclude_idx.to_numpy(), "output": y.to_numpy()})


def load_from_legacy(subset, legacy_path):
    cfg = ANALYSES[subset]
    df = _read_csv_clean(legacy_path)
    if cfg["legacy_output"] not in df.columns or "input" not in df.columns:
        sys.exit(f"Legacy CSV lacks required columns "
                 f"('input', '{cfg['legacy_output']}'); found: {list(df.columns)}")
    return pd.DataFrame({
        "input": df["input"].round().astype(int).to_numpy(),
        "output": df[cfg["legacy_output"]].astype(float).to_numpy(),
    })


def sanity_check(df, subset):
    found = sorted(df["input"].unique())
    assert found == list(range(6)), (
        f"{subset}: exclusion categories present are {found}, expected 0..5 — "
        f"wrong column selected?")
    counts = df.groupby("input").size()
    lo, hi = counts.min(), counts.max()
    n = len(df)
    # int(u*6)%6 on a balanced [0,1) sequence => near-equal cells
    assert lo > n / 12, (
        f"{subset}: severely unbalanced exclusion cells ({counts.to_dict()}) — "
        f"wrong column selected?")
    return counts


def print_claim_stats(df, subset):
    cfg = ANALYSES[subset]
    stats = (df.groupby("input")["output"]
               .agg(n="size", mean="mean", median="median", std="std")
               .reindex(range(6)))
    stats.index = CATEGORIES
    print(f"\n=== {cfg['label']} — SM Figure {cfg['sm_figure']} ===")
    print(stats.to_string(float_format=lambda v: f"{v:.4f}"))

    order_by_mean = stats["mean"].sort_values(ascending=False)
    print("Ranking by mean correlation (high -> low): "
          + " > ".join(order_by_mean.index))
    baseline = stats.loc["None", "mean"]
    above = [c for c in CATEGORIES if c != "None"
             and stats.loc[c, "mean"] > baseline]
    below = [c for c in CATEGORIES if c != "None"
             and stats.loc[c, "mean"] < baseline]
    print(f"vs 'None' baseline (mean {baseline:.4f}): "
          f"above -> {above or '(none)'} | below -> {below or '(none)'}")
    print("Use these names verbatim when revising the exclusion-effect "
          "sentences (Sections 4.1-4.2).")
    return stats


def plot_violin(df, subset):
    cfg = ANALYSES[subset]
    plt.figure(figsize=(12, 6))
    ax = sns.violinplot(
        data=df, x="input", y="output",
        hue="input", order=range(6), hue_order=range(6),
        palette="viridis", inner="quartile", legend=False,
    )
    if DRAW_STRIP:
        overlay = (df.sample(STRIP_MAX_POINTS, random_state=0)
                   if len(df) > STRIP_MAX_POINTS else df)
        sns.stripplot(data=overlay, x="input", y="output", order=range(6),
                      color="black", alpha=0.25, size=2, jitter=True, ax=ax)
    baseline = df.loc[df["input"] == 0, "output"].mean()
    ax.axhline(baseline, color="grey", linestyle="--", linewidth=1)
    ax.annotate("'None' baseline (mean)", xy=(0.99, baseline),
                xycoords=("axes fraction", "data"),
                xytext=(0, -3), textcoords="offset points",
                ha="right", va="top", fontsize=9, color="grey",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
    ax.set_xticks(range(6))
    ax.set_xticklabels(CATEGORIES)
    ax.set_xlabel("Excluded component")
    ax.set_ylabel("Pearson correlation (cost vs employability score)"
                  if subset != "funding"
                  else "Pearson correlation (public-funding share vs employability score)")
    ax.set_title(f"Correlation distribution by excluded component — {cfg['label']}")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    base = f"{FIGURES_DIR}/exclusion_violin_{subset}"
    plt.savefig(f"{base}.png", dpi=DPI, bbox_inches="tight")
    plt.savefig(f"{base}.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved {base}.png and {base}.pdf")


def run(subset, legacy_csv=None):
    df = (load_from_legacy(subset, legacy_csv) if legacy_csv
          else load_from_pipeline(subset))
    sanity_check(df, subset)
    print_claim_stats(df, subset)
    plot_violin(df, subset)


def main():
    parser = argparse.ArgumentParser(
        description="Exclusion-trigger violin figures (SM A1/A6/A10)")
    parser.add_argument("--subset", required=True,
                        choices=sorted(ANALYSES) + ["all"])
    parser.add_argument("--legacy-csv", default=None,
                        help="Tidy CSV with columns input/output/output_Anglo/"
                             "output_Europe (cost subsets only)")
    args = parser.parse_args()

    subsets = (["global", "anglo_saxon", "continental", "funding"]
               if args.subset == "all" else [args.subset])
    if args.legacy_csv and args.subset == "all":
        subsets = ["global", "anglo_saxon", "continental"]
        print("Legacy mode: funding skipped (see module docstring).")
    for s in subsets:
        run(s, legacy_csv=args.legacy_csv)


if __name__ == "__main__":
    main()
