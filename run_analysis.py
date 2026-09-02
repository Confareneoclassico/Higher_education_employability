"""
run_analysis.py — single driver for all four analyses (final).

Usage:
    python run_analysis.py --subset global
    python run_analysis.py --subset anglo_saxon
    python run_analysis.py --subset continental
    python run_analysis.py --subset funding
    python run_analysis.py --subset global --n 64                      # smoke test
    python run_analysis.py --subset global --n 64 --legacy-imputation  # attribution

Output tagging: non-default sample sizes get an _n{N} suffix and legacy runs
a _legacy suffix, so diagnostics can never overwrite canonical outputs.
Canonical = untagged full runs on the repaired dataset with the fixed
(default) imputation path.

A data-quality gate runs after loading: corruption indicators (malformed
rank2022, suspicious country values from row-shift damage) stop the run
unless --allow-data-warnings is passed. Legacy attribution runs on the
unrepaired dataset therefore need that flag.
"""

import argparse

import numpy as np
import pandas as pd

import he_gsa_core
from he_gsa_core import (
    DATA_DIR, OUTPUT_DIR,
    FEATURE_NAMES_COST, FEATURE_NAMES_FUNDING, FIGURES_DIR,
    ensure_figures_dir, generate_sobol_samples,
    load_cost_data, load_funding_data,
    filter_anglo_saxon, filter_continental, prepare_funding,
    report_data_quality, data_quality_gate,
    run_monte_carlo, evaluate_model, rf_sensitivity, sobol_convergence,
    plot_histogram, plot_sobol_bars, plot_comparison,
)
from SALib.sample.sobol import sample as saltelli_sample

CONFIGS = {
    "global": dict(data="data_with_absolute_costs_fixed.csv", loader=load_cost_data,
                   subset_fn=None, mode="cost", dims=18,
                   names=FEATURE_NAMES_COST, kendall=True, hist_color="skyblue"),
    "anglo_saxon": dict(data="data_with_absolute_costs_fixed.csv", loader=load_cost_data,
                        subset_fn=filter_anglo_saxon, mode="cost", dims=18,
                        names=FEATURE_NAMES_COST, kendall=False, hist_color="skyblue"),
    "continental": dict(data="data_with_absolute_costs_fixed.csv", loader=load_cost_data,
                        subset_fn=filter_continental, mode="cost", dims=18,
                        names=FEATURE_NAMES_COST, kendall=False, hist_color="skyblue"),
    "funding": dict(data="data_with_absolute_costs_fixed.csv", loader=load_funding_data,
                    subset_fn=prepare_funding, mode="funding", dims=12,
                    names=FEATURE_NAMES_FUNDING, kendall=False, hist_color="lightgreen"),
}

DEFAULT_N = 2 ** 13


def power_of_two(value):
    n = int(value)
    if n < 2 or (n & (n - 1)) != 0:
        raise argparse.ArgumentTypeError("--n must be a power of two (>= 2)")
    return n


def print_stats(label, values):
    print(f"\n{label} correlation statistics:")
    print(f"Mean correlation: {np.mean(values):.4f}")
    print(f"Std correlation:  {np.std(values):.4f}")
    print(f"Min correlation:  {np.min(values):.4f}")
    print(f"Max correlation:  {np.max(values):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Cost-employability GSA driver")
    parser.add_argument("--subset", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--n", type=power_of_two, default=DEFAULT_N,
                        help="Base sample size, power of two (default 8192)")
    parser.add_argument("--legacy-imputation", action="store_true",
                        help="DIAGNOSTIC ONLY: reproduce the pre-fix stale-value "
                             "imputation semantics; outputs get a _legacy suffix.")
    parser.add_argument("--allow-data-warnings", action="store_true",
                        help="Proceed despite data corruption indicators "
                             "(diagnostic runs only).")
    args = parser.parse_args()

    subset, n = args.subset, args.n
    cfg = CONFIGS[subset]

    subset_tag = subset
    if n != DEFAULT_N:
        subset_tag += f"_n{n}"
    if args.legacy_imputation:
        he_gsa_core.LEGACY_IMPUTATION = True
        subset_tag += "_legacy"
        print("\n*** LEGACY IMPUTATION MODE — diagnostic only, "
              "never use these outputs for publication ***")

    ensure_figures_dir()
    df = cfg["loader"](DATA_DIR / cfg["data"])
    findings = report_data_quality(df)
    data_quality_gate(findings, allow=args.allow_data_warnings)
    if cfg["subset_fn"] is not None:
        df = cfg["subset_fn"](df)
    print(f"\n{'=' * 70}\nSUBSET: {subset_tag} | institutions: {len(df)} | n = {n}\n{'=' * 70}")

    outputs = ["pearson"] + (["kendall"] if cfg["kendall"] else [])

    # ----- Stage A: plain-QMC Monte Carlo ---------------------------------
    print("\nStage A — Monte Carlo simulation")
    samples = generate_sobol_samples(cfg["dims"], n)
    X_inputs, vectors = run_monte_carlo(df, samples, mode=cfg["mode"],
                                        compute_kendall=cfg["kendall"])
    pd.DataFrame(X_inputs).to_csv(OUTPUT_DIR / f"input_params_{subset_tag}.csv", index=False)

    rf_by_output = {}
    for out in outputs:
        pd.DataFrame(vectors[out]).to_csv(
            OUTPUT_DIR / f"{subset_tag}_{out}_correlation_values.csv", index=False)
        rf_by_output[out] = rf_sensitivity(X_inputs, vectors[out], cfg["names"])
        rf_by_output[out].to_csv(
            OUTPUT_DIR / f"random_forest_sensitivity_{subset_tag}_{out}.csv", index=False)
        print(f"\nRandom Forest sensitivity ({subset_tag}, {out}):")
        print(rf_by_output[out].to_string(index=False))
        print_stats(f"{subset_tag} / {out}", vectors[out])
        plot_histogram(vectors[out],
                       f"Distribution of {out.capitalize()} correlation values — {subset_tag}",
                       FIGURES_DIR / f"output_distribution_{subset_tag}_{out}.png",
                       color=cfg["hist_color"])

    # ----- Stage B: SALib Saltelli design, evaluated once -----------------
    problem = {"num_vars": cfg["dims"], "names": cfg["names"],
               "bounds": [[0, 1] for _ in range(cfg["dims"])]}
    X_saltelli = saltelli_sample(problem, n, calc_second_order=True, scramble=False)
    print(f"\nStage B — Sobol' analysis: {len(X_saltelli)} model evaluations "
          f"(single pass for {len(outputs)} output(s))")
    Y_all = evaluate_model(X_saltelli, df, mode=cfg["mode"],
                           compute_kendall=cfg["kendall"])

    for out in outputs:
        _, sobol_df = sobol_convergence(problem, Y_all[out], min(64, n), n,
                                        subset_tag, out)
        sobol_df.to_csv(OUTPUT_DIR / f"sobol_sensitivity_{subset_tag}_{out}.csv", index=False)
        plot_sobol_bars(sobol_df,
                        f"{FIGURES_DIR}/sobol_sensitivity_{subset_tag}_{out}.png")
        plot_comparison(rf_by_output[out], sobol_df,
                        f"{FIGURES_DIR}/sensitivity_comparison_{subset_tag}_{out}.png")
        print(f"\nSobol sensitivity results ({subset_tag}, {out}):")
        print(sobol_df.to_string(index=False,
                                 formatters={c: "{:.4f}".format
                                             for c in ["S1", "S1_conf", "ST", "ST_conf"]}))

    print(f"\n{subset_tag} analysis complete.")


if __name__ == "__main__":
    main()