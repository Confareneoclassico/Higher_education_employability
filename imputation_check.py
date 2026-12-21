"""
imputation_check.py — imputed vs non-imputed employability composite.

Every Stage A scenario of each analysis (the canonical unscrambled Sobol'
sequence, n = 8192) is evaluated twice:
  imputed    the canonical path of he_gsa_core: a missing component score is
             replaced by a value drawn uniformly between zero and the
             component's bound, one value per component and scenario;
  available  no imputation: components an institution does not report are
             dropped and the weights re-normalised over the remaining ones;
             institutions reporting none of the included components are left
             out of that scenario's correlation.

The missing-data treatment then acts as a binary factor crossed with the whole
design. For a factor with two equiprobable levels its first- and total-order
Sobol' indices follow exactly from the paired outputs:
  S_T  = (mean(y_imp) - mean(y_av))^2 / 4 / Var(y)
  ST_T = mean((y_imp - y_av)^2) / 4 / Var(y)
with Var(y) the variance of the pooled outputs. As a benchmark, the total-order
index of component exclusion in the same design is computed exactly over its
six equiprobable levels.

A vectorised implementation is used for speed. It is checked against
he_gsa_core's own per-sample functions on the first 64 scenarios of every
analysis before the full runs.

Usage:
    python imputation_check.py            # n = 8192, about two minutes
    python imputation_check.py --n 1024   # quicker check
Outputs in outputs/: imputation_check_summary.csv,
imputation_check_indices.csv and imputation_check_<analysis>.csv. As in
run_analysis.py, a non-default sample size adds an _n{N} suffix, so a quick
check never overwrites the canonical files.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

import he_gsa_core as core
from he_gsa_core import DATA_DIR, OUTPUT_DIR

DATA = DATA_DIR / "data_with_absolute_costs_fixed.csv"
COMPS = list(core.QS_COMPONENT_WEIGHTS.keys())
QSW = np.array([core.QS_COMPONENT_WEIGHTS[c] for c in COMPS])
IMAX = np.array([core.IMPUTATION_MAX[c] for c in COMPS])
TREATMENTS = ("imputed", "available")


def arrays(df, mode):
    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    A = {"Z": df[COMPS].apply(pd.to_numeric, errors="coerce").to_numpy(float)}
    if mode == "cost":
        A["tu"] = {(lv, st): (num(f"{lv}{st}_min_usd"), num(f"{lv}{st}_max_usd"))
                   for lv in core.DEGREE_LEVELS for st in core.STUDENT_TYPES}
        A["li"] = (num("absolute_col_usd_2023_min"), num("absolute_col_usd_2023_max"))
        A["ho"] = {h: (num(f"housing_{h}_min_usd"), num(f"housing_{h}_max_usd"))
                   for h in core.HOUSING_TYPES}
    else:
        A["y"] = num("pub_funding1")
    return A


def in_range(mn, mx, u):
    return np.where(np.isnan(mn) | np.isnan(mx), 0.0, mn + (mx - mn) * u)


def composite(Z, w_raw, mean_idx, excl_idx, imp_u, treatment):
    w = np.asarray(w_raw, float)
    if w.sum() > 0:
        tw = w.sum()
        w = w / tw if tw != 1.0 else w
    else:
        w = QSW.copy()                      # all-zero weights: QS defaults, as in he_gsa_core
    keep = np.ones(5, bool)
    ex = core.EXCLUDE_COMPONENTS[excl_idx]
    if ex:
        keep[[c.startswith(ex[:2]) for c in COMPS]] = False
    miss = np.isnan(Z)
    if treatment == "imputed":
        S = np.where(miss, IMAX * np.asarray(imp_u), Z)
        inc = np.broadcast_to(keep, Z.shape)
    else:
        S = np.where(miss, 0.0, Z)
        inc = keep & ~miss
    W = np.where(inc, w, 0.0)
    sw = W.sum(axis=1)
    with np.errstate(all="ignore"):
        if core.MEAN_TYPES[mean_idx] == "geometric":
            e = np.prod(np.where(inc, S ** w, 1.0), axis=1) ** (1.0 / sw)
        else:
            e = (S * W).sum(axis=1) / sw
    return np.where(sw > 0, e, np.nan) if treatment == "available" else e


def evaluate(A, s, mode, treatment, kendall=False, excl=None):
    if mode == "cost":
        d = core.decode_cost_sample(s)
        lv = core.DEGREE_LEVELS[d["degree_level_idx"]]
        st = core.STUDENT_TYPES[d["student_type_idx"]]
        x = (in_range(*A["tu"][(lv, st)], d["tuition_u"])
             + in_range(*A["li"], d["living_u"]) * 12
             + in_range(*A["ho"][core.HOUSING_TYPES[d["housing_type_idx"]]], d["housing_u"]))
    else:
        d = core.decode_funding_sample(s)
        x = A["y"]
    ex = d["exclude_idx"] if excl is None else excl
    e = composite(A["Z"], d["weights"], d["mean_type_idx"], ex, d["imputation_u"], treatment)
    ok = ~np.isnan(e)
    if kendall:
        t, _ = kendalltau(x[ok], e[ok])
        return (0.0 if np.isnan(t) else t), ok.sum()
    p = np.corrcoef(x[ok], e[ok])[0, 1]
    return (0.0 if np.isnan(p) else p), ok.sum()


DEFAULT_N = 2 ** 13


def power_of_two(value):
    n = int(value)
    if n < 2 or (n & (n - 1)) != 0:
        raise argparse.ArgumentTypeError("--n must be a power of two (>= 2)")
    return n


def main():
    ap = argparse.ArgumentParser(description="Imputed vs available-case composite, paired over the Stage A design")
    ap.add_argument("--n", type=power_of_two, default=DEFAULT_N,
                    help="Stage A sample size, power of two (default 8192)")
    n = ap.parse_args().n
    tag = "" if n == DEFAULT_N else f"_n{n}"

    core.ensure_dirs()
    cost = core.load_cost_data(DATA)
    analyses = {
        "global": (cost, "cost", 18, True),
        "anglo_saxon": (core.filter_anglo_saxon(cost), "cost", 18, False),
        "continental": (core.filter_continental(cost), "cost", 18, False),
        "funding": (core.prepare_funding(core.load_funding_data(DATA)), "funding", 12, False),
    }

    # 1. the vectorised path must reproduce he_gsa_core's canonical outputs
    for name, (df, mode, dim, _) in analyses.items():
        S = core.generate_sobol_samples(dim, 64)
        ref = np.array([(core.cost_correlations_for_sample(s, df)[0] if mode == "cost"
                         else core.funding_correlation_for_sample(s, df)[0])["pearson"] for s in S])
        A = arrays(df, mode)
        mine = np.array([evaluate(A, s, mode, "imputed")[0] for s in S])
        err = np.max(np.abs(mine - ref))
        print(f"check {name}: max |vectorised - he_gsa_core| = {err:.1e}")
        assert err < 1e-10, "vectorised model departs from he_gsa_core"

    # 2. paired design, and component exclusion evaluated at all six levels
    summary, indices = [], []
    for name, (df, mode, dim, with_kendall) in analyses.items():
        S = core.generate_sobol_samples(dim, n)
        A = arrays(df, mode)
        ex_col = 12 if mode == "cost" else 6
        own_ex = np.floor(S[:, ex_col] * 6).astype(int) % 6
        per_scenario = {}
        for out in (["pearson", "kendall"] if with_kendall else ["pearson"]):
            kd = out == "kendall"
            Y = np.empty((n, 2, 6))
            N = np.empty((n, 2))
            for k, s in enumerate(S):
                for j, tr in enumerate(TREATMENTS):
                    for lvl in range(6):
                        Y[k, j, lvl], cnt = evaluate(A, s, mode, tr, kd, lvl)
                        if lvl == own_ex[k]:
                            N[k, j] = cnt
            y = Y[np.arange(n)[:, None], np.arange(2)[None, :], own_ex[:, None]]   # (n, 2)
            yi, ya = y[:, 0], y[:, 1]
            V = np.var(y.ravel())
            indices.append({"analysis": name, "output": out,
                            "S_treatment": (yi.mean() - ya.mean()) ** 2 / 4 / V,
                            "ST_treatment": np.mean((yi - ya) ** 2) / 4 / V,
                            "ST_exclusion_same_design": np.mean(np.var(Y, axis=2)) / V})
            for tr, v in zip(TREATMENTS, (yi, ya)):
                summary.append({"analysis": name, "output": out, "treatment": tr,
                                "mean": v.mean(), "sd": v.std(), "min": v.min(), "max": v.max(),
                                "share_positive": (v > 0).mean(),
                                "institutions_mean": N[:, TREATMENTS.index(tr)].mean()})
                per_scenario[f"{out}_{tr}"] = v
            per_scenario["n_institutions_available"] = N[:, 1].astype(int)
        pd.DataFrame(per_scenario).to_csv(OUTPUT_DIR / f"imputation_check_{name}{tag}.csv", index=False)
        print(f"{name}: done")

    summary, indices = pd.DataFrame(summary), pd.DataFrame(indices)
    summary.to_csv(OUTPUT_DIR / f"imputation_check_summary{tag}.csv", index=False)
    indices.to_csv(OUTPUT_DIR / f"imputation_check_indices{tag}.csv", index=False)
    print("\nDistributions over the scenarios (uncertainty analysis):")
    print(summary.round(3).to_string(index=False))
    print("\nMissing-data treatment as a binary factor (sensitivity analysis):")
    print(indices.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
