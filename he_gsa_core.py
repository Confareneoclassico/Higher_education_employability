"""
he_gsa_core.py — shared core for the cost–employability GSA study.

Reproducibility notes:
- Unscrambled Sobol' sequences (scipy.stats.qmc / SALib) — deterministic.
- Random Forest and train/test split fixed at random_state=42.
- Parameter -> sample-column mapping is unchanged from the original scripts.
"""

import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cycler import cycler
from scipy.stats import qmc, kendalltau
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from SALib.analyze import sobol as sobol_analyze

warnings.filterwarnings("ignore")

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"
FIGURES_DIR = REPO_ROOT / "Figures"

# Diagnostic switch: when True, reproduces the pre-fix stale-value semantics
# EXACTLY. For A/B attribution only — NEVER for publication outputs.
# Set via run_analysis.py --legacy-imputation.
LEGACY_IMPUTATION = False

# ---------------------------------------------------------------------------
# Parameter space (order matters: it defines both the Sobol' sequence columns
# and the SALib problem definition — do not reorder).
# ---------------------------------------------------------------------------

FEATURE_NAMES_COST = [
    "tuition", "living", "housing",
    "student_type_idx", "degree_level_idx", "housing_type_idx",
    "mean_type_idx", "weights_er", "weights_ao",
    "weights_pe", "weights_ec", "weights_ge",
    "exclude_idx", "imputation_er", "imputation_ao",
    "imputation_pe", "imputation_ec", "imputation_ge",
]  # 18 dims

FEATURE_NAMES_FUNDING = [
    "mean_type_idx", "weights_er", "weights_ao",
    "weights_pe", "weights_ec", "weights_ge",
    "exclude_idx", "imputation_er", "imputation_ao",
    "imputation_pe", "imputation_ec", "imputation_ge",
]  # 12 dims

MEAN_TYPES = ["arithmetic", "geometric"]
EXCLUDE_COMPONENTS = [None, "erscore", "aoscore", "pescore", "ecscore", "gescore"]
HOUSING_TYPES = ["studio_city", "1br_suburb", "2br_suburb", "2br_city"]
STUDENT_TYPES = ["national", "international"]
DEGREE_LEVELS = ["bachelor", "master"]

# Default component weights used ONLY when all five sampled weights are exactly
# zero. This is NOT a dead branch: the unscrambled Sobol' sequence's first
# point is the all-zeros vector, so simulation 0 (plain-QMC stage) and the
# Saltelli rows derived from that base point fall through to these defaults.
# Historical values kept verbatim for reproducibility. NOTE: they differ from
# manuscript Table 1 (AO 0.25, EC 0.10 there); the discrepancy affects only
# those zero-weight evaluations and must not be "fixed" without a rerun.
QS_COMPONENT_WEIGHTS = {
    "erscore": 0.30,  # Employer Reputation
    "aoscore": 0.20,  # Alumni Outcomes            (Table 1 says 0.25)
    "pescore": 0.25,  # Partnerships with Employers
    "ecscore": 0.15,  # Employer-Student Connections (Table 1 says 0.10)
    "gescore": 0.10,  # Graduate Employment Rate
}

# Imputation upper bounds derived from the 2022 QS release (Supporting
# Material A1). Applied to ANY missing component score, at any rank.
IMPUTATION_MAX = {
    "erscore": 25.3,
    "aoscore": 24.5,
    "pescore": 43.6,
    "ecscore": 44.1,
    "gescore": 60.1,
}

ANGLO_SAXON_COUNTRIES = {"United Kingdom", "United States", "Canada", "Australia"}

CONTINENTAL_COUNTRIES = {
    "Austria", "Belgium", "Bulgaria", "Croatia", "Czech Republic", "Denmark",
    "Estonia", "Finland", "France", "Germany", "Greece", "Hungary", "Ireland",
    "Italy", "Latvia", "Lithuania", "Netherlands", "Norway", "Poland",
    "Portugal", "Romania", "Slovakia", "Slovenia", "Spain", "Sweden",
    "Switzerland",
}

# Documented in Supporting Material A2. The prepare_funding guard enforces
# data <-> SM agreement on the FILTERED subset.
FUNDING_COUNTRIES = {
    "Austria", "Czech Republic", "Denmark", "Estonia", "Finland", "France",
    "Ireland", "Latvia", "Lithuania", "Netherlands", "Portugal", "Romania",
    "Slovakia", "Sweden", "Switzerland", "United Kingdom",
}

# --- Data-quality patterns -------------------------------------------------
_RANK_FULLMATCH = r"\d+(=|\+)?|\d+-\d+"          # e.g. 80, 83=, 501+, 121-130
_SUSPICIOUS_COUNTRY_RE = r"[,()\d]|Universit|Institut|College|School"
# Legitimate country strings that contain commas/parentheses — extend as needed.
LEGIT_COUNTRY_EXCEPTIONS = {
    "China (Mainland)", "Iran, Islamic Republic of",
    "Hong Kong SAR", "Macau SAR", "Korea, Republic of",
}

# 18 distinguishable line styles for the convergence plots.
_markers = ["o", "v", "^", "<", ">", "s", "p", "P", "*",
            "h", "H", "D", "d", "X", "x", "+", "|", "_"]
_line_styles = (["-", "--", "-.", ":"] * 5)[:18]
_colors = plt.cm.tab20.colors[:18]
CUSTOM_CYCLER = cycler(color=_colors) + cycler(linestyle=_line_styles) + cycler(marker=_markers)


def ensure_dirs():
    for d in (OUTPUT_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

ensure_figures_dir = ensure_dirs  # backward-compatible alias


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def generate_sobol_samples(num_dimensions, num_samples):
    """Unscrambled Sobol' sequence; num_samples must be a power of two."""
    sampler = qmc.Sobol(d=num_dimensions, scramble=False)
    return sampler.random_base2(m=int(np.log2(num_samples)))


# ---------------------------------------------------------------------------
# Data loading, quality report and subset guards
# ---------------------------------------------------------------------------

_TUITION_COLS = [
    "bachelornational_min_usd", "bachelornational_max_usd", "bachelornational_avg_usd",
    "masternational_min_usd", "masternational_max_usd", "masternational_avg_usd",
    "bachelorinternational_min_usd", "bachelorinternational_max_usd", "bachelorinternational_avg_usd",
    "masterinternational_min_usd", "masterinternational_max_usd", "masterinternational_avg_usd",
]

_HOUSING_COLS = [
    "housing_studio_city_min_usd", "housing_studio_city_max_usd", "housing_studio_city_avg_usd",
    "housing_1br_suburb_min_usd", "housing_1br_suburb_max_usd", "housing_1br_suburb_avg_usd",
    "housing_2br_city_min_usd", "housing_2br_city_max_usd", "housing_2br_city_avg_usd",
    "housing_2br_suburb_min_usd", "housing_2br_suburb_max_usd", "housing_2br_suburb_avg_usd",
]

_EMPLOYABILITY_COLS = ["erscore", "aoscore", "pescore", "ecscore", "gescore"]


def load_cost_data(file_path):
    df = pd.read_csv(file_path)
    for col in _TUITION_COLS + _HOUSING_COLS + _EMPLOYABILITY_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_funding_data(file_path=DATA_DIR / "data_with_absolute_costs_fixed.csv"):
    """Funding analysis runs on the SAME dataset; only the score columns and
    the funding share need numeric coercion."""
    df = pd.read_csv(file_path)
    for col in _EMPLOYABILITY_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["pub_funding1"] = pd.to_numeric(df["pub_funding1"], errors="coerce")
    return df


def report_data_quality(df, verbose=False):
    """Print a data-quality report; return findings for gating.

    - per-component missing counts and rows missing >=1 of the five QS
      employability components (rank columns are deliberately NOT part of
      this count; feed these numbers into the SM A1 missingness section);
    - defect-reach rows: institutions where a present component follows a
      missing one in COLUMN order (erscore..gescore) — the population on
      which the corrected legacy imputation defect was active (319/549 in
      the 2022 dataset). Informational: this is a property of the release,
      not a data problem, and row order in the file is irrelevant to it;
    - corruption indicators: malformed rank2022 and suspicious country
      values, typical of row shifts caused by unquoted commas in
      institution names. These two sections alone drive the gate and the
      repair-complete criterion;
    - verbose only: the triage list of countries with <=2 institutions
      (singletons verified legitimate; kept as a regression check against
      future row-shift damage) and the full defect-reach row dump.
    """
    comps = _EMPLOYABILITY_COLS
    present = df[comps].notna()
    missing_counts = {c: int((~present[c]).sum()) for c in comps}
    rows_any_missing = int((~present).any(axis=1).sum())
    p = present.astype(int).values
    reach_mask = (p[:, 1:] > p[:, :-1]).any(axis=1)  # present follows missing, column order

    rank = df["rank2022"].astype(str).str.strip()
    malformed_mask = ~rank.str.fullmatch(_RANK_FULLMATCH).fillna(False)
    country = df["country"].astype(str).str.strip()
    susp_mask = ((~country.isin(LEGIT_COUNTRY_EXCEPTIONS))
                 & country.str.contains(_SUSPICIOUS_COUNTRY_RE, regex=True))
    counts = country.value_counts()
    rare_mask = country.isin(counts[counts <= 2].index)

    cols = ["institution", "country", "rank2022"]
    print("\n--- Data-quality report -------------------------------------------")
    print(f"rows: {len(df)}")
    print("missing per component: "
          + ", ".join(f"{c}={missing_counts[c]}" for c in comps))
    print(f"rows missing >=1 of the five employability components: {rows_any_missing} "
          "(rank columns not considered)")
    print(f"defect-reach rows (a present component follows a missing one, column order): "
          f"{int(reach_mask.sum())} — informational: population on which the corrected "
          "legacy imputation defect was active; not a data problem")
    if malformed_mask.any():
        print(f"\nCORRUPTION INDICATOR — malformed rank2022 "
              f"({int(malformed_mask.sum())} rows):")
        print(df.loc[malformed_mask, cols].to_string())
    if susp_mask.any():
        print(f"\nCORRUPTION INDICATOR — suspicious country values "
              f"({int(susp_mask.sum())} rows):")
        print(df.loc[susp_mask, cols].to_string())
    if verbose and rare_mask.any():
        print(f"\ntriage — countries with <=2 institutions "
              f"(singletons verified legitimate; regression check for row-shift damage):")
        print(df.loc[rare_mask, cols].to_string())
    if verbose and reach_mask.any():
        print("\ndefect-reach rows (informational):")
        print(df.loc[reach_mask, cols + comps].to_string())
    print("--- end of data-quality report ------------------------------------\n")

    return {"missing_counts": missing_counts,
            "rows_any_missing": rows_any_missing,
            "defect_reach_rows": int(reach_mask.sum()),
            "n_malformed_rank": int(malformed_mask.sum()),
            "n_suspicious_country": int(susp_mask.sum())}


def data_quality_gate(findings, allow=False):
    """Hard stop on definite corruption indicators unless explicitly allowed."""
    n_bad = findings["n_malformed_rank"] + findings["n_suspicious_country"]
    if n_bad and not allow:
        raise SystemExit(
            f"Data-quality gate: {n_bad} rows show corruption indicators (see "
            "report above). Repair the dataset before producing canonical "
            "outputs, or rerun with --allow-data-warnings for diagnostics only.")


def filter_anglo_saxon(df):
    sub = df.loc[df["country"].isin(ANGLO_SAXON_COUNTRIES)].reset_index(drop=True)
    found = set(sub["country"].unique())
    assert found == ANGLO_SAXON_COUNTRIES, (
        f"Anglo-Saxon subset mismatch — found {sorted(found)}, "
        f"expected {sorted(ANGLO_SAXON_COUNTRIES)}. Check country spellings.")
    print(f"Anglo-Saxon subset: {len(sub)} institutions from {sorted(found)}")
    return sub


def filter_continental(df):
    sub = df.loc[df["country"].isin(CONTINENTAL_COUNTRIES)].reset_index(drop=True)
    found = set(sub["country"].unique())
    missing = CONTINENTAL_COUNTRIES - found
    unexpected = found - CONTINENTAL_COUNTRIES
    assert not unexpected, f"Continental subset picked up unexpected countries: {sorted(unexpected)}"
    if missing:
        print(f"NOTE: Continental countries with no institutions in the data: {sorted(missing)}")
    assert len(sub) > 0, "Continental subset is empty — check country spellings."
    print(f"Continental European subset: {len(sub)} institutions from {len(found)} countries")
    return sub


def prepare_funding(df):
    """Filter to institutions with a valid public-funding share, then validate
    the SUBSET against the country list documented in SM A2."""
    sub = df.loc[df["pub_funding1"].notna()
                 & df["pub_funding1"].between(0, 1)].reset_index(drop=True)
    assert len(sub) > 0, "No rows with valid pub_funding1 in the dataset."
    found = set(sub["country"].unique())
    assert found == FUNDING_COUNTRIES, (
        "Funding subset countries differ from SM A2 — "
        f"only in data: {sorted(found - FUNDING_COUNTRIES)}; "
        f"only in SM: {sorted(FUNDING_COUNTRIES - found)}. "
        "If the data side is right, correct the SM A2 list (not this guard).")
    print(f"Public-funding subset: {len(sub)} institutions from {len(found)} countries; "
          f"share range {sub['pub_funding1'].min():.3f}-{sub['pub_funding1'].max():.3f}")
    return sub


# ---------------------------------------------------------------------------
# Cost and score calculators
# ---------------------------------------------------------------------------

def get_random_value_from_range(min_val, max_val, u):
    return min_val + (max_val - min_val) * u


def calculate_tuition_fee(row, student_type, degree_level, u):
    prefix = {"national": "national", "international": "international"}[student_type]
    level = {"bachelor": "bachelor", "master": "master"}[degree_level]
    min_val, max_val = row[f"{level}{prefix}_min_usd"], row[f"{level}{prefix}_max_usd"]
    if pd.isna(min_val) or pd.isna(max_val):
        return 0  # missing fee range contributes zero cost (historical behavior)
    return get_random_value_from_range(min_val, max_val, u)


def calculate_living_cost(row, u):
    min_val, max_val = row["absolute_col_usd_2023_min"], row["absolute_col_usd_2023_max"]
    if pd.isna(min_val) or pd.isna(max_val):
        return 0
    return get_random_value_from_range(min_val, max_val, u) * 12  # annual


def calculate_housing_cost(row, housing_type, u):
    col = {
        "studio_city": ("housing_studio_city_min_usd", "housing_studio_city_max_usd"),
        "1br_suburb": ("housing_1br_suburb_min_usd", "housing_1br_suburb_max_usd"),
        "2br_suburb": ("housing_2br_suburb_min_usd", "housing_2br_suburb_max_usd"),
        "2br_city": ("housing_2br_city_min_usd", "housing_2br_city_max_usd"),
    }[housing_type]
    min_val, max_val = row[col[0]], row[col[1]]
    if pd.isna(min_val) or pd.isna(max_val):
        return 0
    return get_random_value_from_range(min_val, max_val, u)


def calculate_employability_score(row, df_full, idx, mean_type="arithmetic",
                                  exclude_component=None, custom_weights=None,
                                  sobol_samples=None):
    """
    Weighted composite of the five QS components with uniform imputation of
    missing scores.

    Fixed path (default, canonical): observed vs imputed selected per
    component. Legacy path (LEGACY_IMPUTATION=True): exact reproduction of
    the historical defect, in which the most recent imputed value leaks into
    every subsequent observed component of the same call — active for
    319/549 institutions of the 2022 dataset. Attribution runs only.
    """
    scores, current_weights = [], []
    components = QS_COMPONENT_WEIGHTS

    if sum(custom_weights) > 0:
        total_weight = sum(custom_weights)
        weights = dict(zip(components.keys(), custom_weights))
        if total_weight != 1.0:
            weights = {k: v / total_weight for k, v in weights.items()}
    else:
        weights = components  # fires on all-zero weight rows (Sobol' zero point)

    stale_val, stale_bound = None, False  # legacy-mode state

    for i, (comp, weight) in enumerate(weights.items()):
        if exclude_component and comp.startswith(exclude_component[:2]):
            continue  # i keeps counting: each component retains sobol_samples[i]
        missing = pd.isna(df_full.loc[idx, comp])
        if missing:
            if sobol_samples is None or i >= len(sobol_samples):
                raise ValueError("Five Sobol samples must be provided for imputation.")
            imputed = get_random_value_from_range(0.0, IMPUTATION_MAX[comp],
                                                  sobol_samples[i])
        if LEGACY_IMPUTATION:
            if missing:
                stale_val, stale_bound = imputed, True
            scores.append(stale_val if stale_bound else df_full.loc[idx, comp])
        else:
            scores.append(imputed if missing else df_full.loc[idx, comp])
        current_weights.append(weight)

    if mean_type == "geometric":
        product = np.prod([s ** w for s, w in zip(scores, current_weights)])
        return product ** (1 / sum(current_weights))
    weighted_sum = sum(s * w for s, w in zip(scores, current_weights))
    return weighted_sum / sum(current_weights)


# ---------------------------------------------------------------------------
# Per-sample model: decode a [0,1]^d row and return correlation output(s)
# ---------------------------------------------------------------------------

def decode_cost_sample(s):
    return {
        "tuition_u": s[0], "living_u": s[1], "housing_u": s[2],
        "student_type_idx": int(s[3] * 2) % 2,
        "degree_level_idx": int(s[4] * 2) % 2,
        "housing_type_idx": int(s[5] * 4) % 4,
        "mean_type_idx": int(s[6] * len(MEAN_TYPES)) % len(MEAN_TYPES),
        "weights": s[7:12],
        "exclude_idx": int(s[12] * len(EXCLUDE_COMPONENTS)) % len(EXCLUDE_COMPONENTS),
        "imputation_u": s[13:18],
    }


def decode_funding_sample(s):
    return {
        "mean_type_idx": int(s[0] * len(MEAN_TYPES)) % len(MEAN_TYPES),
        "weights": s[1:6],
        "exclude_idx": int(s[6] * len(EXCLUDE_COMPONENTS)) % len(EXCLUDE_COMPONENTS),
        "imputation_u": s[7:12],
    }


def cost_correlations_for_sample(s, df, compute_kendall=False):
    d = decode_cost_sample(s)
    student_type = STUDENT_TYPES[d["student_type_idx"]]
    degree_level = DEGREE_LEVELS[d["degree_level_idx"]]
    housing_type = HOUSING_TYPES[d["housing_type_idx"]]
    mean_type = MEAN_TYPES[d["mean_type_idx"]]
    exclude = EXCLUDE_COMPONENTS[d["exclude_idx"]]

    costs, escores = [], []
    for uni_idx in range(len(df)):
        row = df.iloc[uni_idx]
        total_cost = (calculate_tuition_fee(row, student_type, degree_level, d["tuition_u"])
                      + calculate_living_cost(row, d["living_u"])
                      + calculate_housing_cost(row, housing_type, d["housing_u"]))
        costs.append(total_cost)
        escores.append(calculate_employability_score(
            row, df, uni_idx, mean_type=mean_type, custom_weights=d["weights"],
            exclude_component=exclude, sobol_samples=d["imputation_u"]))

    p = np.corrcoef(costs, escores)[0, 1]
    out = {"pearson": 0.0 if np.isnan(p) else p}
    if compute_kendall:
        kt, _ = kendalltau(costs, escores)
        out["kendall"] = 0.0 if np.isnan(kt) else kt
    return out, d


def funding_correlation_for_sample(s, df):
    d = decode_funding_sample(s)
    mean_type = MEAN_TYPES[d["mean_type_idx"]]
    exclude = EXCLUDE_COMPONENTS[d["exclude_idx"]]
    shares = df["pub_funding1"].to_numpy()

    escores = []
    for uni_idx in range(len(df)):
        escores.append(calculate_employability_score(
            df.iloc[uni_idx], df, uni_idx, mean_type=mean_type,
            custom_weights=d["weights"], exclude_component=exclude,
            sobol_samples=d["imputation_u"]))

    p = np.corrcoef(shares, escores)[0, 1]
    return {"pearson": 0.0 if np.isnan(p) else p}, d


# ---------------------------------------------------------------------------
# Stage A: plain-QMC Monte Carlo (output distributions + RF inputs)
# ---------------------------------------------------------------------------

def run_monte_carlo(df, samples, mode="cost", compute_kendall=False):
    input_rows = []
    vectors = {"pearson": []}
    if compute_kendall:
        vectors["kendall"] = []

    for i in range(len(samples)):
        if i % 128 == 0:
            print(f"Processing simulation {i}/{len(samples)}")
        s = samples[i]
        if mode == "cost":
            out, d = cost_correlations_for_sample(s, df, compute_kendall)
            input_rows.append([s[0], s[1], s[2],
                               d["student_type_idx"], d["degree_level_idx"], d["housing_type_idx"],
                               d["mean_type_idx"], *list(d["weights"]),
                               d["exclude_idx"], *list(s[13:18])])
        else:
            out, d = funding_correlation_for_sample(s, df)
            input_rows.append([d["mean_type_idx"], *list(d["weights"]),
                               d["exclude_idx"], *list(s[7:12])])
        for k, v in out.items():
            vectors[k].append(v)

    return np.array(input_rows), {k: np.array(v) for k, v in vectors.items()}


# ---------------------------------------------------------------------------
# Stage B: SALib Saltelli design — single evaluation pass for all outputs
# ---------------------------------------------------------------------------

def evaluate_model(X, df, mode="cost", compute_kendall=False):
    """One pass over the Saltelli matrix; returns every requested output vector."""
    vectors = {"pearson": []}
    if compute_kendall:
        vectors["kendall"] = []
    for isi in range(len(X)):
        if isi % 128 == 0:
            print(f"Processing Sobol sample {isi}/{len(X)}")
        if mode == "cost":
            out, _ = cost_correlations_for_sample(X[isi], df, compute_kendall)
        else:
            out, _ = funding_correlation_for_sample(X[isi], df)
        for k, v in out.items():
            vectors[k].append(v)
    return {k: np.array(v) for k, v in vectors.items()}


# ---------------------------------------------------------------------------
# Sensitivity analyses
# ---------------------------------------------------------------------------

def rf_sensitivity(X, y, feature_names):
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return (pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})
            .sort_values("Importance", ascending=False))


def sobol_convergence(problem, Y_full, min_samples, max_samples, subset_label, output_label):
    """Convergence of S1/ST over doubling sample sizes on a precomputed output
    vector; returns (sample_sizes, final indices DataFrame sorted by ST)."""
    multiplier = 2 * problem["num_vars"] + 2  # calc_second_order=True design
    sample_sizes = []
    s1_hist = {n: {"v": [], "c": []} for n in problem["names"]}
    st_hist = {n: {"v": [], "c": []} for n in problem["names"]}

    current = min_samples
    while current <= max_samples:
        print(f"Computing Sobol indices for sample size: {current}")
        Y = Y_full[: current * multiplier]
        idx = sobol_analyze.analyze(problem, Y, calc_second_order=True, print_to_console=False)
        sample_sizes.append(current)
        for i, name in enumerate(problem["names"]):
            s1_hist[name]["v"].append(idx["S1"][i])
            s1_hist[name]["c"].append(idx["S1_conf"][i])
            st_hist[name]["v"].append(idx["ST"][i])
            st_hist[name]["c"].append(idx["ST_conf"][i])
        current *= 2

    plt.rc("axes", prop_cycle=CUSTOM_CYCLER)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    for name in problem["names"]:
        ax1.errorbar(sample_sizes, s1_hist[name]["v"], yerr=s1_hist[name]["c"],
                     capsize=3, capthick=1, elinewidth=1, markersize=6,
                     markeredgewidth=1, label=name)
        ax2.errorbar(sample_sizes, st_hist[name]["v"], yerr=st_hist[name]["c"],
                     capsize=3, capthick=1, elinewidth=1, markersize=6,
                     markeredgewidth=1, label=name)
    for ax, ylab, title in ((ax1, "First-order index (S1) ± 95% CI", "First-order Sobol Indices Convergence"),
                            (ax2, "Total-order index (ST) ± 95% CI", "Total-order Sobol Indices Convergence")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Number of samples")
        ax.set_ylabel(ylab)
        ax.set_title(f"{title} — {subset_label} ({output_label})")
        ax.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/sobol_convergence_{subset_label}_{output_label}.png",
                dpi=300, bbox_inches="tight")
    plt.close()

    results_df = (pd.DataFrame({
        "Feature": problem["names"],
        "S1": [s1_hist[n]["v"][-1] for n in problem["names"]],
        "S1_conf": [s1_hist[n]["c"][-1] for n in problem["names"]],
        "ST": [st_hist[n]["v"][-1] for n in problem["names"]],
        "ST_conf": [st_hist[n]["c"][-1] for n in problem["names"]],
    }).sort_values("ST", ascending=False))
    return sample_sizes, results_df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_histogram(values, title, filename, color="skyblue"):
    plt.figure(figsize=(10, 6))
    plt.hist(values, bins=30, color=color, edgecolor="black", alpha=0.8)
    plt.title(title)
    plt.xlabel("Correlation")
    plt.ylabel("Frequency")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


def plot_sobol_bars(sobol_df, filename):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].barh(sobol_df["Feature"], sobol_df["S1"], xerr=sobol_df["S1_conf"],
                 color="skyblue", alpha=0.7)
    axes[0].set_xlabel("First-order Sensitivity Index (S1)")
    axes[0].set_title("Sobol First-order Indices")
    axes[1].barh(sobol_df["Feature"], sobol_df["ST"], xerr=sobol_df["ST_conf"],
                 color="lightcoral", alpha=0.7)
    axes[1].set_xlabel("Total-order Sensitivity Index (ST)")
    axes[1].set_title("Sobol Total-order Indices")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


def plot_comparison(rf_df, sobol_df, filename):
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes[0, 0].barh(rf_df["Feature"], rf_df["Importance"], color="green", alpha=0.7)
    axes[0, 0].set_xlabel("Random Forest Importance")
    axes[0, 0].set_title("Random Forest Feature Importance")
    axes[0, 1].barh(sobol_df["Feature"], sobol_df["S1"], xerr=sobol_df["S1_conf"],
                    color="skyblue", alpha=0.7)
    axes[0, 1].set_xlabel("First-order Sensitivity Index (S1)")
    axes[0, 1].set_title("Sobol First-order Indices")
    axes[1, 0].barh(sobol_df["Feature"], sobol_df["ST"], xerr=sobol_df["ST_conf"],
                    color="lightcoral", alpha=0.7)
    axes[1, 0].set_xlabel("Total-order Sensitivity Index (ST)")
    axes[1, 0].set_title("Sobol Total-order Indices")
    comparison = pd.merge(rf_df, sobol_df, on="Feature", how="inner")
    axes[1, 1].scatter(comparison["Importance"], comparison["ST"], alpha=0.7, s=60)
    axes[1, 1].set_xlabel("Random Forest Importance")
    axes[1, 1].set_ylabel("Sobol Total-order Index (ST)")
    axes[1, 1].set_title("Random Forest vs Sobol Total-order")
    for _, r in comparison.iterrows():
        axes[1, 1].annotate(r["Feature"], (r["Importance"], r["ST"]),
                            xytext=(5, 5), textcoords="offset points",
                            fontsize=8, alpha=0.7)
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()