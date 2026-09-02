# Higher_education_employability

Data and code for:

> **Fragile by construction: cost, employability, and the manufactured
> authority of university rankings.**
> Samuele Lo Piano, Rosario Scandurra, Alexandra Theben, Andrea Saltelli.
> *Studies in Higher Education* (in review, 2026).

[![DOI](https://zenodo.org/badge/1062534616.svg)](https://doi.org/10.5281/zenodo.17288033)

## Overview

Monte Carlo simulation and global sensitivity analysis (Sobol' indices,
Random Forest importance) of the relationship between higher-education costs
and the QS Graduate Employability Rankings: 549 institutions worldwide,
8,192 model specifications per analysis, 18 uncertain parameters (12 for the
public-funding analysis). Headline results: the global cost–employability
correlation is negligible (mean r ≈ 0.02) and governed almost entirely by
indicator-construction choices; the Anglo-Saxon subsample shows no positive
relationship (mean ≈ −0.06); the Continental European subsample a weak one
(mean ≈ 0.09); the public-funding share correlates negatively with the
employability score under every specification (mean ≈ −0.20).

## Repository structure

    he_gsa_core.py                shared model, samplers, SA, plotting, data guards
    run_analysis.py               driver: --subset {global,anglo_saxon,continental,funding}
    audit_data_quality.py         data-quality gate (run before any analysis)
    exclusion_violin_figures.py   SM Figures A1/A6/A10 + per-category statistics
    tools/                        provenance utilities (ETER merge, encoding fix)
    data/                         dataset, metadata, funding merge report
    outputs/                      canonical run outputs (committed)
    Figures/                      canonical figures (committed)

## Reproducing

    pip install -r requirements.txt
    bash reproduce.sh             # or run the steps individually

Runtime warning: each cost subset performs 8192 × 38 = 311,296 model
evaluations over up to 549 institutions (hours, not minutes). Use
`--n 64` for smoke tests; non-default sample sizes are tagged `_n{N}` and
never overwrite canonical outputs.

Determinism: unscrambled Sobol' sequences and fixed seeds
(`random_state=42`) make every output exactly reproducible under the pinned
environment. Verification: `python run_analysis.py --subset global --n 64`
must reproduce the first 64 rows of
`outputs/global_pearson_correlation_values.csv` byte-for-byte.

## Map to manuscript exhibits

| Command | Exhibits |
| --- | --- |
| `run_analysis.py --subset global` | Figures 2–3; Table 3; SM Table A1; SM Figures A2–A3 |
| `run_analysis.py --subset anglo_saxon` | Figure 4; SM Table A2; SM Figures A4–A5 |
| `run_analysis.py --subset continental` | SM Figure A7; SM Table A3; SM Figures A8–A9 |
| `run_analysis.py --subset funding` | SM Figure A11; SM Table A4; SM Figures A12–A13 |
| `exclusion_violin_figures.py --subset all` | SM Figures A1, A6, A10 |

## Data provenance and licensing

Code is MIT-licensed (`LICENSE`). The dataset redistributes, for research
reproducibility with sources credited: QS Graduate Employability Rankings
2022 scores, Numbeo cost-of-living indicators, ETER public-funding data,
and tuition fees collected from institutional websites via an AI-assisted
protocol (Supporting Material A1). Consult the providers' terms before
downstream reuse of the raw source variables. See
`data/data_with_absolute_costs_fixed_metadata.md` for variable definitions
and the record of data repairs.

## Releasing

Zenodo integration must be toggled on for this repository **before** the
release tag is created; the tag is the last step after all changes are
merged and `requirements.txt` is pinned from the producing environment.