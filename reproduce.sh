#!/usr/bin/env bash
# Full reproduction of the published analyses. Expect several hours per cost subset.
set -euo pipefail
python audit_data_quality.py
for s in global anglo_saxon continental funding; do
    python run_analysis.py --subset "$s"
done
python exclusion_violin_figures.py --subset all
python imputation_check.py
echo "All canonical outputs regenerated under outputs/ and Figures/."