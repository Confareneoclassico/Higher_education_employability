"""
audit_data_quality.py — standalone data-quality gate (supersedes
audit_missingness.py; delete that file).

Prints per-component missing counts, rows missing
>=1 of the five employability components (rank columns deliberately not
counted), the defect-reach statistic, and corruption indicators (malformed rank2022, 
suspicious country values from row-shift damage). Verbose mode additionally dumps the
rare-country triage list (singletons verified legitimate; retained as a
regression check for row-shift damage) and the defect-reach rows.

The dataset is repair-complete when the two CORRUPTION INDICATOR sections
no longer appear.
"""

from he_gsa_core import load_cost_data, report_data_quality, DATA_DIR

if __name__ == "__main__":
    df = load_cost_data(DATA_DIR / "data_with_absolute_costs_fixed.csv")
    report_data_quality(df, verbose=True)