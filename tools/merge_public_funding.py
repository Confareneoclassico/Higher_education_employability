"""
merge_public_funding.py — replace the master's pub_funding1 column with the
authoritative ETER-derived shares from data_pub_funding_eu_inst.csv.

The master's existing pub_funding1 values are discarded entirely (they are a
misaligned residue); the column is rebuilt from the 97-row ETER merge only.

Usage:
    python merge_public_funding.py
    python merge_public_funding.py --keep-eter-columns     # also append components
    python merge_public_funding.py --out other_file.csv    # do not write in place

Matching: normalized institution keys (accents stripped, case/punctuation
ignored). ETER-side candidates, in order: institution, institution2,
institution2_original, institution + " " + country (reconstructs comma-split
names). Unmatched rows are listed; pair them manually in
funding_name_overrides.csv (columns: eter_institution,master_institution)
and rerun.

Checks: exactly-one match per ETER row, no master row claimed twice,
country consistency against ETER CountryCode, share in [0, 1], and
recomputation of the share from its components:
    definition        pub_funding1 == Basic gov. allocation / Total current revenues
    core-budget proxy pub_funding1 == Basic gov. allocation / Total core budget (CZ)
A merge report CSV is written as the provenance record.
"""

import argparse
import datetime
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from he_gsa_core import DATA_DIR

MASTER = DATA_DIR / "data_with_absolute_costs_fixed.csv"
ETER = DATA_DIR / "data_pub_funding_eu_inst.csv"
OVERRIDES = DATA_DIR / "funding_name_overrides.csv"
REPORT = DATA_DIR / "pub_funding_merge_report.csv"

ETER_COLS = ["Referenceyear", "CountryCode", "Legalstatus",
             "BasicgovernmentallocationEUR", "TotalcorebudgetEURO",
             "TotalCurrentrevenuesEURO", "_merge_final_direct"]

COUNTRY_BY_CODE = {
    "AT": "Austria", "CZ": "Czech Republic", "DK": "Denmark", "EE": "Estonia",
    "FI": "Finland", "FR": "France", "IE": "Ireland", "LV": "Latvia",
    "LT": "Lithuania", "NL": "Netherlands", "PT": "Portugal", "RO": "Romania",
    "SK": "Slovakia", "SE": "Sweden", "CH": "Switzerland",
    "UK": "United Kingdom", "GB": "United Kingdom",
}
EXPECTED_COUNTRIES = set(COUNTRY_BY_CODE.values())  # = SM A2 list
RATIO_TOL = 5e-4


def key(text):
    s = unicodedata.normalize("NFKD", str(text if pd.notna(text) else ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def read(path):
    for enc in ("utf-8", "utf-8-sig", "mac_roman", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Cannot decode {path}")


def num(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except (TypeError, ValueError):
        return np.nan


def main():
    ap = argparse.ArgumentParser(description="Merge ETER public-funding shares into master")
    ap.add_argument("--master", default=MASTER)
    ap.add_argument("--eter", default=ETER)
    ap.add_argument("--out", default=None, help="Output path (default: in place with backup)")
    ap.add_argument("--keep-eter-columns", action="store_true")
    args = ap.parse_args()

    master, eter = read(args.master), read(args.eter)
    print(f"master: {len(master)} rows | ETER file: {len(eter)} rows")

    # ---- manual overrides ---------------------------------------------------
    overrides = {}
    try:
        ov = pd.read_csv(OVERRIDES)
        overrides = {key(r["eter_institution"]): key(r["master_institution"])
                     for _, r in ov.iterrows()}
        print(f"loaded {len(overrides)} manual name overrides")
    except FileNotFoundError:
        pass

    # ---- master index (repaired names; comma-reconstruction kept for safety) --
    m_index = {}
    for i, r in master.iterrows():
        for k in (key(r["institution"]), key(f"{r['institution']} {r['country']}")):
            m_index.setdefault(k, []).append(i)

    # ---- match every ETER row --------------------------------------------------
    rows, unmatched, conflicts = [], [], []
    claimed = {}
    for j, e in eter.iterrows():
        cands = [key(e.get("institution")), key(e.get("institution2")),
                 key(e.get("institution2_original")),
                 key(f"{e.get('institution')} {e.get('country')}")]
        if key(e.get("institution")) in overrides:
            cands.insert(0, overrides[key(e.get("institution"))])
        hit = None
        for k in cands:
            if k and k in m_index and len(m_index[k]) == 1:
                hit = m_index[k][0]
                break
        if hit is None:
            unmatched.append(str(e.get("institution")))
            continue
        if hit in claimed:
            conflicts.append((str(e.get("institution")), master.at[hit, "institution"]))
            continue
        claimed[hit] = j

        share = num(e.get("pub_funding1"))
        basic = num(e.get("BasicgovernmentallocationEUR"))
        total_cur = num(e.get("TotalCurrentrevenuesEURO"))
        total_core = num(e.get("TotalcorebudgetEURO"))
        r_cur = basic / total_cur if np.isfinite(basic) and total_cur else np.nan
        r_core = basic / total_core if np.isfinite(basic) and total_core else np.nan
        if not np.isfinite(share):
            status = "NO_SHARE"
        elif share < 0 or share > 1:
            status = "OUT_OF_RANGE (percent?)"
        elif np.isfinite(r_cur) and abs(r_cur - share) <= RATIO_TOL:
            status = "matches_definition"
        elif np.isfinite(r_core) and abs(r_core - share) <= RATIO_TOL:
            status = "matches_core_budget_proxy"
        elif not np.isfinite(r_cur) and not np.isfinite(r_core):
            status = "no_components_to_verify"
        else:
            status = "MISMATCH_vs_components"

        code = str(e.get("CountryCode", "")).strip().upper()
        m_country = str(master.at[hit, "country"]).strip()
        country_ok = (COUNTRY_BY_CODE.get(code) == m_country) if code else None

        rows.append({
            "master_institution": master.at[hit, "institution"],
            "eter_institution": e.get("institution"),
            "master_country": m_country, "eter_countrycode": code,
            "country_consistent": country_ok,
            "referenceyear": e.get("Referenceyear"),
            "pub_funding1": share,
            "ratio_current_revenues": r_cur, "ratio_core_budget": r_core,
            "check_status": status,
            "merge_indicator": e.get("_merge_final_direct"),
            "_master_index": hit,
        })

    report = pd.DataFrame(rows)

    # ---- console summary -------------------------------------------------------
    print(f"\nmatched: {len(report)} | unmatched ETER rows: {len(unmatched)} "
          f"| conflicts (master row claimed twice): {len(conflicts)}")
    for n in unmatched:
        print(f"  UNMATCHED: {n}   -> add to {OVERRIDES}")
    for a, b in conflicts:
        print(f"  CONFLICT: ETER '{a}' also maps to master '{b}'")
    if len(report):
        print("\ncheck_status counts:")
        print(report["check_status"].value_counts().to_string())
        bad = report[report["check_status"].str.startswith(("MISMATCH", "OUT_OF", "NO_SHARE"))]
        if len(bad):
            print("\nrows needing attention:")
            print(bad[["master_institution", "eter_countrycode", "pub_funding1",
                       "ratio_current_revenues", "ratio_core_budget",
                       "check_status"]].to_string(index=False))
        inconsistent = report[report["country_consistent"] == False]  # noqa: E712
        if len(inconsistent):
            print("\nCOUNTRY MISMATCH between master row and ETER code (wrong match?):")
            print(inconsistent[["master_institution", "master_country",
                                "eter_countrycode"]].to_string(index=False))
        found = set(report["master_country"])
        print(f"\ncountries covered: {len(found)}")
        if found != EXPECTED_COUNTRIES:
            print(f"  only in merge: {sorted(found - EXPECTED_COUNTRIES)}")
            print(f"  missing vs SM A2: {sorted(EXPECTED_COUNTRIES - found)}")
        else:
            print("  = the 16 countries of SM A2")

    # ---- rebuild the master column -------------------------------------------
    master["pub_funding1"] = np.nan
    valid = report[report["pub_funding1"].between(0, 1)]
    master.loc[valid["_master_index"].values, "pub_funding1"] = valid["pub_funding1"].values
    print(f"\npub_funding1 rebuilt: {int(master['pub_funding1'].notna().sum())} "
          f"valid shares placed; all other rows set to NaN")

    if args.keep_eter_columns:
        for c in ETER_COLS:
            if c in eter.columns:
                master[c] = np.nan
                master.loc[list(claimed.keys()), c] = [eter.at[j, c] for j in claimed.values()]
        print(f"appended ETER columns: {[c for c in ETER_COLS if c in eter.columns]}")

    # ---- write ---------------------------------------------------------------
    report.drop(columns=["_master_index"]).to_csv(REPORT, index=False)
    print(f"merge report written: {REPORT}")
    if args.out:
        master.to_csv(args.out, index=False)
        print(f"wrote {args.out} (master untouched)")
    else:
        src = Path(args.master)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = src.with_name(src.name + f".bak-prefunding-{stamp}")
        backup.write_bytes(src.read_bytes())
        master.to_csv(src, index=False)
        print(f"backup: {backup}\nrewrote {src} in place (UTF-8)")

    if unmatched or conflicts:
        print("\nRESOLVE the unmatched/conflict rows via the overrides file and rerun "
              "before the canonical funding analysis.")
    else:
        print("\nNext: python audit_data_quality.py ; python run_analysis.py --subset funding")


if __name__ == "__main__":
    main()
