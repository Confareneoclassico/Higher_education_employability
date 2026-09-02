"""
repair_mojibake.py — reverse the residual UTF-8-as-mac_roman mojibake left by
the single-pass normalize_encoding.py conversion of a mixed-encoding file.

Diagnosis: cells that were ALREADY UTF-8 before normalize_encoding.py ran were
decoded as mac_roman, turning e.g. 'ô' (UTF-8 bytes C3 B4) into '√¥'. The
damage is exactly reversible per cell: re-encode the cell to mac_roman bytes
and decode them as UTF-8. A cell is repaired only if
  (a) it contains a mojibake signature character (the mac_roman images of
      UTF-8 lead bytes: '√' '¬' 'ƒ' '≈' '‚'), AND
  (b) the strict mac_roman -> UTF-8 round-trip succeeds, AND
  (c) the result differs from the original.
Cells failing any condition are left untouched, so legitimate strings cannot
be corrupted.

MANUAL_FIXES covers damage that predates the encoding accident and is not
mechanically recoverable (characters already lost upstream).

Usage:
    python repair_mojibake.py            # in place, with timestamped backup
    python repair_mojibake.py --dry-run  # report only, write nothing
    python repair_mojibake.py --out other.csv
"""

import argparse
import datetime
import re
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from he_gsa_core import DATA_DIR

MASTER = DATA_DIR / "data_with_absolute_costs_fixed.csv"
_SIGNATURE = re.compile("[√¬ƒ≈‚]")

# Upstream character losses ('_' where a non-mac_roman character once stood):
# applied AFTER the mechanical repair, keyed on the repaired string.
MANUAL_FIXES = {
    "Bo_aziçi University": "Boğaziçi University",
}


def repair_cell(value):
    """Return (repaired_value, changed)."""
    if not isinstance(value, str) or not _SIGNATURE.search(value):
        return value, False
    try:
        fixed = value.encode("mac_roman").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value, False
    return (fixed, True) if fixed != value else (value, False)


def main():
    ap = argparse.ArgumentParser(description="Repair residual mojibake in the master CSV")
    ap.add_argument("--master", default=MASTER, type=Path)
    ap.add_argument("--out", default=None, type=Path,
                    help="Output path (default: in place with backup)")
    ap.add_argument("--dry-run", action="store_true", help="Report only; write nothing")
    args = ap.parse_args()

    df = pd.read_csv(args.master)
    str_cols = [c for c in df.columns
                if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    changes = []
    for col in str_cols:
        for i, v in df[col].items():
            fixed, changed = repair_cell(v)
            if changed:
                changes.append((i, col, v, fixed))
                df.at[i, col] = fixed
    for i, v in df["institution"].items():
        if v in MANUAL_FIXES:
            changes.append((i, "institution", v, MANUAL_FIXES[v]))
            df.at[i, "institution"] = MANUAL_FIXES[v]

    print(f"cells repaired: {len(changes)}")
    for i, col, old, new in changes:
        print(f"  row {i:>3} [{col}]: {old!r} -> {new!r}")
    residual = int(df[str_cols]
                     .apply(lambda s: s.astype(str).str.contains(_SIGNATURE)).any(axis=1).sum())
    print(f"rows still carrying a signature character after repair: {residual}"
          " (verify each manually if nonzero)")

    if args.dry_run:
        print("dry run: nothing written")
        return
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"wrote {args.out} (master untouched)")
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = args.master.with_name(args.master.name + f".bak-mojibake-{stamp}")
        backup.write_bytes(args.master.read_bytes())
        df.to_csv(args.master, index=False)
        print(f"backup: {backup}\nrewrote {args.master} in place (UTF-8)")


if __name__ == "__main__":
    main()
