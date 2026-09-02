from pathlib import Path
src = Path(__file__).resolve().parents[1] / "data" / "data_with_absolute_costs_fixed.csv"
raw = src.read_bytes()
text = raw.decode("mac_roman")
src.with_name(src.name + ".bak-macroman").write_bytes(raw)
src.write_text(text, encoding="utf-8", newline="")
print("converted; spot-check accented names now")