
from pathlib import Path
import csv
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT = BASE_DIR / "results" / "patient_id_report.csv"

print("\n========== UNMATCHED IMAGE ANALYSIS ==========\n")

unmatched = []

with open(REPORT, "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    print("CSV columns:", reader.fieldnames)

    for row in reader:
        values = {str(k).lower(): str(v).lower()
                  for k, v in row.items() if k}

        if any("unmatched" in value or "no id" in value
               for value in values.values()):
            unmatched.append(row)

print("\nUnmatched records:", len(unmatched))

for row in unmatched[:40]:
    print(row)

print("\n========== ANALYSIS COMPLETED ==========")
