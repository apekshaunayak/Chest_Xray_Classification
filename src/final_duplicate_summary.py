
from pathlib import Path
from collections import Counter
import re

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT = BASE_DIR / "results" / "similar_images_report.txt"

pairs = []
image_counts = Counter()

lines = REPORT.read_text(encoding="utf-8").splitlines()

for line in lines:
    match = re.search(r"Image [12] \((.*?)\): (.*)", line)

    if match:
        class_name = match.group(1)
        image_path = match.group(2).strip()

        image_counts[(class_name, image_path)] += 1

        pairs.append((class_name, image_path))

print("\n========== FINAL DUPLICATE SUMMARY ==========\n")

print("Unique image paths appearing in similarity pairs:",
      len(image_counts))

print("\nRepeated image paths:")

for (class_name, path), count in image_counts.most_common():
    if count > 1:
        print(f"{class_name.upper()} | {count} appearances | {path}")

print("\nTotal similarity pair entries:", len(pairs))
print("\n========== SUMMARY COMPLETED ==========")
