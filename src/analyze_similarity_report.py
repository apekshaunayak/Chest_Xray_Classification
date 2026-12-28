
from pathlib import Path
from collections import Counter
import re

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT = BASE_DIR / "results" / "similar_images_report.txt"

distance_counts = Counter()
class_pair_counts = Counter()

current_distance = None
current_class1 = None

with open(REPORT, "r", encoding="utf-8") as file:

    for line in file:

        distance_match = re.search(r"Distance: (\d+)", line)

        if distance_match:
            current_distance = int(distance_match.group(1))
            distance_counts[current_distance] += 1

        class_match = re.search(
            r"Image 1 \((.*?)\):", line
        )

        if class_match:
            current_class1 = class_match.group(1)

        class2_match = re.search(
            r"Image 2 \((.*?)\):", line
        )

        if class2_match and current_class1:
            class2 = class2_match.group(1)

            if current_class1 == class2:
                class_pair_counts["Within same class"] += 1
            else:
                class_pair_counts["Across different classes"] += 1

print("\n========== SIMILARITY REPORT ANALYSIS ==========")

print("\nPairs by perceptual hash distance:")
for distance in range(6):
    print(f"Distance {distance}: {distance_counts[distance]} pairs")

print("\nClass-wise similarity:")
for category, count in class_pair_counts.items():
    print(f"{category}: {count} pairs")

print("\nTotal pairs:", sum(distance_counts.values()))
print("\n========== ANALYSIS COMPLETED ==========")

