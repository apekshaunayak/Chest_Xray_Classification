
from pathlib import Path
from collections import defaultdict
import hashlib

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

CLASSES = ["covid", "normal", "pneumonia"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Store image paths grouped by their file hash
hash_groups = defaultdict(list)

print("\n========== DUPLICATE IMAGE CHECK ==========\n")

for class_name in CLASSES:
    folder = DATASET_DIR / class_name

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:

            # Calculate SHA256 hash
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

            hash_groups[sha256].append((class_name, path))

duplicate_groups = [
    group for group in hash_groups.values()
    if len(group) > 1
]

within_class = 0
cross_class = 0

for group in duplicate_groups:
    classes_found = {item[0] for item in group}

    if len(classes_found) > 1:
        cross_class += 1
    else:
        within_class += 1

print("Total images checked:", sum(len(g) for g in hash_groups.values()))
print("Unique image contents:", len(hash_groups))
print("Duplicate groups:", len(duplicate_groups))
print("Duplicates within same class:", within_class)
print("Duplicates across different classes:", cross_class)

# Save detailed report
report_dir = BASE_DIR / "results"
report_dir.mkdir(exist_ok=True)

report_path = report_dir / "duplicate_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    for group in duplicate_groups:
        file.write("\nDUPLICATE GROUP:\n")

        for class_name, path in group:
            file.write(f"{class_name}: {path}\n")

print("\nDetailed report saved to:", report_path)
print("\n========== CHECK COMPLETED ==========")
