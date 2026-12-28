
from pathlib import Path
from collections import defaultdict
import hashlib
import shutil
import csv

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
CLEAN_DIR = BASE_DIR / "cleaned_dataset"
RESULTS_DIR = BASE_DIR / "results"

CLASSES = ["covid", "normal", "pneumonia"]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# Safety: do not overwrite an existing cleaned dataset
if CLEAN_DIR.exists():
    raise FileExistsError(
        "cleaned_dataset already exists. "
        "Rename it or inspect it before running again."
    )

CLEAN_DIR.mkdir(parents=True)
RESULTS_DIR.mkdir(exist_ok=True)

seen_hashes = defaultdict(set)

total_images = 0
kept_images = 0
skipped_images = 0

report_path = RESULTS_DIR / "cleaning_report.csv"

print("\n========== DATASET CLEANING ==========\n")

with open(report_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class",
        "Original Image",
        "Cleaned Image",
        "SHA256",
        "Status"
    ])

    for class_name in CLASSES:

        source_folder = DATASET_DIR / class_name
        destination_folder = CLEAN_DIR / class_name

        destination_folder.mkdir(parents=True, exist_ok=True)

        for path in sorted(source_folder.rglob("*")):

            if not path.is_file():
                continue

            if path.suffix.lower() not in EXTENSIONS:
                continue

            total_images += 1

            sha256 = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            # Stop if an identical image appears in another class
            previous_classes = [
                c for c in CLASSES
                if sha256 in seen_hashes[c]
            ]

            if previous_classes and class_name not in previous_classes:
                raise ValueError(
                    f"Cross-class duplicate found: {path}"
                )

            if sha256 in seen_hashes[class_name]:

                skipped_images += 1

                writer.writerow([
                    class_name,
                    str(path),
                    "",
                    sha256,
                    "SKIPPED_EXACT_DUPLICATE"
                ])

                continue

            seen_hashes[class_name].add(sha256)

            relative_path = path.relative_to(source_folder)
            destination = destination_folder / relative_path

            destination.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy2(path, destination)

            kept_images += 1

            writer.writerow([
                class_name,
                str(path),
                str(destination),
                sha256,
                "KEPT"
            ])

        print(f"Completed: {class_name.upper()}")

print("\n========== CLEANING RESULTS ==========")

print("Original images:", total_images)
print("Unique images kept:", kept_images)
print("Duplicate copies skipped:", skipped_images)

print("\nCleaned dataset:", CLEAN_DIR)
print("Cleaning report:", report_path)

print("\nOriginal dataset remains unchanged.")
print("\n========== COMPLETED ==========")
