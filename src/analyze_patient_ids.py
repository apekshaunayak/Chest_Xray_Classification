
from pathlib import Path
from collections import Counter
import re

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "cleaned_dataset"

CLASSES = ["covid", "normal", "pneumonia"]

print("\n========== PATIENT ID ANALYSIS ==========\n")

for class_name in CLASSES:

    folder = DATASET_DIR / class_name

    images = [
        p for p in folder.rglob("*")
        if p.is_file()
    ]

    patterns = Counter()
    patient_ids = set()
    unmatched = []

    for image in images:
        name = image.stem

        # NIH-style filename
        match = re.match(r"^(\d{8})_\d+", name)

        if match:
            patterns["NIH numeric patient ID"] += 1
            patient_ids.add(match.group(1))
            continue

        # Kermany-style filename
        match = re.match(r"^(person\d+)_", name, re.IGNORECASE)

        if match:
            patterns["Kermany person ID"] += 1
            patient_ids.add(match.group(1).lower())
            continue

        patterns["Other filename pattern"] += 1
        unmatched.append(image.name)

    print(f"\nCLASS: {class_name.upper()}")
    print("Total images:", len(images))
    print("Filename patterns:", dict(patterns))
    print("Identifiable patient IDs:", len(patient_ids))

    print("\nUnmatched filename examples:")
    for name in unmatched[:15]:
        print(" ", name)

print("\n========== ANALYSIS COMPLETED ==========")
