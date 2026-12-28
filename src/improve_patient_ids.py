
from pathlib import Path
from collections import defaultdict
import re
import csv

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "cleaned_dataset"
RESULTS_DIR = BASE_DIR / "results"

CLASSES = ["covid", "normal", "pneumonia"]

# Store patient images
patient_groups = defaultdict(list)
unmatched = []

# Supported image extensions
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

print("\n========== IMPROVED PATIENT ID ANALYSIS ==========\n")

# Identify patient IDs from filenames
for class_name in CLASSES:

    folder = DATASET_DIR / class_name

    if not folder.exists():
        print(f"WARNING: Folder not found: {folder}")
        continue

    for path in folder.rglob("*"):

        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        name = path.stem
        patient_id = None

        # NIH dataset: first 8 digits identify the patient
        match = re.match(r"^(\d{8})_\d+", name)

        if match:
            patient_id = "NIH_" + match.group(1)

        # Kermany dataset: person number identifies the patient
        elif re.match(r"^person\d+_", name, re.IGNORECASE):
            match = re.match(r"^(person\d+)_", name, re.IGNORECASE)
            patient_id = "KERMANY_" + match.group(1).lower()

        # Other dataset: IM number identifies the patient/study group
        elif re.match(r"^IM-\d+-\d+", name, re.IGNORECASE):
            match = re.match(r"^(IM-\d+)-", name, re.IGNORECASE)
            patient_id = "OTHER_" + match.group(1).upper()

        # Other dataset (second normal batch): keep NORMAL2- prefix distinct
        # from IM- because 20 numeric IDs collide between the two series
        elif re.match(r"^NORMAL2-IM-\d+-\d+", name, re.IGNORECASE):
            match = re.match(r"^(NORMAL2-IM-\d+)-", name, re.IGNORECASE)
            patient_id = "OTHER_" + match.group(1).upper()

        # Save identified patient images
        if patient_id:
            patient_groups[(class_name, patient_id)].append(str(path))

        # Save images whose patient ID is unknown
        else:
            unmatched.append((class_name, str(path)))


# Create results folder
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Save identified patient groups
report = RESULTS_DIR / "patient_id_report.csv"

with open(report, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class",
        "Patient ID",
        "Number of Images",
        "Image Paths"
    ])

    for (class_name, patient_id), paths in sorted(patient_groups.items()):

        writer.writerow([
            class_name,
            patient_id,
            len(paths),
            " | ".join(paths)
        ])


# Save unmatched images separately
unmatched_report = RESULTS_DIR / "unmatched_images_report.csv"

with open(unmatched_report, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class",
        "Filename",
        "Image Path"
    ])

    for class_name, image_path in unmatched:

        writer.writerow([
            class_name,
            Path(image_path).name,
            image_path
        ])


# Display summary
for class_name in CLASSES:

    groups = {
        patient_id: paths
        for (cls, patient_id), paths in patient_groups.items()
        if cls == class_name
    }

    print(f"\n{class_name.upper()}")

    print("Identified patients:", len(groups))

    print(
        "Images with patient IDs:",
        sum(len(paths) for paths in groups.values())
    )

    print(
        "Images without patient IDs:",
        sum(1 for cls, _ in unmatched if cls == class_name)
    )

    print(
        "Patients with multiple images:",
        sum(1 for paths in groups.values() if len(paths) > 1)
    )


# Display first 30 unmatched filenames
print("\n========== FIRST 30 UNMATCHED IMAGES ==========\n")

for class_name, image_path in unmatched[:30]:

    print(
        class_name.upper(),
        "|",
        Path(image_path).name
    )


# Final results
print("\nTotal unmatched images:", len(unmatched))
print(
    "LIMITATION: No source metadata exists for COVID; patient IDs are NOT "
    "inferred, so COVID patient-level separation cannot be guaranteed."
)

print("Patient report saved to:", report)

print("Unmatched images report saved to:", unmatched_report)

print("\n========== ANALYSIS COMPLETED ==========\n")
