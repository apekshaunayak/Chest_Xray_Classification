
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "cleaned_dataset"

CLASSES = ["covid", "normal", "pneumonia"]

print("\n========== CLEANED DATASET SUMMARY ==========\n")

for class_name in CLASSES:

    folder = DATASET_DIR / class_name

    images = sorted(
        p for p in folder.rglob("*")
        if p.is_file()
    )

    print(f"\nCLASS: {class_name.upper()}")
    print("Total images:", len(images))

    print("\nFirst 20 image filenames:")

    for image in images[:20]:
        print(" ", image.name)

    extensions = Counter(
        image.suffix.lower() for image in images
    )

    print("\nImage formats:", dict(extensions))

print("\n========== INSPECTION COMPLETED ==========")
