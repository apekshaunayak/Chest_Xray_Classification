
from pathlib import Path
from PIL import Image
from collections import Counter

# Dataset location
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

CLASSES = ["covid", "normal", "pneumonia"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

print("\n========== DATASET INSPECTION ==========\n")

for class_name in CLASSES:

    class_dir = DATASET_DIR / class_name

    if not class_dir.exists():
        print(f"{class_name}: Folder not found!")
        continue

    images = [
        p for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    valid_count = 0
    corrupted_count = 0
    dimensions = Counter()
    formats = Counter()

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                dimensions[img.size] += 1
                formats[img.format] += 1

            valid_count += 1

        except Exception:
            corrupted_count += 1

    print(f"\nCLASS: {class_name.upper()}")
    print(f"Total images: {len(images)}")
    print(f"Valid images: {valid_count}")
    print(f"Corrupted images: {corrupted_count}")

    print("\nImage dimensions (width, height):")
    for size, count in dimensions.most_common(10):
        print(f"  {size}: {count} images")

    print("\nImage formats:")
    for fmt, count in formats.items():
        print(f"  {fmt}: {count}")

print("\n========== INSPECTION COMPLETED ==========")
