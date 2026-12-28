
from pathlib import Path
from PIL import Image
import imagehash

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
REPORT_DIR = BASE_DIR / "results"

CLASSES = ["covid", "normal", "pneumonia"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Maximum allowed perceptual hash distance
THRESHOLD = 5

# BK-tree for efficient similarity searching
tree = {}
similar_pairs = []


def hamming_distance(a, b):
    return (a ^ b).bit_count()


def search_tree(value, threshold):
    matches = []

    def search(node):
        if node is None:
            return

        node_value = node["value"]
        distance = hamming_distance(value, node_value)

        if distance <= threshold:
            for path, class_name in node["items"]:
                matches.append((path, class_name, distance))

        low = distance - threshold
        high = distance + threshold

        for edge, child in node["children"].items():
            if low <= edge <= high:
                search(child)

    search(tree.get("root"))
    return matches


def insert_tree(value, path, class_name):
    if "root" not in tree:
        tree["root"] = {
            "value": value,
            "items": [(path, class_name)],
            "children": {}
        }
        return

    node = tree["root"]

    while True:
        distance = hamming_distance(value, node["value"])

        if distance == 0:
            node["items"].append((path, class_name))
            return

        if distance not in node["children"]:
            node["children"][distance] = {
                "value": value,
                "items": [(path, class_name)],
                "children": {}
            }
            return

        node = node["children"][distance]


print("\n========== VISUAL SIMILARITY CHECK ==========\n")

total_images = 0
failed_images = []

for class_name in CLASSES:
    folder = DATASET_DIR / class_name

    for path in folder.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        total_images += 1

        try:
            with Image.open(path) as img:
                image_hash = imagehash.phash(img.convert("RGB"))

            hash_value = int(str(image_hash), 16)

            matches = search_tree(hash_value, THRESHOLD)

            for old_path, old_class, distance in matches:
                similar_pairs.append(
                    (old_class, old_path, class_name, path, distance)
                )

            insert_tree(hash_value, path, class_name)

        except Exception as error:
            failed_images.append((path, str(error)))

    print(f"Processed {class_name.upper()} images")

# Save report
REPORT_DIR.mkdir(exist_ok=True)
report_path = REPORT_DIR / "similar_images_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write("VISUALLY SIMILAR IMAGE REPORT\n")
    file.write(f"Images checked: {total_images}\n")
    file.write(f"Threshold: {THRESHOLD}\n")
    file.write(f"Similar pairs found: {len(similar_pairs)}\n\n")

    for class1, path1, class2, path2, distance in similar_pairs:
        file.write(f"Distance: {distance}\n")
        file.write(f"Image 1 ({class1}): {path1}\n")
        file.write(f"Image 2 ({class2}): {path2}\n\n")

    file.write("\nFAILED IMAGES:\n")
    for path, error in failed_images:
        file.write(f"{path}: {error}\n")

print("\n========== RESULTS ==========")
print("Total images checked:", total_images)
print("Visually similar pairs:", len(similar_pairs))
print("Failed images:", len(failed_images))
print("Report saved to:", report_path)
print("\n========== CHECK COMPLETED ==========")
