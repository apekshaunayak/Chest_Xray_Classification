
from pathlib import Path
from PIL import Image, ImageDraw
import re
import math

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT = BASE_DIR / "results" / "similar_images_report.txt"
OUTPUT = BASE_DIR / "results" / "cross_class_review.png"

pairs = []

with open(REPORT, "r", encoding="utf-8") as file:
    lines = file.readlines()

distance = None
image1 = None
class1 = None

for line in lines:
    match = re.search(r"Distance: (\d+)", line)
    if match:
        distance = int(match.group(1))

    match = re.search(r"Image 1 \((.*?)\): (.*)", line)
    if match:
        class1 = match.group(1)
        image1 = Path(match.group(2).strip())

    match = re.search(r"Image 2 \((.*?)\): (.*)", line)
    if match and image1:
        class2 = match.group(1)
        image2 = Path(match.group(2).strip())

        if class1 != class2:
            pairs.append((distance, class1, image1, class2, image2))

        image1 = None

if not pairs:
    print("No cross-class pairs found.")
    raise SystemExit

# Create comparison sheet
thumb_w, thumb_h = 250, 220
row_h = 290
sheet = Image.new(
    "RGB",
    (thumb_w * 2 + 40, row_h * len(pairs)),
    "white"
)
draw = ImageDraw.Draw(sheet)

for i, (distance, class1, path1, class2, path2) in enumerate(pairs):
    y = i * row_h

    draw.text((10, y + 5),
              f"Pair {i+1} | Distance: {distance}",
              fill="black")

    for j, (path, class_name) in enumerate([
        (path1, class1), (path2, class2)
    ]):
        x = 10 + j * (thumb_w + 10)

        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                img.thumbnail((thumb_w, thumb_h))
                sheet.paste(img, (x, y + 30))

            draw.text(
                (x, y + 260),
                f"{class_name.upper()}: {path.name}",
                fill="black"
            )
        except Exception:
            draw.text((x, y + 40), "Could not open image", fill="red")

sheet.save(OUTPUT)

print("Cross-class pairs found:", len(pairs))
print("Comparison sheet saved to:", OUTPUT)
print("Open this image to inspect all pairs.")
