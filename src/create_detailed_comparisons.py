
from pathlib import Path
from PIL import Image, ImageDraw
import re

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT = BASE_DIR / "results" / "similar_images_report.txt"
OUTPUT_DIR = BASE_DIR / "results" / "detailed_pairs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

lines = REPORT.read_text(encoding="utf-8").splitlines()

pairs = []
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
            pairs.append(
                (distance, class1, image1, class2, image2)
            )

        image1 = None

print("Cross-class pairs found:", len(pairs))

for index, (distance, class1, path1, class2, path2) in enumerate(pairs, 1):

    canvas = Image.new("RGB", (1040, 650), "white")
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (20, 10),
        f"PAIR {index} | HASH DISTANCE: {distance}",
        fill="black"
    )

    for x, path, class_name in [
        (20, path1, class1),
        (530, path2, class2)
    ]:

        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail((490, 540))
            canvas.paste(img, (x, 55))

        draw.text(
            (x, 615),
            f"{class_name.upper()} - {path.name}",
            fill="black"
        )

    canvas.save(OUTPUT_DIR / f"pair_{index:02d}.png")

print("Detailed comparisons created:", len(pairs))
print("Saved in:", OUTPUT_DIR)
