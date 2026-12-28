
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "results" / "detailed_pairs"
OUTPUT_FILE = BASE_DIR / "results" / "all_28_pairs.pdf"

files = sorted(INPUT_DIR.glob("pair_*.png"))

if not files:
    print("No comparison images found!")
    raise SystemExit

pages = []

for file in files:
    img = Image.open(file).convert("RGB")
    pages.append(img)

pages[0].save(
    OUTPUT_FILE,
    save_all=True,
    append_images=pages[1:],
    resolution=120
)

print("Total comparison pages:", len(pages))
print("PDF created:", OUTPUT_FILE)
