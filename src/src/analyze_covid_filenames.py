
from pathlib import Path
from collections import Counter
import re

# Locate the main project folder
BASE_DIR = Path(__file__).resolve().parents[2]

COVID_DIR = BASE_DIR / "cleaned_dataset" / "covid"

print("\n========== COVID FILENAME ANALYSIS ==========\n")
print("Project directory:", BASE_DIR)
print("COVID directory:", COVID_DIR)

if not COVID_DIR.exists():
    raise FileNotFoundError(f"COVID folder not found: {COVID_DIR}")

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

files = [
    p for p in COVID_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in EXTENSIONS
]

print("\nTotal COVID images:", len(files))

patterns = Counter()

for path in files:
    name = path.stem

    if re.match(r"^\d{1,5}$", name):
        pattern = "Number-only filename"
    elif re.match(r"^[0-9a-fA-F-]{20,}", name):
        pattern = "UUID-like filename"
    elif re.match(r"^[A-Za-z]+[-_]", name):
        pattern = "Text prefix filename"
    else:
        pattern = "Other filename pattern"

    patterns[pattern] += 1

print("\nFilename pattern counts:")

for pattern, count in patterns.most_common():
    print(pattern, ":", count)

print("\nFile extension counts:")

extensions = Counter(p.suffix.lower() for p in files)

for ext, count in extensions.most_common():
    print(ext, ":", count)

print("\nFirst 50 non-numeric filenames:")

shown = 0

for path in files:
    if not re.match(r"^\d{1,5}$", path.stem):
        print(path.name)
        shown += 1

        if shown == 50:
            break

print("\n========== ANALYSIS COMPLETED ==========\n")
