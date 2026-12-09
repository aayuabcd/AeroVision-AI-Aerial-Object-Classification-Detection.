from pathlib import Path

root = Path("datasets/detection/labels")
splits = ["train", "val", "test"]

total = 0
invalid = 0
empty = 0
class_counts = {0: 0, 1: 0}

for split in splits:
    folder = root / split
    files = list(folder.glob("*.txt"))

    split_invalid = 0
    split_empty = 0

    for file in files:
        total += 1
        content = file.read_text(encoding="utf-8").strip()

        if not content:
            empty += 1
            split_empty += 1
            continue

        for line in content.splitlines():
            parts = line.split()

            try:
                if len(parts) != 5:
                    raise ValueError()

                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if class_id not in (0, 1):
                    raise ValueError()

                if not all(0 <= value <= 1 for value in (x, y, w, h)):
                    raise ValueError()

                if w <= 0 or h <= 0:
                    raise ValueError()

                class_counts[class_id] += 1

            except (ValueError, TypeError):
                invalid += 1
                split_invalid += 1

    print(f"{split}: {len(files)} label files | Invalid lines: {split_invalid} | Empty files: {split_empty}")

print("\nTOTAL LABEL FILES:", total)
print("INVALID ANNOTATION LINES:", invalid)
print("EMPTY LABEL FILES:", empty)
print("CLASS 0 OBJECTS:", class_counts[0])
print("CLASS 1 OBJECTS:", class_counts[1])
