from pathlib import Path

root = Path("datasets/detection/labels")
invalid_boxes = 0
checked = 0

for split in ["train", "val", "test"]:
    for file in (root / split).glob("*.txt"):
        for line in file.read_text(encoding="utf-8").splitlines():
            parts = line.split()

            if len(parts) != 5:
                continue

            _, x, y, w, h = parts
            x, y, w, h = map(float, [x, y, w, h])

            checked += 1

            left = x - w / 2
            right = x + w / 2
            top = y - h / 2
            bottom = y + h / 2

            if left < 0 or right > 1 or top < 0 or bottom > 1:
                invalid_boxes += 1

print("Bounding boxes checked:", checked)
print("Boxes outside image boundaries:", invalid_boxes)
