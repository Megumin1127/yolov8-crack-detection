from pathlib import Path

ROOT = Path(r"E:\yolo-crack\datasets\crack_yolo")

for split in ("train", "val", "test"):
    vals, bad = [], 0
    for p in (ROOT / "labels" / split).glob("*.txt"):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                bad += 1
                continue
            cls = int(parts[0])
            v = list(map(float, parts[1:]))
            if cls != 0 or not all(0 <= x <= 1 for x in v) or v[2] <= 0 or v[3] <= 0:
                bad += 1
                continue
            cx, cy, w, h = v
            if (cx - w / 2 < -1e-4 or cx + w / 2 > 1 + 1e-4
                    or cy - h / 2 < -1e-4 or cy + h / 2 > 1 + 1e-4):
                bad += 1
                continue
            vals.append(v)

    print(split, "boxes", len(vals) + bad, "bad", bad)
    if vals:
        print("  range", round(min(min(v) for v in vals), 4),
              round(max(max(v) for v in vals), 4))

print("\ndata.yaml:")
print((ROOT / "data.yaml").read_text(encoding="utf-8"))
p = next((ROOT / "labels" / "train").glob("crack-1067*.txt"))
print("sample:", p.name)
print(p.read_text().strip())