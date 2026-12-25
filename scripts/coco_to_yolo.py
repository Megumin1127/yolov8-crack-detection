import json
import shutil
from collections import defaultdict
from pathlib import Path

# 本文件在 E:\yolo-crack\scripts\ 下，parents[1] 就是项目根目录
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets" / "coco"
DST = ROOT / "datasets" / "crack_yolo"
SPLITS = {"train": "train", "valid": "val", "test": "test"}


def main():
    names = None
    for src_split, dst_split in SPLITS.items():
        ann_path = SRC / src_split / "_annotations.coco.json"
        with ann_path.open(encoding="utf-8") as f:
            coco = json.load(f)

        cats = sorted(coco["categories"], key=lambda c: c["id"])
        split_names = [c["name"] for c in cats]
        if names is None:
            names = split_names
        elif split_names != names:
            raise ValueError("类别列表不一致: " + src_split)
        cat_to_id = {c["id"]: i for i, c in enumerate(cats)}

        img_dir = DST / "images" / dst_split
        lbl_dir = DST / "labels" / dst_split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        anns = defaultdict(list)
        for a in coco["annotations"]:
            anns[a["image_id"]].append(a)

        n_boxes = n_skipped = 0
        for im in coco["images"]:
            src_img = SRC / src_split / im["file_name"]
            shutil.copy2(src_img, img_dir / im["file_name"])

            W, H = float(im["width"]), float(im["height"])
            lines = []
            for a in anns[im["id"]]:
                x, y, w, h = map(float, a["bbox"])
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(W, x + w), min(H, y + h)
                bw, bh = x2 - x1, y2 - y1
                if bw <= 0 or bh <= 0:
                    n_skipped += 1
                    continue

                cls = cat_to_id[a["category_id"]]
                cx = (x1 + x2) / 2 / W
                cy = (y1 + y2) / 2 / H
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw / W:.6f} {bh / H:.6f}")

            label_path = lbl_dir / (src_img.stem + ".txt")
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            n_boxes += len(lines)

        print(f"{src_split}->{dst_split}: images={len(coco['images'])}, "
              f"labels={len(list(lbl_dir.glob('*.txt')))}, boxes={n_boxes}, skipped={n_skipped}")

    data_yaml = "\n".join([
        f"path: {DST.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(names)}",
        f"names: {json.dumps(names, ensure_ascii=False)}",
        "",
    ])
    (DST / "data.yaml").write_text(data_yaml, encoding="utf-8")
    print("classes:", names)
    print("wrote:", DST / "data.yaml")


if __name__ == "__main__":
    main()