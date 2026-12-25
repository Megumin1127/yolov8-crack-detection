"""White-box PGD on the fine-tuned YOLOv8 detector (validation split).

This is the iterative version of the FGSM script: repeat sign-gradient steps of
size alpha, then project the perturbation back into the L-inf ball of radius eps
around the original image and into valid pixel range [0, 1].

Deterministic start from the clean image (no random noise) for a simple,
reproducible classroom demo. This is not an evaluation of real-world robustness.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch.utils.data import DataLoader

from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import DEFAULT_CFG_DICT, YAML


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs" / "detect" / "crack_v8n_e30" / "weights" / "best.pt"
DATA_YAML = ROOT / "datasets" / "crack_yolo" / "data.yaml"
LABELS_DIR = ROOT / "datasets" / "crack_yolo" / "labels" / "val"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eps255", type=float, required=True, help="L-inf radius in 0-255 gray levels")
    parser.add_argument("--alpha255", type=float, required=True, help="step size in 0-255 gray levels")
    parser.add_argument("--steps", type=int, default=10, help="number of PGD iterations")
    parser.add_argument("--out", required=True, help="output directory for adversarial dataset")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    img_out = out / "images" / "val"
    lbl_out = out / "labels" / "val"
    if img_out.exists() and any(img_out.iterdir()):
        raise SystemExit(f"Output already contains images: {img_out}. Use a new --out directory.")
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    eps = args.eps255 / 255.0
    alpha = args.alpha255 / 255.0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"PGD eps={args.eps255}/255={eps:.10f}, alpha={args.alpha255}/255={alpha:.10f}, steps={args.steps}, device={device}")

    yolo = YOLO(str(WEIGHTS))
    model = yolo.model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    train_args = YAML.load(str(ROOT / "runs" / "detect" / "crack_v8n_e30" / "args.yaml"))
    model.args = SimpleNamespace(
        box=float(train_args["box"]),
        cls=float(train_args["cls"]),
        dfl=float(train_args["dfl"]),
    )

    cfg = get_cfg({**DEFAULT_CFG_DICT, "mode": "val"})
    cfg.imgsz = 640
    cfg.task = "detect"
    cfg.rect = False
    data = check_det_dataset(str(DATA_YAML), split="val")
    ds = build_yolo_dataset(cfg, data["val"], args.batch, data, mode="val", rect=False, stride=32)
    loader = DataLoader(ds, batch_size=args.batch, collate_fn=ds.collate_fn, shuffle=False, num_workers=0)

    n = 0
    for bi, batch in enumerate(loader):
        batch2 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items() if k != "img"}
        x0 = batch["img"].to(device).float().div(255).detach()
        x_adv = x0.clone()

        for step in range(args.steps):
            x_adv.requires_grad_(True)
            with torch.enable_grad():
                preds = model(x_adv)
                loss, _ = model.loss(batch2, preds)
                loss.sum().backward()
            with torch.no_grad():
                x_adv = x_adv + alpha * x_adv.grad.sign()
                x_adv = torch.min(torch.max(x_adv, x0 - eps), x0 + eps).clamp_(0, 1)
            x_adv = x_adv.detach()

        arr = (x_adv.cpu() * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        for a, im_file in zip(arr, batch["im_file"]):
            stem = Path(im_file).stem
            Image.fromarray(a).save(img_out / f"{stem}.png")
            label = LABELS_DIR / f"{stem}.txt"
            (lbl_out / label.name).write_bytes(label.read_bytes())
            n += 1
        print(f"batch {bi + 1}, processed {n} images", flush=True)

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/val\nval: images/val\nnc: 1\nnames: [\"crack\"]\n",
        encoding="utf-8",
    )
    print(f"Wrote {n} adversarial images and labels to {out}")


if __name__ == "__main__":
    main()
