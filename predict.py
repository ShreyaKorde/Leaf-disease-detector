"""Command-line prediction.

Usage:
    python predict.py leaf.jpg [more.jpg ...] --model models --gradcam
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from common import IMG_SIZE, MEAN, STD, build_model
from gradcam import grad_cam, overlay

PREPROCESS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="models")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--gradcam", action="store_true", help="save <image>_gradcam.png next to each input")
    args = ap.parse_args()

    mdir = Path(args.model)
    names = json.loads((mdir / "class_names.json").read_text())
    model = build_model(len(names), pretrained=False)
    model.load_state_dict(torch.load(mdir / "model.pt", map_location="cpu"))
    model.eval()

    for path in args.images:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        x = PREPROCESS(img).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        top = torch.topk(probs, k=min(args.topk, len(names)))
        print(f"\n{path}")
        for p, i in zip(top.values, top.indices):
            print(f"  {names[i]:55s} {p.item() * 100:5.1f}%")
        if args.gradcam:
            cam, _ = grad_cam(model, x, int(top.indices[0]))
            out = Path(path).with_name(Path(path).stem + "_gradcam.png")
            overlay(img.resize((IMG_SIZE, IMG_SIZE)), cam).save(out)
            print(f"  heatmap -> {out}")


if __name__ == "__main__":
    main()
