"""Compare models on the clean validation set and on a harsh-lighting version of it.

Usage:
    python evaluate.py --data data/PlantVillage --models models_baseline models

Prints a markdown table; use the numbers on your resume (A% -> B% under harsh conditions).
"""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from augment import CVAugment
from common import IMG_SIZE, MEAN, STD, build_model, get_device, split_indices


def accuracy(model, loader, device):
    model.eval()
    correct = n = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += (pred == y).sum().item()
            n += y.numel()
    return correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="one or more model directories")
    args = ap.parse_args()
    device = get_device()

    tail = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    clean_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE))] + tail)
    # Simulated outdoor conditions: strong brightness swings + rotation, no background filter.
    harsh_tf = transforms.Compose(
        [transforms.Resize((IMG_SIZE, IMG_SIZE)),
         CVAugment(p_rotate=1.0, p_bright=1.0, p_bg=0.0, max_angle=40, bright_range=(0.4, 1.7))]
        + tail)

    rows = []
    for mdir in args.models:
        mdir = Path(mdir)
        names = json.loads((mdir / "class_names.json").read_text())
        model = build_model(len(names), pretrained=False).to(device)
        model.load_state_dict(torch.load(mdir / "model.pt", map_location=device))
        accs = []
        for tf in (clean_tf, harsh_tf):
            ds = datasets.ImageFolder(args.data, transform=tf)
            assert ds.classes == names, "class list differs from the one used for training"
            _, val_idx = split_indices(len(ds))
            loader = DataLoader(Subset(ds, val_idx), batch_size=64, num_workers=0)
            random.seed(0)  # identical perturbations for every model
            accs.append(accuracy(model, loader, device))
        rows.append((mdir.name, *accs))

    print("\n| Model | Clean val acc | Harsh-lighting val acc |")
    print("|---|---|---|")
    for name, clean, harsh in rows:
        print(f"| {name} | {clean * 100:.2f}% | {harsh * 100:.2f}% |")


if __name__ == "__main__":
    main()
