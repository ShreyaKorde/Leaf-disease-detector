"""Train MobileNetV2 (transfer learning) on a folder-per-class leaf dataset.

Usage:
    python train.py --data data/PlantVillage --out models
    python train.py --data data/PlantVillage --out models_baseline --no-aug   # for comparison
"""
import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from augment import CVAugment
from common import IMG_SIZE, MEAN, SEED, STD, build_model, get_device, split_indices


def make_transforms(use_aug: bool):
    train = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if use_aug:
        train += [CVAugment(), transforms.RandomHorizontalFlip()]
    train += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    val = [transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
           transforms.Normalize(MEAN, STD)]
    return transforms.Compose(train), transforms.Compose(val)


def run_epoch(model, loader, criterion, device, optimizer=None, freeze_features=False):
    training = optimizer is not None
    model.train(training)
    if training and freeze_features:
        model.features.eval()  # keep BatchNorm statistics of the frozen backbone fixed
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with one sub-folder per class")
    ap.add_argument("--out", default="models")
    ap.add_argument("--epochs-head", type=int, default=3, help="phase 1: train classifier only")
    ap.add_argument("--epochs-ft", type=int, default=7, help="phase 2: fine-tune whole network")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-aug", action="store_true", help="disable OpenCV augmentation (baseline)")
    args = ap.parse_args()

    if not Path(args.data).is_dir():
        raise SystemExit(f"Dataset folder not found: {args.data}")
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print("Device:", device)

    train_tf, val_tf = make_transforms(not args.no_aug)
    full_train = datasets.ImageFolder(args.data, transform=train_tf)
    full_val = datasets.ImageFolder(args.data, transform=val_tf)
    class_names = full_train.classes
    tr_idx, va_idx = split_indices(len(full_train))
    train_loader = DataLoader(Subset(full_train, tr_idx), batch_size=args.batch,
                              shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(Subset(full_val, va_idx), batch_size=args.batch,
                            shuffle=False, num_workers=args.workers)
    print(f"{len(class_names)} classes | {len(tr_idx)} train | {len(va_idx)} val images")
    (out / "class_names.json").write_text(json.dumps(class_names, indent=2))

    model = build_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    best_acc = 0.0

    phases = [
        ("head", args.epochs_head, 1e-3, True),
        ("finetune", args.epochs_ft, 1e-4, False),
    ]
    for name, epochs, lr, freeze in phases:
        for p in model.features.parameters():
            p.requires_grad = not freeze
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=lr)
        for ep in range(1, epochs + 1):
            tl, ta = run_epoch(model, train_loader, criterion, device, optimizer, freeze)
            vl, va = run_epoch(model, val_loader, criterion, device)
            for k, v in zip(history, (ta, va, tl, vl)):
                history[k].append(v)
            print(f"[{name} {ep}/{epochs}] train acc {ta:.4f} loss {tl:.4f} | "
                  f"val acc {va:.4f} loss {vl:.4f}")
            if va > best_acc:
                best_acc = va
                torch.save(model.state_dict(), out / "model.pt")

    print(f"Best validation accuracy: {best_acc:.4f}")

    # ---- reports from the best checkpoint ----
    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in val_loader:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
            labels += y.tolist()
    report = classification_report(labels, preds, target_names=class_names, digits=4)
    (out / "classification_report.txt").write_text(report)
    print(report)

    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(cm, cmap="Blues")
    ticks = range(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (validation)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["train_acc"], label="train")
    axes[0].plot(history["val_acc"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[1].plot(history["train_loss"], label="train")
    axes[1].plot(history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "history.png", dpi=150)
    plt.close(fig)

    (out / "metrics.json").write_text(json.dumps({"best_val_acc": best_acc,
                                                  "augmentation": not args.no_aug}, indent=2))


if __name__ == "__main__":
    main()
