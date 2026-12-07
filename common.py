"""Shared helpers used by train.py, evaluate.py and app.py."""
import numpy as np
import torch
from torch import nn
from torchvision import models

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]  # ImageNet statistics (MobileNetV2 was pretrained with these)
STD = [0.229, 0.224, 0.225]
SEED = 42
VAL_FRAC = 0.2


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """MobileNetV2 with a fresh classification head."""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, num_classes),
    )
    return model


def split_indices(n: int, val_frac: float = VAL_FRAC, seed: int = SEED):
    """Deterministic train/val split so train.py and evaluate.py agree."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(n * val_frac)
    return idx[n_val:].tolist(), idx[:n_val].tolist()
