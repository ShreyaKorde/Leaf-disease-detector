"""Grad-CAM heatmaps for the MobileNetV2 classifier (shows which leaf region drove the prediction)."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def grad_cam(model, x: torch.Tensor, class_idx: int | None = None):
    """x: (1, 3, H, W) normalised tensor. Returns (heatmap in [0,1] of shape (h, w), class_idx)."""
    model.eval()
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        feats = model.features(x)           # (1, 1280, 7, 7)
        feats.retain_grad()
        pooled = F.adaptive_avg_pool2d(feats, 1).flatten(1)
        logits = model.classifier(pooled)
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        model.zero_grad()
        logits[0, class_idx].backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)        # channel importance
    cam = F.relu((weights * feats).sum(dim=1))[0].detach().cpu().numpy()
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    return cam, class_idx


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a heatmap onto the (RGB) image."""
    rgb = np.array(img.convert("RGB"))
    heat = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(heat, 0, 1)), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return Image.fromarray(np.uint8((1 - alpha) * rgb + alpha * heat))
