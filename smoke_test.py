"""End-to-end sanity check on a tiny synthetic dataset (no downloads needed, ~1 minute on CPU).

    python smoke_test.py

Creates fake 'leaf' images for 3 classes, trains for 1+1 epochs, runs evaluate and a prediction
with Grad-CAM. It only proves the pipeline runs; the accuracy numbers are meaningless.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("smoke_data")
OUT = Path("models_smoke")
CLASSES = ["Tomato___healthy", "Tomato___Early_blight", "Tomato___Late_blight"]


def make_images(n_per_class=40):
    shutil.rmtree(ROOT, ignore_errors=True)
    rng = np.random.default_rng(0)
    for ci, cls in enumerate(CLASSES):
        (ROOT / cls).mkdir(parents=True)
        for i in range(n_per_class):
            img = Image.new("RGB", (256, 256), (200, 200, 200))
            d = ImageDraw.Draw(img)
            d.ellipse((30, 30, 226, 226), fill=(40, 140 + int(rng.integers(0, 40)), 50))
            for _ in range(ci * 4):  # more brown spots for the "diseased" classes
                x, y = rng.integers(60, 190, 2)
                d.ellipse((x, y, x + 20, y + 20), fill=(110, 70, 30))
            img.save(ROOT / cls / f"{i}.jpg")


def run(*args):
    print("\n$", " ".join(args))
    subprocess.run([sys.executable, *args], check=True)


if __name__ == "__main__":
    make_images()
    run("train.py", "--data", str(ROOT), "--out", str(OUT), "--epochs-head", "1",
        "--epochs-ft", "1", "--workers", "0")
    run("evaluate.py", "--data", str(ROOT), "--models", str(OUT))
    run("predict.py", str(ROOT / CLASSES[1] / "0.jpg"), "--model", str(OUT), "--gradcam")
    print("\nSmoke test passed.")
