"""OpenCV augmentations to make the model robust to outdoor conditions."""
import random

import cv2
import numpy as np
from PIL import Image


class CVAugment:
    """PIL -> PIL transform: random rotation, brightness scaling, background filtering."""

    def __init__(self, p_rotate=0.7, p_bright=0.8, p_bg=0.4,
                 max_angle=30, bright_range=(0.5, 1.5)):
        self.p_rotate = p_rotate
        self.p_bright = p_bright
        self.p_bg = p_bg
        self.max_angle = max_angle
        self.bright_range = bright_range

    @staticmethod
    def rotate(arr, angle):
        h, w = arr.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(arr, m, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)

    @staticmethod
    def scale_brightness(arr, factor, shift=0):
        # out = clip(arr * factor + shift)
        return cv2.convertScaleAbs(arr, alpha=factor, beta=shift)

    @staticmethod
    def filter_background(arr, fill=None):
        """Heuristic HSV mask: keep green/yellow/brown leaf pixels, flatten the rest.
        If the mask removes almost everything, leave the image untouched."""
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (10, 40, 30), (95, 255, 255))
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # fill small holes (lesions)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # drop speckle noise
        if mask.mean() / 255 < 0.15:
            return arr
        out = arr.copy()
        out[mask == 0] = fill if fill is not None else random.randint(90, 180)
        return out

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img.convert("RGB"))
        if random.random() < self.p_rotate:
            arr = self.rotate(arr, random.uniform(-self.max_angle, self.max_angle))
        if random.random() < self.p_bright:
            arr = self.scale_brightness(arr, random.uniform(*self.bright_range),
                                        random.randint(-20, 20))
        if random.random() < self.p_bg:
            arr = self.filter_background(arr)
        return Image.fromarray(arr)
