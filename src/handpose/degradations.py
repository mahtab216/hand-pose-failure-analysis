"""Controlled image degradations that mimic hard egocentric footage.

Each function takes a BGR uint8 image and returns a new image, so results are
reproducible given the same seed.
"""
import cv2
import numpy as np


def motion_blur(img, length=15, angle=0.0):
    """Linear motion blur. `length` is the blur extent in pixels."""
    length = max(1, int(length))
    if length == 1:
        return img.copy()
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    center = (length / 2 - 0.5, length / 2 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    total = kernel.sum()
    if total == 0:
        return img.copy()
    return cv2.filter2D(img, -1, kernel / total)


def occlude(img, keypoints_2d, size_frac=0.3, rng=None):
    """Paste a gray square centred on a random keypoint.

    Returns (image, occluded_mask) where occluded_mask[i] is True if keypoint i
    falls inside the square, so errors can be split into occluded and visible
    joints. `size_frac` is the square side as a fraction of the image width.
    """
    rng = np.random.default_rng() if rng is None else rng
    h, w = img.shape[:2]
    side = int(round(size_frac * w))
    kp = np.asarray(keypoints_2d, dtype=float)
    cx, cy = kp[rng.integers(len(kp))]
    x0, x1 = int(cx - side / 2), int(cx + side / 2)
    y0, y1 = int(cy - side / 2), int(cy + side / 2)
    out = img.copy()
    out[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 127
    mask = (kp[:, 0] >= x0) & (kp[:, 0] < x1) & (kp[:, 1] >= y0) & (kp[:, 1] < y1)
    return out, mask


def downscale(img, factor=2):
    """Lose detail by shrinking then enlarging back to the original size."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // factor), max(1, h // factor)),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def gaussian_noise(img, sigma=10.0, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)
