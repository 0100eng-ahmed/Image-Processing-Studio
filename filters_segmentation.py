"""Automatic Otsu and manual threshold-based image segmentation."""

import numpy as np

from filters import to_gray, gray_to_rgb


def otsu_threshold(img):
    """Calculate Otsu's threshold by maximizing between-class variance."""
    gray = to_gray(img).astype(np.int32).ravel()
    counts = np.bincount(gray, minlength=256).astype(np.float64)
    total = counts.sum()
    weights = counts / total
    levels = np.arange(256, dtype=np.float64)
    mean_total = np.sum(levels * weights)

    weight_bg = np.cumsum(weights)
    cumulative_mean = np.cumsum(levels * weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_bg = np.where(weight_bg > 0, cumulative_mean / weight_bg, 0.0)
        weight_fg = 1.0 - weight_bg
        mean_fg = np.where(weight_fg > 0, (mean_total - cumulative_mean) / weight_fg, 0.0)
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    return int(np.argmax(np.nan_to_num(between)))


def segment_otsu(img):
    """Return a binary RGB image and the automatically selected threshold."""
    threshold = otsu_threshold(img)
    binary = (to_gray(img) > threshold).astype(np.float64) * 255.0
    return gray_to_rgb(binary), threshold


def segment_manual(img, threshold=128):
    """Return a binary RGB image using the supplied threshold."""
    threshold = float(np.clip(threshold, 0, 255))
    binary = (to_gray(img) > threshold).astype(np.float64) * 255.0
    return gray_to_rgb(binary)
