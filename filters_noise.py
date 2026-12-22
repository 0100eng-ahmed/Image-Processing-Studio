"""Noise generation and restoration filters."""

import numpy as np

from filters import clamp, _window_reduce


def add_salt_pepper(img, amount=0.05, rng=None):
    """Replace a fraction of pixels with black or white noise."""
    rng = rng or np.random.default_rng()
    out = img.copy()
    total = img.shape[0] * img.shape[1]
    count = int(total * amount)
    ys = rng.integers(0, img.shape[0], count)
    xs = rng.integers(0, img.shape[1], count)
    half = count // 2
    out[ys[:half], xs[:half]] = 255.0
    out[ys[half:], xs[half:]] = 0.0
    return clamp(out)


def add_gaussian(img, sigma=20.0, rng=None):
    """Add zero-mean Gaussian noise to an image."""
    rng = rng or np.random.default_rng()
    return clamp(img + rng.normal(0.0, sigma, img.shape))


def mean_geometric(img, k=3):
    """Apply a geometric-mean filter using logarithms for numerical stability."""
    return _window_reduce(img, k, lambda s: np.exp(np.mean(np.log(np.maximum(s, 1e-6)), axis=0)))


def midpoint_filter(img, k=3):
    """Replace each pixel by the midpoint between its local minimum and maximum."""
    return _window_reduce(img, k, lambda s: (s.min(axis=0) + s.max(axis=0)) / 2.0)
