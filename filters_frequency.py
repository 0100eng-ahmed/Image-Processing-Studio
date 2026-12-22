"""Frequency-domain filtering utilities based on the 2-D Fast Fourier Transform."""

import numpy as np

from filters import to_gray, gray_to_rgb, clamp, normalize


def distance_map(shape):
    """Return each frequency coordinate's distance from the spectrum centre."""
    rows, cols = shape
    y = np.arange(rows)[:, None] - rows // 2
    x = np.arange(cols)[None, :] - cols // 2
    return np.sqrt(y ** 2 + x ** 2)


def lowpass_mask(shape, kind="ideal", d0=30, order=2):
    """Build an ideal, Butterworth, or Gaussian low-pass frequency mask."""
    d = distance_map(shape)
    if kind == "ideal":
        return (d <= d0).astype(np.float64)
    if kind == "butterworth":
        return 1.0 / (1.0 + (d / max(d0, 1e-6)) ** (2 * order))
    return np.exp(-(d ** 2) / (2.0 * d0 ** 2))


def spectrum(img):
    """Return a log-scaled magnitude spectrum for display."""
    gray = to_gray(img)
    shifted = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log1p(np.abs(shifted))
    return gray_to_rgb(normalize(magnitude))


def frequency_filter(img, kind="ideal", d0=30, order=2, highpass=False):
    """Apply a low-pass or complementary high-pass filter in the frequency domain."""
    gray = to_gray(img)
    shifted = np.fft.fftshift(np.fft.fft2(gray))
    mask = lowpass_mask(gray.shape, kind, d0, order)
    if highpass:
        mask = 1.0 - mask
    filtered = shifted * mask
    out = np.real(np.fft.ifft2(np.fft.ifftshift(filtered)))
    return gray_to_rgb(normalize(out) if highpass else clamp(out))
