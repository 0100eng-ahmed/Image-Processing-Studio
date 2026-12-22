"""
filters.py -- the spatial-domain operations, written out in plain NumPy.

An image is a numpy array shaped (rows, cols, 3), float64, values 0..255.
Every function takes an image and returns a NEW image, so the window can always
re-run any filter from the original.

Sections, in the order they appear in the file:
    helpers
    image basics: grayscale conversions, channels
    geometry: resizing (direct / reverse mapping, 0-order / 1-order)
    pixel operations and histograms
    neighbourhood: quantization, smoothing, edges and sharpening
    display helper: the histogram chart
"""

import numpy as np


# =========================================================== helpers

def clamp(img):
    """Keep every value inside 0..255 (cut-off, no wrap-around)."""
    return np.clip(img, 0, 255)

def to_gray(img):
    """Luminance: 0.3 R + 0.59 G + 0.11 B."""
    return 0.3 * img[:, :, 0] + 0.59 * img[:, :, 1] + 0.11 * img[:, :, 2]

def gray_to_rgb(gray):
    """A single channel copied three times, so it can be shown as an RGB image."""
    return np.dstack([gray, gray, gray])

def normalize(img):
    """Stretch the result to 0..255 (the post-processing step used after masks)."""
    low, high = img.min(), img.max()
    if high - low < 1e-9:
        return np.zeros_like(img)
    return (img - low) * (255.0 / (high - low))

def histogram(img):
    """How many pixels carry each intensity 0..255."""
    values = to_gray(img).astype(np.int32).ravel()
    return np.bincount(values, minlength=256)[:256].astype(np.float64)

def cdf_of(counts):
    """Running sum of a histogram, divided by the total -> 0..1."""
    total = counts.sum()
    if total <= 0:
        return np.zeros_like(counts)
    return np.cumsum(counts) / total

def same_size(img, like):
    """Nearest-neighbour resize of img to the size of `like` (needed before adding)."""
    if img.shape[:2] == like.shape[:2]:
        return img
    return resize_reverse_0(img, like.shape[1] / img.shape[1], like.shape[0] / img.shape[0])


# ============================================ image basics

def grayscale(img, method="luminance"):
    """Convert to gray.  There are five common recipes."""
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    if method == "average":
        gray = (r + g + b) / 3.0
    elif method == "luminance":
        gray = 0.3 * r + 0.59 * g + 0.11 * b
    elif method == "max":
        gray = np.maximum(np.maximum(r, g), b)
    elif method == "min":
        gray = np.minimum(np.minimum(r, g), b)
    else:                                   # desaturation
        gray = (np.maximum(np.maximum(r, g), b) + np.minimum(np.minimum(r, g), b)) / 2.0
    return gray_to_rgb(gray)

def channel_gray(img, which="red"):
    """One colour channel on its own, copied into all three so it reads as gray."""
    index = {"red": 0, "green": 1, "blue": 2}[which]
    return gray_to_rgb(img[:, :, index])


def rgb_split(img):
    """One picture per colour channel: R, G and B on their own."""
    red = np.zeros_like(img)
    red[:, :, 0] = img[:, :, 0]
    green = np.zeros_like(img)
    green[:, :, 1] = img[:, :, 1]
    blue = np.zeros_like(img)
    blue[:, :, 2] = img[:, :, 2]
    return [("Red channel", red), ("Green channel", green), ("Blue channel", blue)]


# ============================================ geometry

def resize_direct_0(img, fx, fy):
    """0-order direct mapping: every new pixel copies one old pixel (repeat)."""
    rows = np.clip(np.floor(np.arange(int(round(img.shape[0] * fy))) / fy).astype(np.int32),
                   0, img.shape[0] - 1)
    cols = np.clip(np.floor(np.arange(int(round(img.shape[1] * fx))) / fx).astype(np.int32),
                   0, img.shape[1] - 1)
    return img[rows][:, cols]

def resize_reverse_0(img, fx, fy):
    """0-order reverse mapping: for each new pixel ask which old pixel it came from."""
    new_h, new_w = int(round(img.shape[0] * fy)), int(round(img.shape[1] * fx))
    row_ratio, col_ratio = img.shape[0] / new_h, img.shape[1] / new_w
    old_rows = np.clip(np.round(np.arange(new_h) * row_ratio).astype(np.int32), 0, img.shape[0] - 1)
    old_cols = np.clip(np.round(np.arange(new_w) * col_ratio).astype(np.int32), 0, img.shape[1] - 1)
    return img[old_rows][:, old_cols]

def resize_reverse_1(img, fx, fy):
    """1-order reverse mapping = bilinear: mix the 4 neighbours around the source point."""
    new_h, new_w = int(round(img.shape[0] * fy)), int(round(img.shape[1] * fx))
    row_ratio, col_ratio = img.shape[0] / new_h, img.shape[1] / new_w
    old_x = np.clip(np.arange(new_h) * row_ratio, 0, img.shape[0] - 1)
    old_y = np.clip(np.arange(new_w) * col_ratio, 0, img.shape[1] - 1)
    x1 = np.floor(old_x).astype(np.int32)
    x2 = np.minimum(x1 + 1, img.shape[0] - 1)
    y1 = np.floor(old_y).astype(np.int32)
    y2 = np.minimum(y1 + 1, img.shape[1] - 1)
    fx_frac = (old_x - x1)[:, None, None]
    fy_frac = (old_y - y1)[None, :, None]
    p1, p2 = img[x1][:, y1], img[x1][:, y2]
    p3, p4 = img[x2][:, y1], img[x2][:, y2]
    z1 = p1 * (1 - fy_frac) + p2 * fy_frac
    z2 = p3 * (1 - fy_frac) + p4 * fy_frac
    return clamp(z1 * (1 - fx_frac) + z2 * fx_frac)

def resize_direct_1(img, fx, fy):
    """1-order direct mapping: interpolate the values that fall between two pixels.

    For every new pixel we know which two old pixels it sits between and how far
    it is from the first one (i / Factor), so the value is start + (end-start)*i/Factor.
    """
    new_h, new_w = int(round(img.shape[0] * fy)), int(round(img.shape[1] * fx))

    # columns: for each new column, the two old columns around it and the fraction
    block = np.floor(np.arange(new_w) / fx).astype(np.int32)
    pos = np.arange(new_w) - block * fx
    left = np.clip(block, 0, img.shape[1] - 1)
    right = np.clip(block + 1, 0, img.shape[1] - 1)
    frac_cols = (pos / fx)[None, :, None]
    wide = img[:, left] * (1 - frac_cols) + img[:, right] * frac_cols

    # rows: same idea, now on the intermediate image
    block = np.floor(np.arange(new_h) / fy).astype(np.int32)
    pos = np.arange(new_h) - block * fy
    top = np.clip(block, 0, img.shape[0] - 1)
    bottom = np.clip(block + 1, 0, img.shape[0] - 1)
    frac_rows = (pos / fy)[:, None, None]
    tall = wide[top] * (1 - frac_rows) + wide[bottom] * frac_rows
    return clamp(np.round(tall))


# ============================================ pixel operations

def brightness(img, offset):
    """New value = old value + offset, then cut-off at 0 and 255."""
    return clamp(img + offset)

def power_law(img, gamma):
    """Gamma: the value is normalized to 0..1 first, then out = 255 * (in/255)**gamma."""
    return clamp(255.0 * np.power(img / 255.0, gamma))

def contrast_stretch(img, clip_percent=1.0):
    """Contrast stretch: map [old min, old max] onto [0, 255] linearly."""
    low = np.percentile(img, clip_percent)
    high = np.percentile(img, 100.0 - clip_percent)
    if high - low < 1e-9:
        return img.copy()
    return clamp((img - low) * (255.0 / (high - low)))

def contrast_shrink(img, new_min=64.0, new_max=192.0):
    """Contrast shrink: squeeze the range into [new_min, new_max].

    Same formula as the stretch:
        new = (old - old_min) * ((new_max - new_min) / (old_max - old_min)) + new_min
    The only difference is that new_max - new_min is SMALLER than the old range,
    so the histogram gets narrower instead of wider.  Values pushed past 0 or
    255 are cut off, so the result stays a valid 8-bit picture.
    """
    old_min, old_max = float(img.min()), float(img.max())
    if old_max - old_min < 1e-9:
        return img.copy()
    new = (img - old_min) * ((new_max - new_min) / (old_max - old_min)) + new_min
    return clamp(new)

def negative(img):
    """New value = 255 - old value."""
    return clamp(255.0 - img)

def equalize(img):
    """Histogram equalisation, channel by channel, in six steps."""
    out = np.empty_like(img)
    for channel in range(3):
        plane = img[:, :, channel]
        counts = np.bincount(plane.astype(np.int32).ravel(), minlength=256).astype(np.float64)
        running = np.cumsum(counts)                       # step 2
        first = running[running > 0][0] if np.any(running > 0) else 0.0
        span = running[-1] - first
        if span <= 0:
            out[:, :, channel] = plane
            continue
        lookup = (running - first) / span * 255.0         # steps 3, 4 and 5
        out[:, :, channel] = lookup[plane.astype(np.int32)]
    return clamp(out)

def match_histogram(img, reference):
    """Histogram matching: equalize both, then map each level onto its match."""
    reference = same_size(reference, img)
    out = np.empty_like(img)
    for channel in range(3):
        src = img[:, :, channel].astype(np.int32)
        ref = reference[:, :, channel].astype(np.int32)
        src_cdf = cdf_of(np.bincount(src.ravel(), minlength=256).astype(np.float64))
        ref_cdf = cdf_of(np.bincount(ref.ravel(), minlength=256).astype(np.float64))
        lookup = np.interp(src_cdf, ref_cdf, np.arange(256))
        out[:, :, channel] = lookup[src]
    return clamp(out)

def add_images(img, other):
    """Image algebra: resize, add pixel by pixel, then normalize the range."""
    return clamp(img + same_size(other, img))

def subtract_images(img, other):
    """Image algebra: resize, subtract pixel by pixel, then cut-off at 0."""
    return clamp(img - same_size(other, img))


# ============================================ quantization and smoothing

def quantize(img, bits):
    """Quantization: keep only 2**bits grey levels.

    gap = 256 / levels,  index = floor(value / gap),  new value = index * gap.
    """
    levels = 2 ** int(bits)
    gap = 256.0 / levels
    index = np.floor(img / gap)
    return clamp(index * gap)

# Outside-image pixels use the nearest edge pixel for every mask operation.
def _pad(img, k):
    """Pad the image with its nearest edge pixels so the mask fits."""
    r = k // 2
    return np.pad(img, ((r, r), (r, r), (0, 0)), mode="edge")

def smooth_mean(img, k=3):
    """Mean (averaging) filter: each pixel becomes the average of its k x k window."""
    if k % 2 == 0:
        k += 1
    padded = _pad(img, k)
    total = np.zeros_like(img)
    for dy in range(k):
        for dx in range(k):
            total += padded[dy:dy + img.shape[0], dx:dx + img.shape[1]]
    return clamp(total / (k * k))

def gaussian_mask(sigma):
    """Weighted (Gaussian) mask: N = int(3.7*sigma - 0.5), mask size = 2N+1."""
    n = int(3.7 * sigma - 0.5)
    size = 2 * n + 1
    axis = np.arange(-n, n + 1, dtype=np.float64)
    x, y = np.meshgrid(axis, axis)
    mask = (1.0 / (2 * np.pi * sigma ** 2)) * np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return mask / mask.sum()          # normalised so the sum of the weights is 1

def smooth_gaussian(img, sigma=1.0):
    """Weighted filter: multiply each neighbour by its Gaussian weight and add up."""
    mask = gaussian_mask(sigma)
    k = mask.shape[0]
    padded = _pad(img, k)
    out = np.zeros_like(img)
    for dy in range(k):
        for dx in range(k):
            out += mask[dy, dx] * padded[dy:dy + img.shape[0], dx:dx + img.shape[1]]
    return clamp(out)

def _window_reduce(img, k, reduce, strip=64):
    """Apply a function over every k x k window, in horizontal strips.

    Working in strips keeps the memory small: we never build one huge
    (k*k, rows, cols, 3) array for the whole picture at once.
    """
    if k % 2 == 0:
        k += 1
    padded = _pad(img, k)
    out = np.empty_like(img)
    for row in range(0, img.shape[0], strip):
        last = min(row + strip, img.shape[0])
        stack = np.empty((k * k, last - row, img.shape[1], 3), dtype=np.float32)
        n = 0
        for dy in range(k):
            for dx in range(k):
                stack[n] = padded[dy + row:dy + last, dx:dx + img.shape[1]]
                n += 1
        out[row:last] = reduce(stack)
    return clamp(out)

def smooth_median(img, k=3):
    """Median filter (non-linear): the middle value of the window."""
    return _window_reduce(img, k, lambda s: np.median(s, axis=0))

def smooth_min(img, k=3):
    """Min filter (non-linear): the darkest value in the window."""
    return _window_reduce(img, k, lambda s: s.min(axis=0))

def smooth_max(img, k=3):
    """Max filter (non-linear): the brightest value in the window."""
    return _window_reduce(img, k, lambda s: s.max(axis=0))


# ============================================ edges, lines, sharpening

def convolve(img, mask):
    """Apply a mask using the nearest edge pixels outside the image."""
    k = mask.shape[0]
    r = k // 2
    padded = np.pad(img, ((r, r), (r, r), (0, 0)), mode="edge")
    out = np.zeros_like(img)
    for dy in range(k):
        for dx in range(k):
            weight = mask[dy, dx]
            if weight != 0:
                out += weight * padded[dy:dy + img.shape[0], dx:dx + img.shape[1]]
    return out

def _convolve_gray(img, mask):
    """Convolve only the luminance channel (edges are found on brightness)."""
    gray = gray_to_rgb(to_gray(img))
    return convolve(gray, mask)[:, :, 0]

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
LAPLACIAN_4 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
LAPLACIAN_8 = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64)
POINT_MASK = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64)

LINE_MASKS = {
    "Horizontal": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], dtype=np.float64),
    "Vertical": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], dtype=np.float64),
    "Diagonal \\": np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], dtype=np.float64),
    "Diagonal /": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=np.float64),
}

def edge_sobel(img):
    """Sobel: gradient in x and in y, then the magnitude sqrt(gx^2 + gy^2)."""
    gx = _convolve_gray(img, SOBEL_X)
    gy = _convolve_gray(img, SOBEL_Y)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return gray_to_rgb(normalize(magnitude))

def edge_prewitt(img):
    """Prewitt: same idea as Sobel with simpler weights."""
    gx = _convolve_gray(img, PREWITT_X)
    gy = _convolve_gray(img, PREWITT_Y)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return gray_to_rgb(normalize(magnitude))

def edge_laplacian(img, eight=False):
    """Laplacian: the second derivative, one mask with a positive centre."""
    mask = LAPLACIAN_8 if eight else LAPLACIAN_4
    return gray_to_rgb(normalize(_convolve_gray(img, mask)))

def detect_points(img):
    """Point detection: a lone bright point gives a strong response."""
    return gray_to_rgb(normalize(_convolve_gray(img, POINT_MASK)))

def detect_lines(img, direction="Horizontal"):
    """Line detection: one mask per direction, then normalization."""
    return gray_to_rgb(normalize(_convolve_gray(img, LINE_MASKS[direction])))

def sharpen_laplacian(img):
    """Sharpening: add the Laplacian back to the original image."""
    detail = gray_to_rgb(_convolve_gray(img, LAPLACIAN_4))
    return clamp(img + detail)

def unsharp_mask(img, sigma=2.0):
    """Unsharp masking: original + (original - blurred)."""
    blurred = smooth_gaussian(img, sigma)
    return clamp(img + (img - blurred))


# ============================================ display helper (the window uses it)

def histogram_chart(before, after, width=720, height=380):
    """Draw two histograms as a picture, so the window can show them like any
    other result.  Red curve = `before`, green curve = `after`.

    It returns a normal (rows, cols, 3) array, which is why the Histogram
    button needs no special drawing code in the window at all.
    """
    canvas = np.full((height, width, 3), 18.0)
    left, right, top, bottom = 34, 12, 14, 24
    plot_w = width - left - right
    plot_h = height - top - bottom

    for k in range(5):                       # vertical grid: 0, 64, 128, 192, 255
        x = left + int(round((plot_w - 1) * k / 4.0))
        canvas[top:top + plot_h, x] = 44.0
    for k in range(4):                       # horizontal grid
        y = top + int(round((plot_h - 1) * k / 3.0))
        canvas[y, left:left + plot_w] = 32.0

    counts_before = histogram(before)
    counts_after = histogram(after)
    peak = max(counts_before.max(), counts_after.max(), 1.0)

    def draw(counts, colour):
        """Join the 256 counts with a straight line, pixel by pixel."""
        xs = left + (np.arange(256) / 255.0) * (plot_w - 1)
        ys = top + plot_h - 1 - (counts / peak) * (plot_h - 2)
        for i in range(255):
            x0, x1 = int(round(xs[i])), int(round(xs[i + 1]))
            y0, y1 = int(round(ys[i])), int(round(ys[i + 1]))
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for s in range(steps + 1):
                x = x0 + int(round((x1 - x0) * s / steps))
                y = y0 + int(round((y1 - y0) * s / steps))
                if left <= x < left + plot_w and top <= y < top + plot_h:
                    canvas[y, x] = colour

    draw(counts_before, (255.0, 108.0, 108.0))
    draw(counts_after, (86.0, 236.0, 186.0))
    return canvas
