"""Generate deterministic synthetic images for image-processing experiments.

Run with: python make_samples.py
"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "samples")
W, H = 960, 640


def save(array, name):
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(
        os.path.join(OUT, name), format="PNG", optimize=True
    )
    print("wrote samples/" + name)


def lighting(shape, left=1.05, right=0.55):
    """Create a smooth left-to-right brightness ramp."""
    rows, cols = shape
    return np.repeat(np.linspace(left, right, cols)[None, :], rows, axis=0)


def scene():
    """Create shapes under uneven illumination with mild deterministic grain."""
    img = Image.new("L", (W, H), 232)
    draw = ImageDraw.Draw(img)
    draw.ellipse((90, 120, 330, 360), fill=54)
    draw.rectangle((400, 150, 640, 400), fill=76)
    draw.polygon([(700, 400), (860, 400), (780, 170)], fill=40)
    draw.rectangle((0, 470, W, H), fill=196)
    draw.ellipse((120, 500, 200, 580), fill=110)
    draw.rectangle((700, 500, 880, 570), fill=88)
    gray = np.asarray(img, dtype=np.float64) * lighting((H, W))
    gray += np.random.default_rng(7).normal(0, 4.0, gray.shape)
    return np.dstack([gray, gray * 0.99, gray * 0.96])


def page():
    """Create a synthetic document page with uneven lighting and specks."""
    img = Image.new("L", (W, H), 246)
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(3)
    y = 60
    while y < H - 60:
        x = 70
        while x < W - 90:
            width = int(rng.integers(28, 74))
            draw.rectangle((x, y, min(x + width, W - 90), y + 13), fill=32)
            x += width + int(rng.integers(10, 20))
        y += 34
    draw.rectangle((60, 40, W - 60, 46), fill=60)
    gray = np.asarray(img, dtype=np.float64) * lighting((H, W), 1.02, 0.42)
    gray[rng.random(gray.shape) < 0.004] = 255.0
    return np.dstack([gray, gray, gray * 0.99])


def detail():
    """Create fine rings, a grid, and a gradient for frequency experiments."""
    yy, xx = np.mgrid[0:H, 0:W]
    rings = 128 + 90 * np.sin(np.sqrt((xx - W * 0.32) ** 2 + (yy - H * 0.45) ** 2) / 5.5)
    grid = np.where(((xx % 40) < 2) | ((yy % 40) < 2), 40.0, 0.0)
    shade = 210 - 120 * (xx / W)
    gray = 0.62 * rings + 0.30 * (shade - grid)
    img = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    draw.rectangle((600, 60, 900, 300), outline=25, width=4)
    draw.text((620, 120), "IMAGE PROJECT", fill=20)
    draw.line((600, 340, 900, 420), fill=15, width=3)
    draw.line((600, 420, 900, 340), fill=15, width=3)
    gray = np.asarray(img.filter(ImageFilter.GaussianBlur(0.4)), dtype=np.float64)
    return np.dstack([gray, gray, gray])


if __name__ == "__main__":
    save(scene(), "scene.png")
    save(page(), "page.png")
    save(detail(), "detail.png")
