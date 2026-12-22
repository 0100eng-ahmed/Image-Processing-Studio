"""
main.py -- Image Processing Studio
A small image-processing studio built with PyQt5, NumPy and Pillow.

The window, from top to bottom:

    header      the name, the file that is open, Open / Save
    filter bar  one button per operation, in the order they are presented
    parameters  the sliders and choices of the selected filter
    pictures    Before | After, side by side and as large as possible
    status bar  what just happened, and how long it took

Every operation lives in a filter module as a plain function, so this file only
has to: take the picture, call the function, and show what comes back.
"""

import os
import sys
import time

import numpy as np
from PIL import Image, ImageOps

from PyQt5.QtCore import Qt, QTimer, QRect, QPoint, QSize, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPalette, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QComboBox, QPushButton,
    QSlider, QVBoxLayout, QHBoxLayout, QLayout, QFrame, QFileDialog, QAction,
    QMessageBox, QSizePolicy, QScrollArea, QSplitter,
)

import filters as F
import filters_frequency as FF
import filters_noise as FN
import filters_segmentation as FS

APP_NAME = "Image Processing Studio"

# Where the line between the buttons and the pictures starts out. The bar
# itself hugs its buttons, and the splitter lets the user move that line.
FILTER_AREA_START = 190

# ---------------------------------------------------------------------------
# 1. The filter catalogue.
#    group  : what the filter does (for reading the list, not shown on screen)
#    ref    : the filter needs a second picture
#    params : sliders / drop-downs shown on the right
#    run    : a small function that calls the operation and names the panels
# ---------------------------------------------------------------------------

def slider(key, label, low, high, default, step=1.0, fmt="{:+.0f}", show_if=None):
    return dict(kind="slider", key=key, label=label, low=low, high=high,
                default=default, step=step, fmt=fmt, show_if=show_if)

def choice(key, label, options, default=None):
    return dict(kind="choice", key=key, label=label, options=options,
                default=default or options[0])

def panel(title, array):
    return [(title, array)]


FILTERS = [
    # ---------------------------------------------------------- image basics
    dict(key="gray_luminance", label="Gray scale: luminance", group="Image basics", ref=False, params=[],
         run=lambda v, i, r: panel("Gray scale (luminance)", F.grayscale(i, "luminance"))),
    dict(key="gray_average", label="Gray scale: average", group="Image basics", ref=False, params=[],
         run=lambda v, i, r: panel("Gray scale (average)", F.grayscale(i, "average"))),
    dict(key="gray_max", label="Gray scale: max", group="Image basics", ref=False, params=[],
         run=lambda v, i, r: panel("Gray scale (max)", F.grayscale(i, "max"))),
    dict(key="gray_min", label="Gray scale: min", group="Image basics", ref=False, params=[],
         run=lambda v, i, r: panel("Gray scale (min)", F.grayscale(i, "min"))),
    dict(key="gray_desaturation", label="Gray scale: desaturation", group="Image basics", ref=False, params=[],
         run=lambda v, i, r: panel("Gray scale (desaturation)", F.grayscale(i, "desaturation"))),
    dict(key="gray_red", label="Gray scale: red channel", group="Image basics", ref=False, params=[],
         run=lambda v, i, r: panel("Gray scale (red channel)", F.channel_gray(i, "red"))),
    dict(key="gray_green", label="Gray scale: green channel", group="Image basics", ref=False, params=[],
         run=lambda v, i, r: panel("Gray scale (green channel)", F.channel_gray(i, "green"))),
    dict(key="gray_blue", label="Gray scale: blue channel", group="Image basics", ref=False, params=[],
         run=lambda v, i, r: panel("Gray scale (blue channel)", F.channel_gray(i, "blue"))),
    dict(key="rgb_split", label="RGB split", group="Image basics", ref=False, params=[],
         run=lambda v, i, r: F.rgb_split(i)),
    dict(key="gray_manual", label="Gray scale: manual threshold", group="Image basics", ref=False,
         params=[slider("threshold", "Threshold", 0, 255, 128, 1.0, "{:.0f}")],
         run=lambda v, i, r: panel("Manual threshold (%.0f)" % v["threshold"],
                                   FS.segment_manual(i, v["threshold"]))),

    # ---------------------------------------------------------- geometry
    dict(key="resize_d0", label="Resize: 0-order direct", group="Geometry", ref=False,
         params=[slider("fx", "Width factor", 1, 4, 2, 0.25, "x{:.2f}"),
                 slider("fy", "Height factor", 1, 4, 2, 0.25, "x{:.2f}")],
         run=lambda v, i, r: panel("0-order direct", F.resize_direct_0(i, v["fx"], v["fy"]))),
    dict(key="resize_r0", label="Resize: 0-order reverse", group="Geometry", ref=False,
         params=[slider("fx", "Width factor", 1, 4, 2, 0.25, "x{:.2f}"),
                 slider("fy", "Height factor", 1, 4, 2, 0.25, "x{:.2f}")],
         run=lambda v, i, r: panel("0-order reverse", F.resize_reverse_0(i, v["fx"], v["fy"]))),
    dict(key="resize_d1", label="Resize: 1-order direct", group="Geometry", ref=False,
         params=[slider("fx", "Width factor", 1, 4, 2, 0.25, "x{:.2f}"),
                 slider("fy", "Height factor", 1, 4, 2, 0.25, "x{:.2f}")],
         run=lambda v, i, r: panel("1-order direct", F.resize_direct_1(i, v["fx"], v["fy"]))),
    dict(key="resize_r1", label="Resize: 1-order reverse (bilinear)", group="Geometry", ref=False,
         params=[slider("fx", "Width factor", 1, 4, 2, 0.25, "x{:.2f}"),
                 slider("fy", "Height factor", 1, 4, 2, 0.25, "x{:.2f}")],
         run=lambda v, i, r: panel("1-order reverse (bilinear)", F.resize_reverse_1(i, v["fx"], v["fy"]))),

    # ---------------------------------------------------------- pixel operations
    dict(key="histogram", label="Histogram", group="Pixel operations", ref=False, params=[],
         run=lambda v, i, r: panel("Histogram", F.histogram_chart(i, i))),
    dict(key="brightness", label="Brightness", group="Pixel operations", ref=False,
         params=[slider("offset", "Offset", -100, 100, 40)],
         run=lambda v, i, r: panel("Brightness %+.0f" % v["offset"], F.brightness(i, v["offset"]))),
    dict(key="gamma", label="Power law (gamma)", group="Pixel operations", ref=False,
         params=[slider("gamma", "Gamma", 0.10, 3.00, 0.60, 0.01, "{:.2f}")],
         run=lambda v, i, r: panel("Gamma %.2f" % v["gamma"], F.power_law(i, v["gamma"]))),
    dict(key="contrast", label="Contrast stretch", group="Pixel operations", ref=False,
         params=[slider("clip", "Clip each end", 0, 10, 1, 1.0, "{:.0f} %")],
         run=lambda v, i, r: panel("Contrast stretched", F.contrast_stretch(i, v["clip"]))),
    dict(key="contrast_shrink", label="Contrast shrink", group="Pixel operations", ref=False,
         params=[slider("new_min", "New minimum", 0, 120, 64, 4.0, "{:.0f}"),
                 slider("new_max", "New maximum", 136, 255, 192, 4.0, "{:.0f}")],
         run=lambda v, i, r: panel("Contrast shrunk to %.0f..%.0f" % (v["new_min"], v["new_max"]),
                                   F.contrast_shrink(i, v["new_min"], v["new_max"]))),
    dict(key="equalize", label="Histogram equalisation", group="Pixel operations", ref=False, params=[],
         run=lambda v, i, r: panel("Equalised", F.equalize(i))),
    dict(key="matching", label="Histogram matching", group="Pixel operations", ref=True, params=[],
         run=lambda v, i, r: panel("Matched to the reference", F.match_histogram(i, r))),
    dict(key="add", label="Add", group="Pixel operations", ref=True, params=[],
         run=lambda v, i, r: panel("Added", F.add_images(i, r))),
    dict(key="subtract", label="Subtract", group="Pixel operations", ref=True, params=[],
         run=lambda v, i, r: panel("Subtracted", F.subtract_images(i, r))),
    dict(key="negative", label="Negative", group="Pixel operations", ref=False, params=[],
         run=lambda v, i, r: panel("Negative", F.negative(i))),

    # ---------------------------------------------------------- neighbourhood
    dict(key="quantize", label="Quantization", group="Neighbourhood", ref=False,
         params=[slider("bits", "Bits per pixel", 1, 8, 4, 1.0, "{:.0f} bits")],
         run=lambda v, i, r: panel("%.0f bits (%.0f levels)" % (v["bits"], 2 ** int(v["bits"])),
                                   F.quantize(i, v["bits"]))),
    dict(key="mean", label="Mean filter", group="Neighbourhood", ref=False,
         params=[slider("size", "Window size", 3, 15, 5, 2.0, "{:.0f} px")],
         run=lambda v, i, r: panel("Mean %.0fx%.0f" % (v["size"], v["size"]), F.smooth_mean(i, int(v["size"])))),
    dict(key="weighted", label="Weighted (Gaussian) filter", group="Neighbourhood", ref=False,
         params=[slider("sigma", "Sigma", 0.5, 4.0, 1.5, 0.1, "{:.1f}")],
         run=lambda v, i, r: panel("Gaussian sigma %.1f (mask %dx%d)" % (
             v["sigma"], F.gaussian_mask(v["sigma"]).shape[0], F.gaussian_mask(v["sigma"]).shape[0]),
             F.smooth_gaussian(i, v["sigma"]))),
    dict(key="median", label="Median filter", group="Neighbourhood", ref=False,
         params=[slider("size", "Window size", 3, 15, 5, 2.0, "{:.0f} px")],
         run=lambda v, i, r: panel("Median %.0fx%.0f" % (v["size"], v["size"]), F.smooth_median(i, int(v["size"])))),
    dict(key="minf", label="Min filter", group="Neighbourhood", ref=False,
         params=[slider("size", "Window size", 3, 15, 3, 2.0, "{:.0f} px")],
         run=lambda v, i, r: panel("Min %.0fx%.0f" % (v["size"], v["size"]), F.smooth_min(i, int(v["size"])))),
    dict(key="maxf", label="Max filter", group="Neighbourhood", ref=False,
         params=[slider("size", "Window size", 3, 15, 3, 2.0, "{:.0f} px")],
         run=lambda v, i, r: panel("Max %.0fx%.0f" % (v["size"], v["size"]), F.smooth_max(i, int(v["size"])) )),

    # ---------------------------------------------------------- edges and sharpening
    dict(key="sobel", label="Edge detection: Sobel", group="Edges and sharpening", ref=False, params=[],
         run=lambda v, i, r: panel("Sobel edges", F.edge_sobel(i))),
    dict(key="prewitt", label="Edge detection: Prewitt", group="Edges and sharpening", ref=False, params=[],
         run=lambda v, i, r: panel("Prewitt edges", F.edge_prewitt(i))),
    dict(key="laplacian", label="Edge detection: Laplacian", group="Edges and sharpening", ref=False,
         params=[choice("neighbours", "Mask", ["4 neighbours", "8 neighbours"])],
         run=lambda v, i, r: panel("Laplacian (%s)" % v["neighbours"],
                                   F.edge_laplacian(i, v["neighbours"].startswith("8")))),
    dict(key="points", label="Point detection", group="Edges and sharpening", ref=False, params=[],
         run=lambda v, i, r: panel("Points", F.detect_points(i))),
    dict(key="lines", label="Line detection", group="Edges and sharpening", ref=False,
         params=[choice("direction", "Direction", ["Horizontal", "Vertical", "Diagonal \\", "Diagonal /"])],
         run=lambda v, i, r: panel("Lines: %s" % v["direction"], F.detect_lines(i, v["direction"]))),
    dict(key="sharp_lap", label="Sharpening: Laplacian", group="Edges and sharpening", ref=False, params=[],
         run=lambda v, i, r: panel("Sharpened (Laplacian)", F.sharpen_laplacian(i))),
    dict(key="unsharp", label="Sharpening: unsharp masking", group="Edges and sharpening", ref=False,
         params=[slider("sigma", "Blur sigma", 0.5, 3.0, 2.0, 0.1, "{:.1f}")],
         run=lambda v, i, r: panel("Unsharp mask (sigma %.1f)" % v["sigma"], F.unsharp_mask(i, v["sigma"]))),

    # ---------------------------------------------------------- frequency domain
    dict(key="lowpass", label="Low-pass filter", group="Frequency domain", ref=False,
         params=[choice("kind", "Filter", ["ideal", "butterworth", "gaussian"]),
                 slider("d0", "Cut-off D0", 5, 200, 30, 1.0, "{:.0f}"),
                 slider("order", "Butterworth order", 1, 5, 2, 1.0, "{:.0f}",
                        show_if=("kind", "butterworth"))],
         run=lambda v, i, r: panel("Low-pass %s D0=%.0f" % (v["kind"], v["d0"]),
                                   FF.frequency_filter(i, v["kind"], v["d0"], int(v["order"])))),
    dict(key="highpass", label="High-pass filter", group="Frequency domain", ref=False,
         params=[choice("kind", "Filter", ["ideal", "butterworth", "gaussian"]),
                 slider("d0", "Cut-off D0", 5, 200, 30, 1.0, "{:.0f}"),
                 slider("order", "Butterworth order", 1, 5, 2, 1.0, "{:.0f}",
                        show_if=("kind", "butterworth"))],
         run=lambda v, i, r: panel("High-pass %s D0=%.0f" % (v["kind"], v["d0"]),
                                   FF.frequency_filter(i, v["kind"], v["d0"], int(v["order"]), highpass=True))),

    # ---------------------------------------------------------- restoration
    dict(key="noise_sp", label="Add noise: salt & pepper", group="Restoration", ref=False,
         params=[slider("amount", "Share of pixels", 0.01, 0.20, 0.05, 0.01, "{:.0%}")],
         run=lambda v, i, r: panel("Salt & pepper %.0f%%" % (v["amount"] * 100),
                                   FN.add_salt_pepper(i, v["amount"]))),
    dict(key="noise_gauss", label="Add noise: Gaussian", group="Restoration", ref=False,
         params=[slider("sigma", "Sigma", 5, 60, 20, 1.0, "{:.0f}")],
         run=lambda v, i, r: panel("Gaussian noise sigma %.0f" % v["sigma"], FN.add_gaussian(i, v["sigma"]))),
    dict(key="noise_geo", label="Remove noise: geometric mean", group="Restoration", ref=False,
         params=[slider("size", "Window size", 3, 15, 5, 2.0, "{:.0f} px")],
         run=lambda v, i, r: panel("Geometric mean %.0fx%.0f" % (v["size"], v["size"]),
                                   FN.mean_geometric(i, int(v["size"])))),
    dict(key="noise_mid", label="Remove noise: mid-point", group="Restoration", ref=False,
         params=[slider("size", "Window size", 3, 15, 5, 2.0, "{:.0f} px")],
         run=lambda v, i, r: panel("Mid-point %.0fx%.0f" % (v["size"], v["size"]),
                                   FN.midpoint_filter(i, int(v["size"])))),
    # ---------------------------------------------------- segmentation
    dict(key="otsu", label="Segmentation: Otsu threshold", group="Segmentation", ref=False, params=[],
         run=lambda v, i, r: panel("Otsu (threshold = %d)" % FS.otsu_threshold(i), FS.segment_otsu(i)[0])),
]

FILTER_BY_KEY = {f["key"]: f for f in FILTERS}

# ---------------------------------------------------------------------------
# 1b. The bar: one button per topic, in the order they are presented, with
#     Otsu last. A button may carry a small menu, and every option of that menu
#     names one entry of the catalogue above, so the parameter row under the bar
#     keeps building itself from whichever entry is chosen. A button without a
#     menu runs its single entry. No headings above the buttons.
# ---------------------------------------------------------------------------

def menu(key, label, options):
    """A drop-down on a button: each option is (what it reads, catalogue key)."""
    return dict(kind="menu", key=key, label=label, options=options)


TOPICS = [
    dict(key="gray", label="1. Gray scale", menu=menu("method", "Method", [
        ("luminance", "gray_luminance"),
        ("average", "gray_average"),
        ("max", "gray_max"),
        ("min", "gray_min"),
        ("desaturation", "gray_desaturation"),
        ("red channel", "gray_red"),
        ("green channel", "gray_green"),
        ("blue channel", "gray_blue"),
        ("RGB split (three panels)", "rgb_split"),
        ("manual binary threshold", "gray_manual")])),
    dict(key="resize", label="2. Resize", menu=menu("method", "Method", [
        ("0-order direct", "resize_d0"),
        ("0-order reverse", "resize_r0"),
        ("1-order direct", "resize_d1"),
        ("1-order reverse (bilinear)", "resize_r1")])),
    dict(key="histogram", label="3. Histogram", menu=None, entry="histogram"),
    dict(key="brightness", label="4. Brightness", menu=None, entry="brightness"),
    dict(key="gamma", label="5. Power law", menu=None, entry="gamma"),
    dict(key="contrast", label="6. Contrast", menu=menu("mode", "Mode", [
        ("stretch", "contrast"),
        ("shrink", "contrast_shrink")])),
    dict(key="equalize", label="7. Equalization", menu=None, entry="equalize"),
    dict(key="matching", label="8. Matching", menu=None, entry="matching"),
    dict(key="addsub", label="9. Add / Sub", menu=menu("mode", "Mode", [
        ("add", "add"),
        ("subtract", "subtract")])),
    dict(key="negative", label="10. Negative", menu=None, entry="negative"),
    dict(key="quantize", label="11. Quantization", menu=None, entry="quantize"),
    dict(key="smoothing", label="12. Smoothing", menu=menu("filter", "Filter", [
        ("mean", "mean"),
        ("weighted (Gaussian)", "weighted"),
        ("median", "median"),
        ("min", "minf"),
        ("max", "maxf")])),
    dict(key="edges", label="13. Edge detection", menu=menu("filter", "Filter", [
        ("Sobel", "sobel"),
        ("Prewitt", "prewitt"),
        ("Laplacian", "laplacian"),
        ("point", "points"),
        ("line", "lines")])),
    dict(key="sharpening", label="14. Sharpening", menu=menu("mode", "Mode", [
        ("Laplacian sharpen", "sharp_lap"),
        ("unsharp mask", "unsharp")])),
    dict(key="frequency", label="15. Frequency filter", menu=menu("pass", "Pass", [
        ("low pass", "lowpass"),
        ("high pass", "highpass")])),
    dict(key="noise", label="16. Noise", menu=menu("mode", "Mode", [
        ("add salt and pepper", "noise_sp"),
        ("add Gaussian", "noise_gauss"),
        ("remove with geometric mean", "noise_geo"),
        ("remove with mid-point", "noise_mid")])),
    dict(key="otsu", label="17. Otsu threshold", menu=None, entry="otsu"),
]

TOPIC_BY_KEY = {topic["key"]: topic for topic in TOPICS}


def topic_entry(topic):
    """The catalogue entry a button runs: its own, or the first menu option."""
    if topic["menu"]:
        return topic["menu"]["options"][0][1]
    return topic["entry"]


def bar_label(key):
    """The name the window shows for a bar button, or for a catalogue entry."""
    topic = TOPIC_BY_KEY.get(key)
    if topic is not None:
        return topic["label"]
    return FILTER_BY_KEY[key]["label"]


# ---------------------------------------------------------------------------
# 2. Helpers: numpy array <-> Qt picture, and loading a file.
# ---------------------------------------------------------------------------

def array_to_qimage(arr):
    """Turn a (rows, cols, 3) float array into a QImage the window can show."""
    data = np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    rows, cols, _ = data.shape
    return QImage(data.data, cols, rows, 3 * cols, QImage.Format_RGB888).copy()


def load_image(path):
    """Read any picture Pillow understands and return it as a float array."""
    with Image.open(path) as source:
        # Apply the camera orientation before converting and resizing. This keeps
        # phone photos upright without changing the image-processing algorithms.
        im = ImageOps.exif_transpose(source).convert("RGB")
        if max(im.size) > 1200:                 # keep the window responsive
            im.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. FlowLayout -- the layout that does the wrapping.
#    It walks the widgets left to right and starts a new row as soon as the
#    next one would not fit. That is the whole trick behind "the buttons
#    re-arrange themselves when the window gets narrower".
# ---------------------------------------------------------------------------

class FlowLayout(QLayout):
    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self.items = []
        self.spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    # the four methods every Qt layout has to have
    def addItem(self, item):
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, index):
        return self.items[index] if 0 <= index < len(self.items) else None

    def takeAt(self, index):
        return self.items.pop(index) if 0 <= index < len(self.items) else None

    # a wrapping layout is as tall as its content, so Qt has to ask us
    def expandingDirections(self):
        return Qt.Orientations(Qt.Orientation(0))

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self.items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(),
                            margins.top() + margins.bottom())

    def _place(self, rect, dry_run):
        """Lay the widgets out row by row; returns the height that was needed."""
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x, y, row_height = area.x(), area.y(), 0
        for item in self.items:
            hint = item.sizeHint()
            if x + hint.width() > area.right() + 1 and row_height > 0:
                x, y = area.x(), y + row_height + self.spacing
                row_height = 0
            if not dry_run:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self.spacing
            row_height = max(row_height, hint.height())
        return y + row_height - rect.y() + margins.bottom()


# ---------------------------------------------------------------------------
# 4. One picture panel: a title, an optional row of small buttons (used when a
#    filter returns more than one picture), and the picture scaled to fit.
# ---------------------------------------------------------------------------

class ImageTile(QFrame):
    def __init__(self, caption, parent=None):
        super().__init__(parent)
        self.setObjectName("tile")
        self.array = None

        self.head = QLabel(caption)
        self.head.setObjectName("tileTitle")
        self.head.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.chip_row = QHBoxLayout()
        self.chip_row.setContentsMargins(0, 0, 0, 0)
        self.chip_row.setSpacing(6)

        self.picture = QLabel("")
        self.picture.setObjectName("tilePicture")
        self.picture.setAlignment(Qt.AlignCenter)
        self.picture.setMinimumSize(200, 160)
        self.picture.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.picture.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(self.head)
        layout.addLayout(self.chip_row)
        layout.addWidget(self.picture, 1)

    def set_content(self, title, array):
        self.head.setText(title)
        self.array = array
        self.picture.setText("")
        self.refresh()

    def set_hint(self, text):
        self.array = None
        self.picture.setPixmap(QPixmap())
        self.picture.setText(text)

    def clear_chips(self):
        while self.chip_row.count():
            item = self.chip_row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def add_chip(self, text, handler, checked=False):
        button = QPushButton(text)
        button.setObjectName("smallChip")
        button.setCheckable(True)
        button.setChecked(checked)
        button.setCursor(Qt.PointingHandCursor)
        button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        button.clicked.connect(handler)
        self.chip_row.addWidget(button)
        return button

    def refresh(self):
        if self.array is None:
            return
        box = self.picture.size()
        if box.width() < 20 or box.height() < 20:
            return
        pixmap = QPixmap.fromImage(array_to_qimage(self.array))
        self.picture.setPixmap(pixmap.scaled(box, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()


# ---------------------------------------------------------------------------
# 5. The filter bar: one button per topic, in the order of TOPICS, wrapping,
#    inside a scroll area that is capped in height so the pictures keep their
#    room.
# ---------------------------------------------------------------------------

class FilterBar(QScrollArea):
    chosen = pyqtSignal(str)

    # how tall the bar is allowed to get before it starts scrolling: about
    # six rows, so a narrow window still leaves room for the pictures
    MAX_HEIGHT = 300

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("filterBar")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        body = QWidget()
        body.setObjectName("filterBody")
        column = QVBoxLayout(body)
        column.setContentsMargins(2, 0, 6, 2)
        column.setSpacing(2)

        self.buttons = {}
        holder = QWidget()
        flow = FlowLayout(holder, 6)
        for topic in TOPICS:
            key, label = topic["key"], topic["label"]
            button = QPushButton(label)
            button.setObjectName("chip")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(
                lambda _checked=False, key=key: self.chosen.emit(key))
            flow.addWidget(button)
            self.buttons[key] = button
        column.addWidget(holder)
        column.addStretch(1)
        self.setWidget(body)

        self.holder = holder
        self.body = body

    # The bar is exactly as tall as its buttons need at the current width,
    # up to MAX_HEIGHT; past that the buttons scroll inside the same box.
    def _fit_height(self):
        width = self.viewport().width()
        if width < 50:
            return
        needed = self.holder.heightForWidth(width)
        if needed <= 0:
            return
        needed += 8                                   # margins of the body
        self.holder.setMinimumHeight(needed - 8)
        self.body.setMinimumHeight(needed)
        height = min(needed, self.MAX_HEIGHT)
        if self.height() != height:
            self.setFixedHeight(height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_height()

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_height()

    def set_active(self, key):
        for other_key, button in self.buttons.items():
            button.setChecked(other_key == key)


# ---------------------------------------------------------------------------
# 6. The parameters of the selected filter: one row of small cells that wraps.
# ---------------------------------------------------------------------------

class ParameterStrip(QWidget):
    changed = pyqtSignal()          # a control moved: re-run the filter
    menu_picked = pyqtSignal(str)   # the button's menu chose another catalogue entry

    def __init__(self, parent=None):
        super().__init__(parent)
        self.flow = FlowLayout(self, 14)
        self.widgets = {}
        self.spec = None
        self.menu = None
        self.remembered = {}        # key -> value, kept when the row is rebuilt
        self.chosen = None          # the catalogue entry this row belongs to
        self.menu_combo = None

    def _clear(self):
        while self.flow.count():
            item = self.flow.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self.widgets = {}

    def show_note(self, text):
        """One line of explanation instead of controls."""
        note = QLabel(text)
        note.setObjectName("hint")
        self.flow.addWidget(note)

    def _remember(self, spec):
        """Keep what the controls hold now, so a rebuild can put it back."""
        if spec is None:
            return
        for p in spec["params"]:
            widget = self.widgets.get(p["key"])
            if widget is None:
                continue
            if p["kind"] == "choice":
                self.remembered[(self.chosen, p["key"])] = widget.currentText()
            else:
                self.remembered[(self.chosen, p["key"])] = p["low"] + widget.value() * p["step"]

    def _shown_params(self, spec):
        """The controls that apply to the choices made so far."""
        defaults = {p["key"]: p["default"] for p in spec["params"]}
        out = []
        for p in spec["params"]:
            need = p.get("show_if")
            if need is not None:
                current = self.remembered.get((self.chosen, need[0]), defaults.get(need[0]))
                if current != need[1]:
                    continue
            out.append(p)
        return out

    def build(self, spec, menu=None, chosen=None):
        """Rebuild the row: the button's menu first, then that entry's controls."""
        self._remember(self.spec)
        self._clear()
        self.spec = spec
        self.menu = menu
        self.chosen = chosen or (menu["options"][0][1] if menu else None)
        if menu is not None:
            self.flow.addWidget(self._menu_cell(menu, chosen or menu["options"][0][1]))
        params = self._shown_params(spec)
        if not params:
            self.show_note("No parameters - this filter runs as soon as you click it.")
            return
        for p in params:
            self.flow.addWidget(self._cell(p))

    def _menu_cell(self, menu, chosen):
        """The drop-down that picks which catalogue entry this button runs."""
        cell = QWidget()
        box = QVBoxLayout(cell)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        caption = QLabel(menu["label"])
        caption.setObjectName("paramLabel")
        top.addWidget(caption)
        top.addStretch(1)

        combo = QComboBox()
        combo.addItems([label for label, _key in menu["options"]])
        combo.setMinimumWidth(170)
        index = 0
        for position, (_label, key) in enumerate(menu["options"]):
            if key == chosen:
                index = position
        combo.setCurrentIndex(index)
        combo.currentIndexChanged.connect(
            lambda position: self.menu_picked.emit(menu["options"][position][1]))
        top.addWidget(combo)
        box.addLayout(top)
        cell.setMinimumWidth(200)
        self.menu_combo = combo
        return cell

    def _cell(self, p):
        """One control: a caption with its value, and the slider or the list under it."""
        cell = QWidget()
        box = QVBoxLayout(cell)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        caption = QLabel(p["label"])
        caption.setObjectName("paramLabel")
        top.addWidget(caption)
        top.addStretch(1)

        if p["kind"] == "choice":
            combo = QComboBox()
            combo.addItems(p["options"])
            combo.setCurrentText(self.remembered.get((self.chosen, p["key"]), p["default"]))
            combo.setMinimumWidth(150)
            combo.currentTextChanged.connect(lambda _text: self._choice_changed())
            top.addWidget(combo)
            self.widgets[p["key"]] = combo
            box.addLayout(top)
        else:
            shown = self.remembered.get((self.chosen, p["key"]), p["default"])
            value = QLabel(p["fmt"].format(shown))
            value.setObjectName("paramValue")
            top.addWidget(value)
            steps = max(1, int(round((p["high"] - p["low"]) / p["step"])) + 1)
            bar = QSlider(Qt.Horizontal)
            bar.setRange(0, steps - 1)
            position = int(round((shown - p["low"]) / p["step"]))
            bar.setValue(max(0, min(position, steps - 1)))
            bar.setMinimumWidth(170)
            bar.setMaximumWidth(240)
            bar.valueChanged.connect(
                lambda pos, p=p, value=value: (
                    value.setText(p["fmt"].format(p["low"] + pos * p["step"])),
                    self.changed.emit()))
            self.widgets[p["key"]] = bar
            box.addLayout(top)
            box.addWidget(bar)

        cell.setMinimumWidth(200)
        return cell

    def _choice_changed(self):
        """A list changed. Some controls only appear for one choice, so rebuild."""
        self._remember(self.spec)
        if any(p.get("show_if") for p in self.spec["params"]):
            QTimer.singleShot(0, self._rebuild)
        self.changed.emit()

    def _rebuild(self):
        if self.spec is not None:
            self.build(self.spec, self.menu, self.chosen)

    def values(self, spec):
        out = {}
        for p in spec["params"]:
            widget = self.widgets.get(p["key"])
            if widget is None:                       # hidden, or not built yet
                out[p["key"]] = self.remembered.get((self.chosen, p["key"]), p["default"])
            elif p["kind"] == "choice":
                out[p["key"]] = widget.currentText()
            else:
                out[p["key"]] = p["low"] + widget.value() * p["step"]
        return out


# ---------------------------------------------------------------------------
# 7. The window.
# ---------------------------------------------------------------------------

STYLE = """
QMainWindow, QWidget { background: #0d0f13; color: #e8ebf0; font-size: 13px; }
#card, #tile { background: #15181e; border: 1px solid #242932; border-radius: 12px; }
#tileTitle { color: #f2f4f8; font-size: 14px; font-weight: 600; background: transparent; }
#tilePicture { color: #76808f; background: transparent; }
#appTitle { font-size: 20px; font-weight: 700; color: #ffffff; background: transparent; }
#appHint { color: #8b95a7; background: transparent; }
#cardTitle { font-weight: 600; color: #ffffff; background: transparent; }
#groupTitle { color: #79838f; font-size: 11px; font-weight: 700; background: transparent; padding: 6px 2px 0 2px; }
#paramLabel { color: #aab3c2; background: transparent; }
#paramValue { color: #45d6b8; font-weight: 600; background: transparent; }
#hint { color: #79838f; background: transparent; }
QPushButton { background: #1b1f27; border: 1px solid #2c323c; border-radius: 8px; color: #e8ebf0; padding: 6px 12px; }
QPushButton:hover { border-color: #45d6b8; color: #ffffff; }
QPushButton#primary { background: #2f9e8f; color: #06110f; border: none; font-weight: 600; }
QPushButton#primary:hover { background: #3fb8a6; }
QPushButton#chip { background: #1b1f27; border: 1px solid #2c323c; border-radius: 14px; padding: 6px 14px; color: #dfe4ec; }
QPushButton#chip:hover { border-color: #45d6b8; color: #ffffff; }
QPushButton#chip:checked { background: #2f9e8f; border-color: #2f9e8f; color: #06110f; }
QPushButton#chip:checked:hover { color: #06110f; }
QPushButton#smallChip { background: #20262e; border: 1px solid #34414d; border-radius: 10px; padding: 3px 10px; color: #7fe0cd; font-size: 12px; }
QPushButton#smallChip:checked { background: #2f9e8f; border-color: #2f9e8f; color: #06110f; }
QComboBox { background: #1b1f27; border: 1px solid #2c323c; border-radius: 7px; padding: 5px 8px; color: #e8ebf0; }
QComboBox:hover { border-color: #45d6b8; }
QComboBox QAbstractItemView { background: #1b1f27; color: #e8ebf0; selection-background-color: #2f9e8f; selection-color: #06110f; }
QSlider::groove:horizontal { height: 4px; background: #2c323c; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; background: #45d6b8; }
QScrollArea#filterBar { background: transparent; border: none; }
#filterBody { background: transparent; }
QScrollBar:vertical { background: #101318; width: 12px; margin: 0; border-radius: 6px; }
QScrollBar::handle:vertical { background: #39424f; border-radius: 5px; min-height: 34px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QSplitter::handle:vertical { background: #242932; height: 6px; margin: 0px 2px; }
QMenuBar { background-color: #0d0f13; color: #e8ebf0; border: none; }
QMenuBar::item { background: transparent; color: #e8ebf0; }
QStatusBar { background: #101318; color: #aab3c2; }
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1280, 820)
        self.setMinimumSize(900, 600)
        self.setAcceptDrops(True)

        self.image = None            # the picture that is open, never changed
        self.image_path = ""
        self.reference = None        # the second picture (matching, add / sub)
        self.reference_path = ""
        self.result_image = None     # the last real filter output
        self.shown_image = None      # what the After panel shows (this is what Save writes)
        self.outputs = []            # one or more pictures from the last filter
        self.current_key = None          # the bar button that is lit
        self.current_entry_key = None    # the catalogue entry it is running
        self.current_output = 0

        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(160)          # wait for the slider to settle
        self.debounce.timeout.connect(self.apply_filter)

        self._build_menu()
        self._build_ui()
        self._select_filter(TOPICS[0]["key"])

    # ------------------------------------------------------------ building
    def _build_menu(self):
        file_menu = self.menuBar().addMenu("&File")
        for text, shortcut, slot in [
                ("&Open image...", "Ctrl+O", self.open_image),
                ("Load &reference image...", "Ctrl+R", self.load_reference),
                ("&Save result...", "Ctrl+S", self.save_result)]:
            action = QAction(text, self)
            action.setShortcut(shortcut)
            action.triggered.connect(slot)
            file_menu.addAction(action)
        file_menu.addSeparator()

        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        help_menu = self.menuBar().addMenu("&Help")
        about = QAction("&About", self)
        about.triggered.connect(self.show_about)
        help_menu.addAction(about)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 8)
        root.setSpacing(10)

        # ---- header: name, open file, the two file buttons
        header = QHBoxLayout()
        title = QLabel(APP_NAME)
        title.setObjectName("appTitle")
        self.subtitle = QLabel("no image loaded")
        self.subtitle.setObjectName("appHint")
        self.open_button = QPushButton("Open image...")
        self.open_button.setObjectName("primary")
        self.open_button.clicked.connect(self.open_image)
        self.save_button = QPushButton("Save result...")
        self.save_button.clicked.connect(self.save_result)
        header.addWidget(title)
        header.addSpacing(10)
        header.addWidget(self.subtitle)
        header.addStretch(1)
        header.addWidget(self.open_button)
        header.addWidget(self.save_button)
        root.addLayout(header)

        # ---- filter bar: every filter, wrapping, scrolls inside its own box
        filter_card = QFrame()
        filter_card.setObjectName("card")
        filter_layout = QVBoxLayout(filter_card)
        filter_layout.setContentsMargins(10, 8, 10, 10)
        filter_layout.setSpacing(4)
        head = QHBoxLayout()
        filters_title = QLabel("Filters")
        filters_title.setObjectName("cardTitle")
        count = QLabel("%d operations - click one" % len(TOPICS))
        count.setObjectName("hint")
        head.addWidget(filters_title)
        head.addSpacing(8)
        head.addWidget(count)
        head.addStretch(1)
        filter_layout.addLayout(head)
        self.filter_bar = FilterBar()
        self.filter_bar.chosen.connect(self._select_filter)
        self.filter_bar.setMinimumHeight(130)
        filter_layout.addWidget(self.filter_bar)

        # ---- parameters of the selected filter
        param_card = QFrame()
        param_card.setObjectName("card")
        param_layout = QVBoxLayout(param_card)
        param_layout.setContentsMargins(12, 10, 12, 12)
        param_layout.setSpacing(6)

        top_line = QHBoxLayout()
        self.selected_label = QLabel("")
        self.selected_label.setObjectName("cardTitle")
        self.reference_label = QLabel("")
        self.reference_label.setObjectName("hint")
        self.reference_button = QPushButton("Load reference image...")
        self.reference_button.clicked.connect(self.load_reference)
        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self.reset_view)
        top_line.addWidget(self.selected_label)
        top_line.addSpacing(12)
        top_line.addWidget(self.reference_label)
        top_line.addWidget(self.reference_button)
        top_line.addStretch(1)
        top_line.addWidget(self.reset_button)
        param_layout.addLayout(top_line)

        self.param_strip = ParameterStrip()
        self.param_strip.changed.connect(self._schedule_apply)
        self.param_strip.menu_picked.connect(self._pick_entry)
        param_layout.addWidget(self.param_strip)

        # ---- the two big pictures
        pictures = QWidget()
        panels = QHBoxLayout(pictures)
        panels.setContentsMargins(0, 0, 0, 0)
        panels.setSpacing(10)
        self.before_tile = ImageTile("Before")
        self.after_tile = ImageTile("After")
        panels.addWidget(self.before_tile, 1)
        panels.addWidget(self.after_tile, 1)

        # ---- buttons on top, pictures under them, and a splitter between the
        #      two: drag the thin line to give either side more room.
        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(10)
        top_layout.addWidget(filter_card)
        top_layout.addWidget(param_card)
        top_layout.addStretch(1)

        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(top)
        self.splitter.addWidget(pictures)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([FILTER_AREA_START, 420])
        root.addWidget(self.splitter, 1)
        self._splitter_fitted = False

        self.before_tile.set_hint("Open an image: Ctrl+O,\nor drop a picture on this window")
        self.after_tile.set_hint("Click a filter above,\nthe result appears here")

        self.statusBar().showMessage("Open an image with Ctrl+O, or drop one on this window.")
        self.size_label = QLabel("")
        self.statusBar().addPermanentWidget(self.size_label)

    # The line above the pictures starts right under the parameters, so the
    # two pictures get every pixel the window can spare. The user can still
    # drag it down to make the button area taller.
    def _fit_splitter(self):
        total = self.splitter.height()
        top = self.splitter.widget(0).sizeHint().height()
        top = max(120, min(top, total - 240))
        self.splitter.setSizes([top, total - top])

    def showEvent(self, event):
        super().showEvent(event)
        if not self._splitter_fitted:
            self._splitter_fitted = True
            QTimer.singleShot(0, self._fit_splitter)

    # ------------------------------------------------------------- filters
    def current_spec(self):
        return FILTER_BY_KEY.get(self.current_entry_key)

    def _selection_text(self):
        """What the parameter card calls what is running: the button, then its menu."""
        topic = TOPIC_BY_KEY.get(self.current_key)
        if topic is None:
            return bar_label(self.current_entry_key)
        if topic["menu"] is None:
            return topic["label"]
        for label, key in topic["menu"]["options"]:
            if key == self.current_entry_key:
                return "%s  -  %s" % (topic["label"], label)
        return topic["label"]

    def _show_reference_controls(self, spec):
        needs_reference = spec["ref"]
        self.reference_button.setVisible(needs_reference)
        self.reference_label.setVisible(needs_reference)
        if needs_reference:
            name = os.path.basename(self.reference_path) if self.reference_path else "none yet"
            self.reference_label.setText("Reference: %s" % name)

    def _select_filter(self, key):
        """A bar button was clicked: light it, build its row, run its first entry."""
        topic = TOPIC_BY_KEY.get(key)
        if topic is None:
            return
        self.current_key = key
        self.current_entry_key = topic_entry(topic)
        self.filter_bar.set_active(key)
        spec = self.current_spec()
        self.selected_label.setText(self._selection_text())
        self.param_strip.build(spec, topic["menu"], self.current_entry_key)
        self._show_reference_controls(spec)

        if self.image is not None:
            self.apply_filter()
        else:
            self.statusBar().showMessage("Open an image first (Ctrl+O), then click a filter.")

    def _pick_entry(self, entry_key):
        """The menu on a button chose another entry: rebuild its row and run it."""
        spec = FILTER_BY_KEY.get(entry_key)
        topic = TOPIC_BY_KEY.get(self.current_key)
        if spec is None or topic is None:
            return
        self.current_entry_key = entry_key
        self.selected_label.setText(self._selection_text())
        self.param_strip.build(spec, topic["menu"], entry_key)
        self._show_reference_controls(spec)
        self._schedule_apply()

    def _schedule_apply(self):
        if self.image is not None:
            self.debounce.start()

    # ------------------------------------------------------------- actions
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open an image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if path:
            self.load_main_image(path)

    def load_main_image(self, path):
        try:
            self.image = load_image(path)
        except Exception as error:
            QMessageBox.warning(self, APP_NAME, "Could not open that file:\n%s" % error)
            return
        self.image_path = path
        height, width = self.image.shape[0], self.image.shape[1]
        self.subtitle.setText("%s   %d x %d" % (os.path.basename(path), width, height))
        self.size_label.setText("%d x %d" % (width, height))
        self.before_tile.set_content("Before - %s   %d x %d" % (
            os.path.basename(path), width, height), self.image)
        self.statusBar().showMessage("Loaded %s" % os.path.basename(path))
        self.result_image = None
        self.apply_filter()

    def load_reference(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open the reference image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if not path:
            return
        try:
            self.reference = load_image(path)
        except Exception as error:
            QMessageBox.warning(self, APP_NAME, "Could not open that file:\n%s" % error)
            return
        self.reference_path = path
        self.reference_label.setText("Reference: %s" % os.path.basename(path))
        self.statusBar().showMessage("Reference image loaded: %s" % os.path.basename(path))
        self._schedule_apply()

    def apply_filter(self):
        if self.image is None:
            self.statusBar().showMessage("Open an image first (Ctrl+O).")
            return
        spec = self.current_spec()
        if spec is None:
            return
        if spec["ref"] and self.reference is None:
            self.after_tile.set_hint("This filter needs a second picture.\nLoad one with Ctrl+R.")
            self.statusBar().showMessage("%s needs a reference image (Ctrl+R)." % self._selection_text())
            return

        values = self.param_strip.values(spec)
        start = time.perf_counter()
        try:
            if spec["key"] == "histogram":
                # The Histogram button does not change the picture: it draws the
                # histogram itself. Red = the picture that is open, green = the
                # last result, so it also shows what a filter did to the levels.
                after = self.result_image if self.result_image is not None else self.image
                entries = [("Histogram - red: before, green: after",
                            F.histogram_chart(self.image, after))]
            elif spec["key"] in ("lowpass", "highpass"):
                # the picture that comes back from the inverse FFT, plus the
                # spectrum it was made from, so both can be looked at
                entries = spec["run"](values, self.image, self.reference)
                entries = entries + [("Spectrum (log scale)", FF.spectrum(entries[0][1]))]
            else:
                entries = spec["run"](values, self.image, self.reference)
        except Exception as error:
            self.statusBar().showMessage("Filter failed: %s" % error)
            return
        elapsed = (time.perf_counter() - start) * 1000.0

        # A filter may return the original plus its results (Add / Subtract) or
        # several results (RGB split). Anything that is not the original picture
        # becomes one of the outputs; the first one is shown right away.
        self.outputs = [(t, a) for t, a in entries if a is not self.image] or entries
        if spec["key"] != "histogram":
            self.result_image = self.outputs[0][1]
        self._show_output(0, spec)

        message = "%s  -  done in %.0f ms" % (self._selection_text(), elapsed)
        if spec["key"] in ("noise_sp", "noise_gauss"):
            message += "   (click the same button again for a new random noise)"
        self.statusBar().showMessage(message)

    def _show_output(self, index, spec=None):
        spec = spec or self.current_spec()
        if not self.outputs:
            return
        index = max(0, min(index, len(self.outputs) - 1))
        self.current_output = index
        title, array = self.outputs[index]
        self.shown_image = array
        self.after_tile.set_content("After - %s" % title, array)

        # more than one output? put a small button for each one above the picture
        self.after_tile.clear_chips()
        if len(self.outputs) > 1:
            for position, (name, _array) in enumerate(self.outputs):
                self.after_tile.add_chip(
                    name,
                    lambda _checked=False, position=position: self._show_output(position, spec),
                    checked=(position == index))
            self.after_tile.chip_row.addStretch(1)

    def reset_view(self):
        if self.image is None:
            return
        spec = self.current_spec()
        if spec is not None:
            topic = TOPIC_BY_KEY.get(self.current_key)
            self.param_strip.build(spec, topic["menu"] if topic else None,
                                   self.current_entry_key)
        self.result_image = None
        self.outputs = [("original (no filter)", self.image)]
        self._show_output(0, spec)
        self.statusBar().showMessage("Back to the original picture.")

    def save_result(self):
        if self.shown_image is None:
            self.statusBar().showMessage("Nothing to save yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save result", "result.png",
                                              "PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        try:
            Image.fromarray(np.clip(self.shown_image, 0, 255).astype(np.uint8)).save(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, APP_NAME, "Could not save the image:\n%s" % error)
            return
        self.statusBar().showMessage("Saved %s" % os.path.basename(path))

    def show_about(self):
        QMessageBox.information(
            self, "About " + APP_NAME,
            "%s\n\n17 image-processing operations: gray scale, resize, histogram,\n"
            "brightness, power law, contrast, equalisation, matching, add / subtract,\n"
            "negative, quantization, smoothing, edge detection, sharpening,\n"
            "frequency filtering, noise and Otsu segmentation.\n\n"
            "Every operation is a plain NumPy function inside filters*.py." % APP_NAME)

    # ------------------------------------------------------- drag and drop
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.splitext(path)[1].lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"):
                if self.image is None:
                    self.load_main_image(path)
                else:
                    try:
                        self.reference = load_image(path)
                        self.reference_path = path
                        self.reference_label.setText("Reference: %s" % os.path.basename(path))
                        self.statusBar().showMessage("Reference image loaded: %s" % os.path.basename(path))
                        self._schedule_apply()
                    except Exception as error:
                        self.statusBar().showMessage("Could not open that file: %s" % error)
                break


def build_app(argv):
    """Create the application: Fusion style, a dark palette and the style sheet."""
    app = QApplication(argv)
    app.setStyle("Fusion")
    # a dark palette as well as the style sheet, so the parts Qt paints itself
    # (the menu bar, the drop-down lists) are dark too
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#0d0f13"))
    palette.setColor(QPalette.WindowText, QColor("#e8ebf0"))
    palette.setColor(QPalette.Base, QColor("#15181e"))
    palette.setColor(QPalette.Text, QColor("#e8ebf0"))
    palette.setColor(QPalette.Button, QColor("#1b1f27"))
    palette.setColor(QPalette.ButtonText, QColor("#e8ebf0"))
    palette.setColor(QPalette.Highlight, QColor("#2f9e8f"))
    palette.setColor(QPalette.HighlightedText, QColor("#06110f"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
    return app


def main():
    app = build_app(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
