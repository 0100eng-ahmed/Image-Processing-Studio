# Image Processing Studio

<p align="center">
  <strong>An interactive desktop workbench for exploring classical digital image-processing techniques.</strong>
</p>

<p align="center">
  <a href="https://github.com/0100eng-ahmed/Image-Processing-Studio/actions/workflows/tests.yml"><img src="https://github.com/0100eng-ahmed/Image-Processing-Studio/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white" alt="PyQt5">
  <img src="https://img.shields.io/badge/Processing-NumPy-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Imaging-Pillow-8CAAE6" alt="Pillow">
</p>

Image Processing Studio is a Python desktop application built with **PyQt5, NumPy, and Pillow**. It brings a broad collection of classical image-processing operations into one interactive interface, allowing users to load an image, experiment with processing methods, tune parameters, and compare the original and processed results.

The algorithms are implemented with NumPy and Pillow rather than relying on OpenCV or scikit-image. The project is suitable for learning, coursework, algorithm demonstrations, and hands-on experimentation with digital image processing.

---

## Contents

- [Key capabilities](#key-capabilities)
- [Processing toolkit](#processing-toolkit)
- [Interface workflow](#interface-workflow)
- [Technology stack](#technology-stack)
- [Project architecture](#project-architecture)
- [Installation](#installation)
- [Run the application](#run-the-application)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Run the tests](#run-the-tests)
- [Generate sample images](#generate-sample-images)
- [Implementation notes](#implementation-notes)
- [Scope and limitations](#scope-and-limitations)

## Key capabilities

- **Interactive desktop GUI:** operation toolbar, parameter controls, status feedback, and image previews.
- **Before-and-after comparison:** keep the original image visible while inspecting the current result.
- **Live parameter tuning:** adjust operation parameters with sliders and selectors.
- **Reference-image workflows:** use a second image for histogram matching and image addition/subtraction.
- **Multiple-result operations:** inspect RGB channel outputs and frequency-spectrum results.
- **Flexible image input:** open files through the dialog or drag and drop them onto the window.
- **Image export:** save the currently displayed processing result.
- **Automated checks:** unit tests for core algorithms and a GitHub Actions workflow for Windows and Ubuntu.

## Processing toolkit

The interface organizes its tools into 17 operation groups. The table below summarizes the available methods.

| Area | Operations and methods |
|---|---|
| Grayscale and channels | Luminance, average, maximum, minimum, desaturation, red/green/blue channel extraction, RGB split, and manual binary thresholding |
| Geometric transformations | Direct and reverse mapping with 0-order (nearest-neighbour) and 1-order (bilinear-style) interpolation; independent width and height factors |
| Histogram analysis | Image histogram display and comparison of the original with the latest processed result |
| Intensity enhancement | Brightness adjustment, power-law/gamma transformation, contrast stretching, and contrast shrinking |
| Histogram operations | Per-channel histogram equalization and reference-based histogram matching |
| Image arithmetic | Addition and subtraction using a separately loaded reference image |
| Intensity inversion | Negative transformation |
| Quantization | Reduction of intensity levels using a selectable bit depth |
| Spatial smoothing | Mean, Gaussian-weighted, median, minimum, and maximum filters |
| Edge and feature detection | Sobel, Prewitt, Laplacian, point detection, and directional line detection |
| Sharpening | Laplacian sharpening and unsharp masking |
| Frequency-domain processing | Ideal, Butterworth, and Gaussian low-pass/high-pass filters, plus spectrum visualization |
| Noise and restoration | Salt-and-pepper noise, Gaussian noise, geometric-mean filtering, and midpoint filtering |
| Segmentation | Automatic Otsu thresholding and manual thresholding |

## Interface workflow

1. Open an image with **Open image...** (`Ctrl+O`) or drag an image into the application window.
2. Select an operation from the toolbar.
3. Adjust the available sliders or method selectors. Parameter changes are applied interactively.
4. Compare the input in **Before** with the result in **After**.
5. Save the displayed result with **Save result...** (`Ctrl+S`).

### Reference-image operations

Some operations require a second image. Use **Load reference image...** (`Ctrl+R`) before selecting **Histogram matching**, **Add**, or **Subtract**. The reference image is resized to the source dimensions when required by the operation.

## Technology stack

| Technology | Role |
|---|---|
| Python | Application language and project implementation |
| PyQt5 | Desktop GUI, controls, dialogs, and image presentation |
| NumPy | Array representation and numerical image-processing algorithms |
| Pillow | Image loading, conversion, orientation handling, and saving |
| `unittest` | Automated algorithm tests |
| GitHub Actions | Continuous integration on Windows and Ubuntu |

## Project architecture

```text
Image-Processing-Studio/
├── main.py                         # PyQt5 interface and application workflow
├── filters.py                      # Spatial-domain and intensity operations
├── filters_frequency.py             # FFT-based frequency-domain filters
├── filters_noise.py                  # Noise generation and restoration
├── filters_segmentation.py           # Otsu and manual segmentation
├── make_samples.py                  # Generates deterministic sample images
├── requirements.txt                 # Runtime dependencies
├── run_windows.bat                   # Windows setup and launcher
├── tests/
│   └── test_filters.py               # Algorithm smoke tests
└── .github/
    └── workflows/
        └── tests.yml                 # Windows/Ubuntu CI workflow
```

The application layer in `main.py` handles the GUI, user input, and result presentation. Processing logic is separated into focused modules so the algorithms can be tested independently of the interface.

## Installation

### Requirements

- Python **3.10 or newer**
- PyQt5 5.15.x
- NumPy 1.24 or newer, below 3.0
- Pillow 10 or newer, below 13.0

### Windows

The easiest option is to double-click `run_windows.bat`. It creates a local virtual environment if necessary, installs the dependencies, and starts the application.

Alternatively, run these commands in PowerShell from the project directory:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

If PowerShell prevents environment activation, use Command Prompt and run `.venv\Scripts\activate.bat` instead.

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

## Run the application

After installing the dependencies, start the desktop application with:

```bash
python main.py
```

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Open an image |
| `Ctrl+R` | Load a reference image |
| `Ctrl+S` | Save the displayed result |
| `Ctrl+Q` | Quit the application |

## Run the tests

The test suite uses Python's built-in `unittest` framework and does not require launching the GUI:

```bash
python -m unittest discover -s tests -v
```

The tests cover grayscale and channel operations, resizing, intensity transformations, histogram operations, spatial filters, frequency-domain filters, noise/restoration operations, segmentation, output dimensions and numeric ranges, and preservation of the source array.

GitHub Actions runs the test suite and Python syntax checks on **Windows and Ubuntu**, using Python 3.10, 3.11, and 3.12, for pushes and pull requests.

## Generate sample images

The project includes a deterministic sample-image generator. Run:

```bash
python make_samples.py
```

It creates three full-resolution synthetic images in the `samples/` directory (`scene.png`, `page.png`, and `detail.png`). These generated images are optional and are not required to launch the application.

## Implementation notes

- Images are represented as NumPy arrays with shape `(height, width, 3)` and floating-point intensity values in the `0..255` range.
- Processing functions return result arrays while retaining the source image for comparison.
- Spatial neighbourhood filters use edge replication for pixels near image boundaries.
- Frequency-domain operations use a two-dimensional Fast Fourier Transform (FFT), apply a frequency mask, and transform the result back into the spatial domain.
- Large input images are downscaled to a maximum dimension of 1200 pixels for responsive interactive processing.
- EXIF orientation metadata is applied when loading photographs.

## Scope and limitations

This is an educational and experimental image-processing project focused on classical algorithms. It is not intended to replace a production-grade image editor, scientific imaging package, or medical-imaging system. Automated tests validate the processing modules; a manual GUI check is still recommended on each target operating system.

---

## License

No license file is currently included. Unless a license is added, the repository's contents remain under the default copyright terms and should not be assumed to be available for unrestricted reuse.
