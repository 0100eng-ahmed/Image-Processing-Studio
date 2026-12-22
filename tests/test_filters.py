"""Smoke tests for the NumPy image-processing algorithms.

Run with: python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

import filters as spatial
import filters_frequency as frequency
import filters_noise as noise
import filters_segmentation as segmentation


class FilterSmokeTests(unittest.TestCase):
    def setUp(self):
        # Small, non-square RGB fixture with a useful range of values.
        self.image = np.arange(6 * 8 * 3, dtype=np.float64).reshape(6, 8, 3)
        self.image = self.image * (255.0 / self.image.max())
        self.reference = np.flip(self.image, axis=1).copy()

    def assert_valid_image(self, result, shape=None):
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.ndim, 3)
        self.assertEqual(result.shape[2], 3)
        if shape is not None:
            self.assertEqual(result.shape, shape)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(float(result.min()), -1e-8)
        self.assertLessEqual(float(result.max()), 255.0 + 1e-8)

    def test_grayscale_and_channels(self):
        for method in ("luminance", "average", "max", "min", "desaturation"):
            result = spatial.grayscale(self.image, method)
            self.assert_valid_image(result, self.image.shape)
            np.testing.assert_allclose(result[:, :, 0], result[:, :, 1])
            np.testing.assert_allclose(result[:, :, 1], result[:, :, 2])
        for channel in ("red", "green", "blue"):
            self.assert_valid_image(spatial.channel_gray(self.image, channel), self.image.shape)
        self.assertEqual(len(spatial.rgb_split(self.image)), 3)

    def test_resize_algorithms(self):
        for resize in (
            spatial.resize_direct_0,
            spatial.resize_reverse_0,
            spatial.resize_direct_1,
            spatial.resize_reverse_1,
        ):
            self.assert_valid_image(resize(self.image, 1.5, 2.0), (12, 12, 3))

    def test_intensity_and_histogram_operations(self):
        operations = (
            spatial.brightness(self.image, 12),
            spatial.power_law(self.image, 0.8),
            spatial.contrast_stretch(self.image),
            spatial.contrast_shrink(self.image),
            spatial.negative(self.image),
            spatial.equalize(self.image),
            spatial.match_histogram(self.image, self.reference),
            spatial.add_images(self.image, self.reference),
            spatial.subtract_images(self.image, self.reference),
            spatial.quantize(self.image, 4),
        )
        for result in operations:
            self.assert_valid_image(result, self.image.shape)
        self.assertEqual(spatial.histogram(self.image).shape, (256,))
        self.assert_valid_image(spatial.histogram_chart(self.image, self.reference))

    def test_spatial_filters(self):
        operations = (
            spatial.smooth_mean(self.image, 3),
            spatial.smooth_gaussian(self.image, 1.0),
            spatial.smooth_median(self.image, 3),
            spatial.smooth_min(self.image, 3),
            spatial.smooth_max(self.image, 3),
            spatial.edge_sobel(self.image),
            spatial.edge_prewitt(self.image),
            spatial.edge_laplacian(self.image),
            spatial.edge_laplacian(self.image, eight=True),
            spatial.detect_points(self.image),
            spatial.detect_lines(self.image, "Horizontal"),
            spatial.sharpen_laplacian(self.image),
            spatial.unsharp_mask(self.image, 1.0),
        )
        for result in operations:
            self.assert_valid_image(result, self.image.shape)

    def test_frequency_filters(self):
        self.assertEqual(frequency.distance_map((6, 8)).shape, (6, 8))
        self.assert_valid_image(frequency.spectrum(self.image), self.image.shape)
        for kind in ("ideal", "butterworth", "gaussian"):
            for highpass in (False, True):
                result = frequency.frequency_filter(
                    self.image, kind=kind, d0=3, order=2, highpass=highpass
                )
                self.assert_valid_image(result, self.image.shape)

    def test_noise_operations(self):
        rng = np.random.default_rng(42)
        self.assert_valid_image(noise.add_salt_pepper(self.image, 0.1, rng), self.image.shape)
        self.assert_valid_image(noise.add_gaussian(self.image, 10, rng), self.image.shape)
        self.assert_valid_image(noise.mean_geometric(self.image, 3), self.image.shape)
        self.assert_valid_image(noise.midpoint_filter(self.image, 3), self.image.shape)

    def test_segmentation(self):
        threshold = segmentation.otsu_threshold(self.image)
        self.assertGreaterEqual(threshold, 0)
        self.assertLessEqual(threshold, 255)
        result, returned_threshold = segmentation.segment_otsu(self.image)
        self.assertEqual(threshold, returned_threshold)
        self.assert_valid_image(result, self.image.shape)
        self.assert_valid_image(segmentation.segment_manual(self.image, 128), self.image.shape)

    def test_source_image_is_not_modified(self):
        original = self.image.copy()
        spatial.negative(self.image)
        spatial.smooth_mean(self.image, 3)
        np.testing.assert_array_equal(self.image, original)


if __name__ == "__main__":
    unittest.main()
