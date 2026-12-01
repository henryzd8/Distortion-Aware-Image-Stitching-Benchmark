"""Independent sanity checks for the public-microscopy texture probe."""

import unittest

import numpy as np
from PIL import Image

import run_real_image_probe as probe


class RealImageProbeTests(unittest.TestCase):
    def test_source_checksum(self):
        self.assertEqual(probe.sha256_file(probe.SOURCE), probe.SOURCE_SHA256)

    def test_zero_distortion_crops_share_exactly_the_same_pixels(self):
        with Image.open(probe.SOURCE) as image:
            source = np.asarray(image, dtype=np.float32) / 255.0
        shift = probe.TILE_SIZE // 2
        a = probe.render_tile(source, (16.0, 136.0), 0.0)
        b = probe.render_tile(source, (16.0 + shift, 136.0), 0.0)
        np.testing.assert_allclose(a[:, shift:], b[:, :probe.TILE_SIZE - shift], atol=1e-7)

    def test_radial_inverse_on_observed_sensor(self):
        axis = np.linspace(-1.0, 1.0, 9)
        x, y = np.meshgrid(axis, axis)
        observed = np.column_stack([x.ravel(), y.ravel()])
        for k in (-0.04, -0.008, 0.0, 0.008, 0.04):
            with self.subTest(k=k):
                recovered = probe.undistort(observed, k)
                np.testing.assert_allclose(probe.distort(recovered, k), observed, atol=1e-9)

    def test_world_geometry_agrees_for_two_cameras(self):
        origin_a, origin_b = (16.0, 136.0), (136.0, 136.0)
        world = np.array([[160.0, 160.0], [180.0, 220.0], [220.0, 300.0]])
        observed_a = probe.world_to_observed(world, origin_a, -0.02)
        observed_b = probe.world_to_observed(world, origin_b, 0.02)
        np.testing.assert_allclose(probe.observed_to_world(observed_a, origin_a, -0.02), world, atol=1e-8)
        np.testing.assert_allclose(probe.observed_to_world(observed_b, origin_b, 0.02), world, atol=1e-8)

    def test_four_correspondences_recover_homography(self):
        points = np.array([[10.0, 12.0], [180.0, 10.0], [200.0, 190.0], [12.0, 200.0]])
        expected = np.array([[1.0, 0.02, -25.0], [-0.01, 0.99, 4.0], [0.0001, -0.0002, 1.0]])
        target = probe.apply_homography(points, expected)
        fitted = probe.fit_homography(points, target)
        self.assertIsNotNone(fitted)
        np.testing.assert_allclose(probe.apply_homography(points, fitted), target, atol=1e-7)

    def test_nonfinite_predictions_reduce_truth_grid_coverage(self):
        truth = np.array([[10.0, 10.0], [30.0, 30.0], [60.0, 60.0]])
        predicted = truth.copy()
        predicted[0] = [np.nan, np.nan]
        error, coverage = probe.geometry_metrics(predicted, truth)
        self.assertAlmostEqual(coverage, 2 / 3)
        self.assertAlmostEqual(error, 0.0)


if __name__ == "__main__":
    unittest.main()
