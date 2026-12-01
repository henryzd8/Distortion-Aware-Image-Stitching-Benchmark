"""Independent geometry checks for the synthetic image-pair experiment."""

import unittest

import numpy as np

import run_experiment as sim


class ImageSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene, cls.n_centers, cls.centers = sim.make_scene(
            "unique", "dense", seed=12345
        )

    def test_radial_inverse_covers_sensor_and_fitted_bounds(self):
        width = int(sim.CONFIG["image_width_px"])
        height = int(sim.CONFIG["image_height_px"])
        xx, yy = np.meshgrid(
            np.linspace(0, width - 1, 17),
            np.linspace(0, height - 1, 17),
        )
        sensor = sim.pixel_to_norm(np.column_stack((xx.ravel(), yy.ravel())))
        bounds = sim.CONFIG["joint_k1_bounds"]
        for k in sorted(set(sim.CONFIG["radial_distortion_abs_k1"] + bounds)):
            with self.subTest(k=k):
                distorted = sim.distort_norm(sensor, k)
                np.testing.assert_allclose(
                    sim.undistort_norm(distorted, k), sensor, atol=1e-9
                )
                recovered = sim.undistort_norm(sensor, k)
                np.testing.assert_allclose(
                    sim.distort_norm(recovered, k), sensor, atol=1e-9
                )

    def test_four_correspondences_recover_projective_transform(self):
        source = np.array(
            [[-0.8, -0.7], [0.7, -0.5], [0.8, 0.7], [-0.6, 0.9]]
        )
        expected = np.array(
            [[1.03, 0.02, -0.31], [-0.01, 0.98, 0.04], [0.003, -0.002, 1.0]]
        )
        target = sim.apply_homography(source, expected)
        fitted = sim.fit_homography(source, target)
        self.assertIsNotNone(fitted)
        np.testing.assert_allclose(
            sim.apply_homography(source, fitted), target, atol=1e-9
        )

    def test_rendered_views_share_scene_without_out_of_bounds_samples(self):
        width = int(sim.CONFIG["image_width_px"])
        overlap = min(sim.CONFIG["overlap_fractions"])
        shift = round(width * (1 - overlap))
        stress = max(sim.CONFIG["radial_distortion_abs_k1"])
        for k in (-stress, 0.0, stress):
            with self.subTest(k=k):
                left = sim.render_view(self.scene, 0.0, k, noise_seed=11)
                right = sim.render_view(self.scene, shift, k, noise_seed=12)
                self.assertEqual(left.shape, (width, width))
                self.assertEqual(right.shape, (width, width))
                self.assertTrue(np.isfinite(left).all())
                self.assertTrue(np.isfinite(right).all())
                if k == 0.0:
                    shared_mae = np.mean(np.abs(left[:, shift:] - right[:, : width - shift]))
                    self.assertLess(shared_mae, 0.005)

    def test_oracle_mapping_is_exact_and_wrong_matches_are_rejected(self):
        width = int(sim.CONFIG["image_width_px"])
        shift = round(width * 0.5)
        k_a, k_b = -0.02, 0.02
        source_pixels = np.array([[180.0, 70.0], [240.0, 160.0], [300.0, 250.0]])
        ideal_a = sim.pixel_to_norm(source_pixels)
        observed_a = sim.distort_norm(ideal_a, k_a)
        ideal_b = sim.pixel_to_norm(source_pixels - [shift, 0.0])
        observed_b = sim.distort_norm(ideal_b, k_b)
        predicted = sim.predict_with_radial(
            observed_a, sim.true_geometry_h(shift), k_a, k_b
        )
        np.testing.assert_allclose(predicted, observed_b, atol=1e-9)
        threshold = float(sim.CONFIG["true_correspondence_threshold_px"])
        self.assertTrue(np.all(np.linalg.norm(predicted - observed_b, axis=1) * sim.radius_scale() < threshold))
        wrong_pairs = observed_b[[1, 2, 0]]
        self.assertTrue(np.all(np.linalg.norm(predicted - wrong_pairs, axis=1) * sim.radius_scale() > threshold))
        rmse, _, evaluated = sim.registration_metrics(
            sim.true_geometry_h(shift), k_a, k_b, shift, k_a, k_b
        )
        self.assertGreater(evaluated, 0)
        self.assertLess(rmse, 1e-7)

    def test_missing_photometric_support_is_counted(self):
        width = int(sim.CONFIG["image_width_px"])
        shift = round(width * 0.5)
        left = sim.render_view(self.scene, 0.0, 0.0, noise_seed=21)
        right = sim.render_view(self.scene, shift, 0.0, noise_seed=22)
        true_h = sim.true_geometry_h(shift)
        oracle = sim.overlap_photometric_mae(
            left, right, true_h, 0.0, 0.0, shift, 0.0, 0.0
        )
        wrong_h = true_h.copy()
        wrong_h[0, 2] -= 0.6
        wrong = sim.overlap_photometric_mae(
            left, right, wrong_h, 0.0, 0.0, shift, 0.0, 0.0
        )
        self.assertGreater(oracle[1], 0.99)
        self.assertLess(oracle[0], 0.01)
        self.assertLess(wrong[1], oracle[1])
        self.assertGreater(wrong[2], oracle[2])


if __name__ == "__main__":
    unittest.main()
