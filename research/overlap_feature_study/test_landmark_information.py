"""Small physics and identifiability checks for the oracle diagnostic."""

import unittest

import numpy as np
from scipy.optimize import least_squares

import landmark_information as model


class LandmarkInformationTests(unittest.TestCase):
    def test_radial_inverse_round_trips(self):
        points = np.random.default_rng(2).uniform(-0.9, 0.9, (100, 2))
        for k in (-0.04, 0.0, 0.04):
            np.testing.assert_allclose(model.undistort(model.distort(points, k), k), points, atol=1e-10)

    def test_fitting_bounds_invert_entire_observed_sensor(self):
        xy = np.linspace(-1.0, 1.0, 9)
        x, y = np.meshgrid(xy, xy)
        observed = np.column_stack((x.ravel(), y.ravel()))
        for k in (-model.K_BOUND, model.K_BOUND):
            np.testing.assert_allclose(model.distort(model.undistort(observed, k), k), observed, atol=1e-9)

    def test_truth_reprojects_and_can_be_recovered_without_noise(self):
        overlap, true_k = 0.5, 0.008
        a, b = model.visible_landmarks(np.random.default_rng(3), overlap, true_k, 128)
        za, zb = model.distort(a, true_k), model.distort(b, true_k)
        true_parameters = np.array([2 * (1 - overlap), 0.0, true_k])
        np.testing.assert_allclose(model.residual(true_parameters, za, zb), 0, atol=1e-8)
        fit = least_squares(model.residual, [1.0, 0.0, 0.0], args=(za, zb),
                            bounds=([-2.5, -2.5, -model.K_BOUND], [2.5, 2.5, model.K_BOUND]))
        np.testing.assert_allclose(fit.x, true_parameters, atol=1e-6)

    def test_same_seed_samples_same_points_at_different_distortions(self):
        a, b = model.visible_landmarks(np.random.default_rng(5), 0.25, -0.04, 32)
        a2, b2 = model.visible_landmarks(np.random.default_rng(5), 0.25, 0.04, 32)
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(b, b2)
        many, _ = model.visible_landmarks(np.random.default_rng(5), 0.25, 0.04, 128)
        np.testing.assert_array_equal(a, many[:32])

    def test_identical_views_have_no_shared_radial_information(self):
        a, b = model.visible_landmarks(np.random.default_rng(4), 1.0, 0.008, 32)
        za, zb = model.distort(a, 0.008), model.distort(b, 0.008)
        self.assertLess(model.radial_information(za, zb, np.zeros(2), 0.008), 1e-5)
        for k in (-0.04, 0.0, 0.04):
            np.testing.assert_allclose(model.residual(np.array([0.0, 0.0, k]), za, zb), 0, atol=1e-8)
        self.assertEqual(model.run_case(1.0, 32, 0.008, 31000)["status"], "unidentifiable_shared_k")


if __name__ == "__main__":
    unittest.main()
