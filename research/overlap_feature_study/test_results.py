"""Consistency checks for the completed full image-pair experiment."""

import json
from pathlib import Path
import unittest

import pandas as pd

from analyze_pairing import METHODS, summarize


ROOT = Path(__file__).resolve().parent


class FullResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        cls.rows = pd.read_csv(ROOT / "results" / "per_case.csv")

    def test_complete_factorial_and_one_row_per_method(self):
        c = self.config
        modes_per_scene = 1 + (len(c["radial_distortion_abs_k1"]) - 1) * len(c["camera_modes"])
        expected_pairs = (len(c["overlap_fractions"]) * len(c["pattern_modes"])
                          * len(c["feature_spacing_px"]) * c["full_replicates_per_pattern_density"]
                          * modes_per_scene)
        self.assertEqual(self.rows.case_id.nunique(), expected_pairs)
        self.assertEqual(len(self.rows), expected_pairs * 4)
        self.assertFalse(self.rows.duplicated(["case_id", "estimator"]).any())
        self.assertTrue(self.rows.groupby("case_id").estimator.nunique().eq(4).all())

    def test_matches_and_inliers_are_accounted_for(self):
        p = self.rows
        self.assertTrue((p.n_true_correspondences + p.n_false_correspondences == p.n_tentative_matches).all())
        self.assertTrue((p.n_inlier_true_matches <= p.n_inliers).all())
        self.assertTrue((p.n_inliers <= p.n_tentative_matches).all())

    def test_accuracy_includes_failures_and_oracle_is_exact(self):
        p = self.rows
        self.assertTrue(((~p.accurate_registration) | (p.success & (p.registration_grid_rmse_px <= 3))).all())
        oracle = p[p.estimator == "oracle_true_geometry"]
        self.assertTrue(oracle.accurate_registration.all())
        self.assertLess(oracle.registration_grid_rmse_px.max(), 1e-6)

    def test_signed_and_motif_pairing_preserve_denominators(self):
        signed, paired = summarize(self.rows)
        shared = self.rows[self.rows.camera_mode.isin(["shared", "shared_zero"]) & self.rows.estimator.isin(METHODS)]
        self.assertEqual(signed.cases.sum(), len(shared))
        self.assertEqual(paired.paired_scenes.sum() * 2, len(shared))
        self.assertTrue((signed.accurate_models <= signed.cases).all())
        self.assertTrue((paired.unique_only_accurate <= paired.unique_accurate).all())
        self.assertTrue((paired.periodic_only_accurate <= paired.periodic_accurate).all())


if __name__ == "__main__":
    unittest.main()
