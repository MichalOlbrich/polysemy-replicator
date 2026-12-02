"""Small numerical and pipeline checks; no OED batch computation."""
import json
import unittest
from unittest.mock import patch
import numpy as np
from .noise import perturb_trajectory, validate_trajectory
from .uncertainty import wilson_interval, summarize_runs
from .pipeline import Config, analyze_lemma
from .fitting import fit_trajectory


class RobustnessTests(unittest.TestCase):
    def test_simplex_and_seed(self):
        observed = np.array([[0, .2, 1], [1, .8, 0.]])
        first = perturb_trajectory(observed, np.random.default_rng(12))
        np.testing.assert_array_equal(first, perturb_trajectory(observed, np.random.default_rng(12)))
        np.testing.assert_allclose(first.sum(axis=0), 1)
        self.assertTrue(np.all(first >= 0))
        np.testing.assert_array_equal(observed, perturb_trajectory(observed, np.random.default_rng(1), 0))
        self.assertFalse(np.array_equal(first, observed))
        with self.assertRaises(ValueError):
            validate_trajectory([1, 1, 2], observed)

    def test_wilson_and_failed_runs(self):
        low, high = wilson_interval(20, 20)
        self.assertAlmostEqual(low, .83887484, places=6)
        self.assertAlmostEqual(high, 1)
        self.assertIsNone(wilson_interval(0, 0))
        baseline = {"success": True, "A": [[0, 1], [-1, 0]]}
        summary = summarize_runs([baseline, {"success": False}], baseline)
        self.assertEqual(summary["n_failed"], 1)
        self.assertNotIn("sign_frequencies", summary["coefficients"][0])
        self.assertEqual(summary["coefficients"][1]["baseline_sign_agreement"]["proportion"], 1)

    def test_split_and_json(self):
        captured = []
        def fake_fit(years, observed, rng, **kwargs):
            captured.append(observed.copy())
            return {"success": True, "A": [[0, 1], [-1, 0]],
                    "y0_fit": observed[:, 0].tolist(), "train_rmse": 0.01}
        senses = {"a": {"y": [.4, .5, .6, .7]}, "b": {"y": [.6, .5, .4, .3]}}
        with patch("src.perturbation_analysis.pipeline.fit_trajectory", side_effect=fake_fit):
            result = analyze_lemma("test", [1, 2, 3, 4], senses, 1,
                                   Config(n_perturbations=2, dev_data_size=1))
        self.assertEqual(len(captured), 3)
        self.assertTrue(all(item.shape == (2, 3) for item in captured))
        self.assertEqual(result["train_years"], [1, 2, 3])
        self.assertEqual(len(result["observed"][0]), 4)
        json.dumps(result, allow_nan=False)

    def test_real_constant_trajectory_fit(self):
        fitted = fit_trajectory(np.array([0., 1., 2.]),
                                np.array([[.5, .5, .5], [.5, .5, .5]]),
                                np.random.default_rng(4), n_restarts=1, max_nfev=50)
        self.assertTrue(fitted["success"])
        self.assertLess(fitted["train_rmse"], .005)
        np.testing.assert_array_equal(np.diag(fitted["A"]), [0, 0])


if __name__ == "__main__":
    unittest.main()
