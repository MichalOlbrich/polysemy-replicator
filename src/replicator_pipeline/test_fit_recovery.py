"""Regression checks for numerical failures and batch worker recovery."""

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import signal
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from src.replicator_pipeline import numeric_model_v2, numeric_model_v3, replicator_experiment


class FitRecoveryTests(unittest.TestCase):
    def test_repelling_mass_mode_does_not_break_simplex_trajectory(self):
        years = np.arange(0, 250, 10)
        y0 = np.full(3, (1 + 1e-12) / 3)
        A = 10 * (np.eye(3) - 1)
        prediction = numeric_model_v2.simulate_model(years, y0, A, "replicator")
        np.testing.assert_allclose(prediction, np.broadcast_to(np.full(3, 1 / 3), (len(years), 3)))

    def test_integrator_failure_retries_with_bdf(self):
        integrate = numeric_model_v2.solve_ivp

        def fail_lsoda(*args, method, **kwargs):
            if method == "LSODA":
                raise numeric_model_v2.IntegrationError("Injected LSODA failure")
            return integrate(*args, method=method, **kwargs)

        with patch.object(numeric_model_v2, "solve_ivp", side_effect=fail_lsoda) as solver:
            prediction = numeric_model_v2.simulate_model([0, 1], [.5, .5], np.zeros((2, 2)), "replicator")
        np.testing.assert_allclose(prediction, [[.5, .5], [.5, .5]])
        self.assertEqual([call.kwargs["method"] for call in solver.call_args_list], ["LSODA", "BDF"])

    def test_penalty_only_restarts_raise_fit_failed(self):
        penalty = np.full(10, numeric_model_v2.INVALID_RESIDUAL)
        result = {"status": 1, "cost": float(penalty @ penalty / 2), "fun": penalty}
        senses = {"a": {"y": [.4, .5, .6]}, "b": {"y": [.6, .5, .4]}}
        with patch.object(numeric_model_v3, "least_squares", return_value=SimpleNamespace(**result)):
            with redirect_stdout(StringIO()), self.assertRaisesRegex(numeric_model_v3.FitFailed, "all 2"):
                numeric_model_v3.fit_competition_model_multiple_restarts(
                    [0, 1, 2], senses, 1, n_restarts=2, save=False, plot=False,
                )

    def test_signal_and_timeout_retry_with_bdf(self):
        crash = subprocess.CompletedProcess([], -signal.SIGSEGV)
        timeout = subprocess.TimeoutExpired([], 5)
        for failure in (crash, timeout):
            with self.subTest(failure=failure):
                with patch.object(subprocess, "run", side_effect=[
                    failure, subprocess.CompletedProcess([], 0)
                ]) as worker, redirect_stdout(StringIO()):
                    replicator_experiment.run_fit_worker({"source": "test"}, 5)
                self.assertIn('"solver": "LSODA"', worker.call_args_list[0].kwargs["input"])
                self.assertIn('"solver": "BDF"', worker.call_args_list[1].kwargs["input"])


if __name__ == "__main__":
    unittest.main()
