# =============================================================================
#  test_train_bidding.py  |  Tests for the ridge training script
# -----------------------------------------------------------------------------
#  What lives here: checks that --export reproduces the bundled ridge model and
#                   that fit_ridge and predict_ridge agree.
#  Who uses it:     python -m unittest (skipped when NumPy is not installed).
#  Why separate:    the only tests that need NumPy.
# =============================================================================

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[2]
"""The repository root, where data/ and tarneebot/ live."""


@unittest.skipIf(np is None, "NumPy is not installed")
class TrainBiddingTests(unittest.TestCase):
    """Tests for fit_ridge, predict_ridge and the --export option."""

    def test_export_reproduces_bundled_model(self):
        """Checks refitting on data/week2_bidding.csv gives the bundled ridge_model.json."""

        from tarneebot.experiments.train_bidding import main

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            with redirect_stdout(io.StringIO()):
                main(["--csv", str(ROOT / "data/week2_bidding.csv"), "--export", str(path)])
            exported = json.loads(path.read_text(encoding="utf-8"))

        bundled = json.loads((ROOT / "tarneebot/agents/ridge_model.json").read_text(encoding="utf-8"))
        self.assertEqual(exported["suits"], bundled["suits"])
        self.assertEqual(exported["features"], bundled["features"])
        self.assertAlmostEqual(exported["intercept"], bundled["intercept"])
        for key in ("mean", "scale", "coefficients"):
            np.testing.assert_allclose(exported[key], bundled[key], rtol=0, atol=1e-9)

    def test_predict_uses_fitted_parameters(self):
        """Checks predict_ridge equals the fit_ridge formula, clipped to 0..13."""

        from tarneebot.experiments.train_bidding import fit_ridge, predict_ridge

        rng = np.random.default_rng(0)
        x = rng.normal(size=(40, 3))
        x[:, 2] = 1.0  # a constant column must not divide by zero
        y = 6 + x[:, 0] * 3 - x[:, 1]
        mean, scale, coefficients, intercept = fit_ridge(x, y, 1.0)
        self.assertEqual(scale[2], 1.0)
        expected = np.clip(intercept + ((x - mean) / scale) @ coefficients, 0, 13)
        np.testing.assert_allclose(predict_ridge(x, y, x, 1.0), expected)


if __name__ == "__main__":
    unittest.main()
