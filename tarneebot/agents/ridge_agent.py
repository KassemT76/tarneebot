# =============================================================================
#  ridge_agent.py  |  Learned bidding
# -----------------------------------------------------------------------------
#  What lives here: a ridge trick predictor that drives bidding and trump.
#  Who uses it:     the agent factory and bidding comparisons.
#  Why separate:    compare bidding policies with identical card play.
# =============================================================================

from functools import lru_cache
from importlib.resources import files
import json

from .bidding_features import hand_features
from .rule_agent import RuleAgent


@lru_cache(maxsize=1)
def load_model():
    """Loads the bundled ridge model once per Python process."""
    model_file = files(__package__).joinpath("ridge_model.json")
    return json.loads(model_file.read_text(encoding="utf-8"))


class RidgeAgent(RuleAgent):
    """Uses learned trick estimates for bidding and inherits rule-based play."""

    def estimate_tricks(self, hand, trump):
        """Predicts tricks for a hand and proposed trump, clipped to 0–13."""

        model = load_model()
        features = hand_features(hand, trump)
        values = [float(trump.value == suit) for suit in model["suits"]]
        values.extend(features[name] for name in model["features"])

        estimate = model["intercept"] + sum(
            coefficient * (value - mean) / scale
            for value, mean, scale, coefficient in zip(
                values, model["mean"], model["scale"],
                model["coefficients"], strict=True
            )
        )
        return min(13.0, max(0.0, estimate))