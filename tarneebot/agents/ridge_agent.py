# =============================================================================
#  ridge_agent.py  |  Learned bidding
# -----------------------------------------------------------------------------
#  What lives here: RidgeAgent, which bids and picks trump with a trained ridge
#                   regression model, and load_model(), which reads that model.
#  Who uses it:     make_agents() ("ridge") and experiments/compare_sampling.py.
#  Why separate:    the bidder can be compared with RuleAgent while card play
#                   stays identical (RidgeAgent inherits RuleAgent's play).
#
#  The model lives in ridge_model.json next to this file. Refit it with
#    python -m tarneebot.experiments.train_bidding --export tarneebot/agents/ridge_model.json
# =============================================================================

from functools import lru_cache
from importlib.resources import files
import json

from ..game.cards import Card, Suit
from .bidding_features import hand_features
from .rule_agent import RuleAgent


@lru_cache(maxsize=1)
def load_model() -> dict:
    """
    Loads the bundled ridge model once per Python process. The dict holds
    "suits", "features", "intercept", "mean", "scale" and "coefficients".
    """
    model_file = files(__package__).joinpath("ridge_model.json")
    return json.loads(model_file.read_text(encoding="utf-8"))


class RidgeAgent(RuleAgent):
    """
    A RuleAgent whose trick estimate comes from the trained ridge model.

    RuleAgent's bidding and trump choice both call estimate_tricks(), so
    overriding it changes the auction and trump; redeal and card play are
    inherited unchanged.

    Attributes
    ----------
    weights : HeuristicWeights
        Inherited from RuleAgent; not used by the ridge estimate.
    """

    def estimate_tricks(self, hand: tuple[Card, ...], trump: Suit) -> float:
        """
        Predicts the tricks a hand should take with `trump` as trump, clipped
        to 0..13. The inputs are a one-hot trump suit followed by
        hand_features(), each standardized with the training mean and scale.
        """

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
