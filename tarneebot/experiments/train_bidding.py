# =============================================================================
#  train_bidding.py  |  Learning to estimate tricks from a hand
# -----------------------------------------------------------------------------
#  What lives here: a grouped 5-fold evaluation of ridge regression against
#                   RuleAgent's hand-written trick estimate, on the bidding CSV,
#                   and (with --export) saving a model fitted on every row.
#  Who uses it:     run by hand, from the repository root:
#                       python -m tarneebot.experiments.train_bidding
#                       python -m tarneebot.experiments.train_bidding --export tarneebot/agents/ridge_model.json
#                   agents/ridge_agent.py plays with the exported model.
#  Why separate:    the only file that needs numpy; the rest of the package
#                   uses the standard library only.
# =============================================================================

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..agents.rule_agent import RuleAgent
from ..game.cards import Card, Suit


def load_dataset(csv_path):
    """
    Loads the bidding CSV as numpy arrays, plus RuleAgent's guess for every row.

    Parameters
    ----------
    csv_path : Path
        The CSV made by dataset.py. Its .metadata.json must sit next to it.

    Returns
    -------
    tuple of numpy.ndarray
        (features, targets, folds, baseline_predictions), one row per CSV row.
        Features are four 0/1 columns for the trump suit, then the numeric
        hand features named in the metadata.
    """

    # Step 1: read the metadata to learn which columns are features.
    metadata_path = csv_path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    numeric_columns = [
        name for name in metadata["feature_columns"] if name != "proposed_trump"
    ]

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    # Step 2: build the inputs, the target, the fold and the baseline guess per row.
    baseline = RuleAgent()
    features, targets, folds, baseline_predictions = [], [], [], []

    for row in rows:
        trump = Suit(row["proposed_trump"])
        hand = tuple(Card.parse(card) for card in row["hand"].split())

        # The trump suit becomes four 0/1 columns (one-hot encoding).
        suit_features = [float(trump == suit) for suit in Suit]
        numeric_features = [float(row[name]) for name in numeric_columns]

        features.append(suit_features + numeric_features)
        targets.append(float(row[metadata["target_column"]]))
        folds.append(int(row[metadata["fold_column"]]))
        baseline_predictions.append(baseline.estimate_tricks(hand, trump))

    return tuple(
        np.asarray(values)
        for values in (features, targets, folds, baseline_predictions)
    )


def fit_ridge(train_x, train_y, alpha):
    """
    Fits ridge regression (linear regression with a penalty on large weights)
    and returns (mean, scale, coefficients, intercept), everything needed to predict.
    """

    # Step 1: standardize each feature using the training rows only.
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1.0

    train_scaled = (train_x - mean) / scale

    # Step 2: solve (X^T X + alpha * I) w = X^T (y - mean(y)) for the weights w.
    intercept = train_y.mean()
    penalty = alpha * np.eye(train_scaled.shape[1])
    coefficients = np.linalg.solve(
        train_scaled.T @ train_scaled + penalty,
        train_scaled.T @ (train_y - intercept),
    )

    return mean, scale, coefficients, intercept


def predict_ridge(train_x, train_y, test_x, alpha):
    """Fits ridge on the training rows and predicts tricks for the test rows, clipped to 0..13."""

    mean, scale, coefficients, intercept = fit_ridge(train_x, train_y, alpha)
    return np.clip(intercept + ((test_x - mean) / scale) @ coefficients, 0, 13)


def report(name, targets, predictions):
    """Prints the mean absolute error and how often a prediction is within one trick."""
    errors = np.abs(targets - predictions)
    print(f"{name:<18} MAE: {errors.mean():.3f} tricks")
    print(f"{'':18} Within one trick: {(errors <= 1).mean():.1%}")


def main(argv=None):
    """
    Runs the cross-validation, prints both models' results, and optionally
    exports a model fitted on every row.

    Parameters
    ----------
    argv : list of str or None
        Command-line arguments; None reads sys.argv.

    Command-line options
    --------------------
    --csv PATH
        The dataset (default data/week2_bidding.csv).
    --alpha NUMBER
        Ridge penalty strength (default 10).
    --export PATH
        Also fit on all rows and write the model as JSON (the format
        agents/ridge_agent.py reads).

    Notes
    -----
    Each fold is held out once: the model trains on the other four folds and
    predicts the held-out one. Since every row from one base deal shares a fold,
    the model is never tested on a deal it trained on. RuleAgent needs no
    training, so its estimate is compared on the same rows.
    """

    # Step 1: read the options.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv", type=Path, default=Path("data/week2_bidding.csv")
    )
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--export", type=Path, help="save a model fitted on all rows")
    args = parser.parse_args(argv)

    if not np.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be a positive finite number")

    # Step 2: load the data.
    features, targets, folds, baseline = load_dataset(args.csv)
    unique_folds = np.unique(folds)

    if len(unique_folds) < 2:
        parser.error("the dataset must contain at least two populated folds")

    # Step 3: hold out each fold in turn and predict it.
    predictions = np.empty_like(targets)

    for fold in unique_folds:
        test = folds == fold
        train = ~test

        predictions[test] = predict_ridge(
            features[train], targets[train], features[test], args.alpha
        )
        print(f"Fold {fold}: {train.sum()} training rows, {test.sum()} held-out rows")

    # Step 4: compare the two models on all held-out predictions.
    print(f"\nResults across {len(targets)} held-out predictions")
    report("Rule-based", targets, baseline)
    report("Ridge regression", targets, predictions)

    # Step 5: optionally fit on every row and save the model for RidgeAgent.
    if args.export is not None:
        mean, scale, coefficients, intercept = fit_ridge(
            features, targets, args.alpha
        )
        metadata = json.loads(
            args.csv.with_suffix(".metadata.json").read_text(encoding="utf-8")
        )
        model = {
            "suits": [suit.value for suit in Suit],
            "features": [
                name for name in metadata["feature_columns"]
                if name != "proposed_trump"
            ],
            "intercept": float(intercept),
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "coefficients": coefficients.tolist(),
        }
        args.export.write_text(
            json.dumps(model, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
