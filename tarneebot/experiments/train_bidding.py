"""Grouped 5-fold evaluation of ridge regression against RuleAgent's trick estimate.

Run from the repository root: python -m tarneebot.experiments.train_bidding
Needs numpy, unlike the rest of the package.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..agents.rule_agent import RuleAgent
from ..game.cards import Card, Suit


def load_dataset(csv_path):
    metadata_path = csv_path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    numeric_columns = [
        name for name in metadata["feature_columns"] if name != "proposed_trump"
    ]

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    baseline = RuleAgent()
    features, targets, folds, baseline_predictions = [], [], [], []

    for row in rows:
        trump = Suit(row["proposed_trump"])
        hand = tuple(Card.parse(card) for card in row["hand"].split())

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


def predict_ridge(train_x, train_y, test_x, alpha):
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1.0

    train_scaled = (train_x - mean) / scale
    test_scaled = (test_x - mean) / scale

    intercept = train_y.mean()
    penalty = alpha * np.eye(train_scaled.shape[1])
    coefficients = np.linalg.solve(
        train_scaled.T @ train_scaled + penalty,
        train_scaled.T @ (train_y - intercept),
    )

    return np.clip(intercept + test_scaled @ coefficients, 0, 13)


def report(name, targets, predictions):
    errors = np.abs(targets - predictions)
    print(f"{name:<18} MAE: {errors.mean():.3f} tricks")
    print(f"{'':18} Within one trick: {(errors <= 1).mean():.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv", type=Path, default=Path("data/week2_bidding.csv")
    )
    parser.add_argument("--alpha", type=float, default=10.0)
    args = parser.parse_args()
    if not np.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be a positive finite number")

    features, targets, folds, baseline = load_dataset(args.csv)
    unique_folds = np.unique(folds)
    if len(unique_folds) < 2:
        parser.error("the dataset must contain at least two populated folds")

    predictions = np.empty_like(targets)

    for fold in unique_folds:
        test = folds == fold
        train = ~test

        predictions[test] = predict_ridge(
            features[train], targets[train], features[test], args.alpha
        )
        print(f"Fold {fold}: {train.sum()} training rows, {test.sum()} held-out rows")

    print(f"\nResults across {len(targets)} held-out predictions")
    report("Rule-based", targets, baseline)
    report("Ridge regression", targets, predictions)


if __name__ == "__main__":
    main()