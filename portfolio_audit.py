"""Run from the ChurnIQ root with Python 3.10+. No external packages."""
import csv
import random
from pathlib import Path
from statistics import mean

from decision_lab import features, predict, train


def score(rows, mask):
    def transform(row):
        values = features(row)
        return tuple(0 if i == mask else value for i, value in enumerate(values))

    def encode(row):
        return transform(row), {"Yes": 1, "No": 0}[row["Churn"]]

    fit = [encode(row) for row in rows[:5000]]
    weights = train(fit)
    return [(predict(weights, x), y) for x, y in map(encode, rows[5000:])]


def brier(pairs):
    return mean((p - y) ** 2 for p, y in pairs)


def feature_audit(rows, baseline):
    print("Full Brier", round(brier(baseline), 5))
    for i, name in enumerate(["tenure", "charges", "contract", "fiber"], 1):
        reduced = score(rows, i)
        print(name, "Brier change after removal", round(brier(reduced) - brier(baseline), 5))


def capacity(pairs):
    rng = random.Random(83)
    estimates = []
    for _ in range(500):
        sample = rng.choices(pairs, k=len(pairs))
        sample.sort(key=lambda item: item[0], reverse=True)
        estimates.append(mean(y for _, y in sample[:200]))
    estimates.sort()
    ranked = sorted(pairs, key=lambda item: -item[0])
    print("Top 200 observed", sum(y for _, y in ranked[:200]))
    print("Bootstrap precision interval", estimates[12], estimates[487])


def shift(rows, pairs):
    # Reweight monthly and fixed contracts while holding within-group outcomes fixed.
    groups = {True: [], False: []}
    for row, pair in zip(rows[5000:], pairs):
        groups[row["Contract"] == "Month-to-month"].append(pair)
    for share in [.25, .5, .75]:
        error = share * brier(groups[True]) + (1 - share) * brier(groups[False])
        print("Monthly mix", share, "weighted Brier", round(error, 5))


if __name__ == "__main__":
    path = Path(__file__).parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == len({row["customerID"] for row in rows}) == 7043
    random.Random(73).shuffle(rows)
    predictions = score(rows, None)
    feature_audit(rows, predictions)
    capacity(predictions)
    shift(rows, predictions)
