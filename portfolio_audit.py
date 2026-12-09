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


def reliability(pairs):
    """Five fixed-width bins. The rightmost bin includes an exact score of 1."""
    groups = [[] for _ in range(5)]
    for probability, label in pairs:
        if not 0 <= probability <= 1 or label not in (0, 1):
            raise ValueError("Expected a probability in [0, 1] and a binary label")
        groups[min(int(probability * 5), 4)].append((probability, label))
    return groups


def print_reliability(pairs):
    print("Risk band       N  Churned   Predicted    Observed   Gap (pp)")
    total_gap = 0
    for index, group in enumerate(reliability(pairs)):
        end = "]" if index == 4 else ")"
        band = f"[{index * 20},{(index + 1) * 20}{end}"
        if not group:
            print(f"{band:10} {0:6} {0:8}          -           -          -")
            continue
        count = len(group)
        events = sum(y for _, y in group)
        predicted = mean(p for p, _ in group)
        observed = events / count
        gap = 100 * (predicted - observed)
        total_gap += count * abs(gap)
        print(f"{band:10} {count:6} {events:8} {predicted:10.2%} {observed:11.2%} {gap:+10.2f}")
    if pairs:
        print(f"Weighted absolute bin gap: {total_gap / len(pairs):.2f} pp")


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
    print_reliability(predictions)
