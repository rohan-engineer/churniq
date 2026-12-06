"""Run python decision_lab.py from this checkout. Python 3.10+, no dependencies."""
import csv
from math import exp, ceil
from pathlib import Path
from random import Random
from statistics import mean


def features(row):
    # Fixed units avoid estimating scaling parameters from evaluation records.
    return (1, float(row["tenure"]) / 72, float(row["MonthlyCharges"]) / 120,
            int(row["Contract"] == "Month-to-month"), int(row["InternetService"] == "Fiber optic"))


def predict(weights, x):
    return 1 / (1 + exp(-sum(w * v for w, v in zip(weights, x))))


def train(rows):
    weights = [0.0] * 5
    rng = Random(17)
    for epoch in range(30):
        rng.shuffle(rows)
        rate = 0.1 / (1 + epoch)
        for x, y in rows:
            error = y - predict(weights, x)
            for i, value in enumerate(x):
                weights[i] += rate * error * value
    return weights


def evaluate(rows):
    Random(42).shuffle(rows)
    a, b = int(len(rows) * .6), int(len(rows) * .8)
    fit, calibration, test = rows[:a], rows[a:b], rows[b:]
    weights = train(fit)
    prior = mean(y for _, y in fit)
    scored = [(predict(weights, x), y) for x, y in test]
    brier = mean((p - y) ** 2 for p, y in scored)
    constant = mean((prior - y) ** 2 for _, y in scored)
    print(f"Test n={len(test)} | Brier {brier:.4f} | constant {constant:.4f}")

    ranked = sorted(scored, key=lambda pair: -pair[0])
    prevalence = mean(y for _, y in ranked)
    print(f"Prevalence {prevalence:.3%}")
    for percent in (5, 10, 20):
        queue = ranked[:len(test) * percent // 100]
        precision = mean(y for _, y in queue)
        print(f"Top {percent}%: n={len(queue)}, precision {precision:.3%}, lift {precision/prevalence:.2f}x")

    # Split conformal prediction sets at nominal 90% marginal coverage.
    errors = sorted(abs(y - predict(weights, x)) for x, y in calibration)
    cutoff = errors[ceil(.9 * (len(errors) + 1)) - 1]
    sets = [{label for label in (0, 1) if abs(label - p) <= cutoff} for p, _ in scored]
    coverage = mean(y in choices for choices, (_, y) in zip(sets, scored))
    print(f"Coverage {coverage:.3%} | review {mean(len(s) != 1 for s in sets):.3%}")

    # Audit subgroup calibration by contract type.
    for monthly in (0, 1):
        group = [(p, y) for (p, y), (x, _) in zip(scored, test) if x[3] == monthly]
        gap = mean(p - y for p, y in group)
        print(f"Monthly={monthly} n={len(group)} predicted minus observed {gap:+.3%}")


if __name__ == "__main__":
    path = Path(__file__).parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        data = list(csv.DictReader(source))
    assert len({row["customerID"] for row in data}) == len(data)
    evaluate([(features(row), {"Yes": 1, "No": 0}[row["Churn"]]) for row in data])
