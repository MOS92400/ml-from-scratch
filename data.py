"""Two made-up datasets, so the project needs no download.

They are generated from rules, which means we know what a good model should find.
"""
import math
import random


def loans(n=400, seed=1):
    """Will this customer pay the loan back? Income and debt decide it, with noise."""
    rng = random.Random(seed)
    rows, labels = [], []
    for _ in range(n):
        income = rng.uniform(3, 40)          # thousands a month
        debt = rng.uniform(0, 25)            # thousands owed
        years = rng.uniform(0, 20)           # years in the job
        late = rng.randrange(0, 6)           # late payments in the past
        score = 0.35 * income - 0.30 * debt + 0.15 * years - 0.8 * late + rng.gauss(0, 1.2)
        rows.append([income, debt, years, late])
        labels.append(1 if score > 1.5 else 0)
    return rows, labels


def rings(n=400, seed=2):
    """A small circle inside a big one. No straight line can separate them."""
    rng = random.Random(seed)
    rows, labels = [], []
    for i in range(n):
        inside = i % 2
        r = rng.uniform(0, 1.2) if inside else rng.uniform(2.0, 3.2)
        a = rng.uniform(0, 6.2832)
        rows.append([r * math.cos(a), r * math.sin(a)])
        labels.append(inside)
    return rows, labels
