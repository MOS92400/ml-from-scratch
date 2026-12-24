"""Machine learning written out in plain Python: no numpy, no scikit-learn.

Every algorithm here is short enough to read in one sitting, which is the point.
"""
import math
import random


# ---------- getting the data ready ----------

def split(rows, labels, part=0.3, seed=0):
    """Keeps part of the data aside. A model is judged on data it has never seen."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    cut = int(len(rows) * (1 - part))
    pick = lambda idx: ([rows[i] for i in idx], [labels[i] for i in idx])
    return pick(order[:cut]), pick(order[cut:])


def standardise(train, *others):
    """Puts every column on the same scale, using the training set only.

    Using the test set here would leak information the model should not have.
    """
    cols = list(zip(*train))
    mean = [sum(c) / len(c) for c in cols]
    sd = [math.sqrt(sum((v - m) ** 2 for v in c) / len(c)) or 1.0 for c, m in zip(cols, mean)]
    fix = lambda rows: [[(v - m) / s for v, m, s in zip(r, mean, sd)] for r in rows]
    return (fix(train), *(fix(o) for o in others))


# ---------- the models ----------

class Knn:
    """Remembers everything, then copies the answer of the nearest neighbours."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, rows, labels):
        self.rows, self.labels = rows, labels
        return self

    def predict_one(self, row):
        near = sorted(range(len(self.rows)),
                      key=lambda i: sum((a - b) ** 2 for a, b in zip(row, self.rows[i])))[:self.k]
        votes = {}
        for i in near:
            votes[self.labels[i]] = votes.get(self.labels[i], 0) + 1
        return max(votes, key=votes.get)

    def predict(self, rows):
        return [self.predict_one(r) for r in rows]


class Logistic:
    """Draws one straight line between the two classes, moving it a little at a time."""

    def __init__(self, rate=0.1, rounds=400):
        self.rate, self.rounds = rate, rounds

    @staticmethod
    def squash(z):
        # Written in two pieces so a large negative z cannot overflow.
        if z >= 0:
            return 1 / (1 + math.exp(-z))
        e = math.exp(z)
        return e / (1 + e)

    def fit(self, rows, labels):
        n = len(rows[0])
        self.w, self.b = [0.0] * n, 0.0
        for _ in range(self.rounds):
            dw, db = [0.0] * n, 0.0
            for row, y in zip(rows, labels):
                error = self.squash(sum(wi * x for wi, x in zip(self.w, row)) + self.b) - y
                for j, x in enumerate(row):
                    dw[j] += error * x
                db += error
            m = len(rows)
            self.w = [wi - self.rate * d / m for wi, d in zip(self.w, dw)]
            self.b -= self.rate * db / m
        return self

    def chance(self, row):
        return self.squash(sum(wi * x for wi, x in zip(self.w, row)) + self.b)

    def predict(self, rows):
        return [1 if self.chance(r) >= 0.5 else 0 for r in rows]


class Tree:
    """Asks yes-or-no questions about one column at a time."""

    def __init__(self, depth=4, min_rows=5):
        self.depth, self.min_rows = depth, min_rows

    @staticmethod
    def gini(labels):
        """0 when every label is the same, 0.5 when a two-class group is half and half."""
        if not labels:
            return 0.0
        out = 1.0
        for label in set(labels):
            out -= (labels.count(label) / len(labels)) ** 2
        return out

    def grow(self, rows, labels, depth):
        common = max(set(labels), key=labels.count)
        if depth == 0 or len(rows) < self.min_rows or len(set(labels)) == 1:
            return common
        best = None
        for col in range(len(rows[0])):
            values = sorted(set(r[col] for r in rows))
            for a, b in zip(values, values[1:]):
                cut = (a + b) / 2
                left = [i for i, r in enumerate(rows) if r[col] <= cut]
                right = [i for i in range(len(rows)) if i not in set(left)]
                if not left or not right:
                    continue
                score = (len(left) * self.gini([labels[i] for i in left])
                         + len(right) * self.gini([labels[i] for i in right])) / len(rows)
                if best is None or score < best[0]:
                    best = (score, col, cut, left, right)
        if best is None or best[0] >= self.gini(labels) - 1e-12:
            return common
        _, col, cut, left, right = best
        pick = lambda idx: ([rows[i] for i in idx], [labels[i] for i in idx])
        return (col, cut,
                self.grow(*pick(left), depth - 1),
                self.grow(*pick(right), depth - 1))

    def fit(self, rows, labels):
        self.root = self.grow(rows, labels, self.depth)
        return self

    def predict_one(self, row, node=None):
        node = self.root if node is None else node
        while isinstance(node, tuple):
            col, cut, left, right = node
            node = left if row[col] <= cut else right
        return node

    def predict(self, rows):
        return [self.predict_one(r) for r in rows]


class Forest:
    """Many trees, each on a different sample. Their votes beat any single tree."""

    def __init__(self, trees=15, depth=4, seed=0):
        self.n, self.depth, self.seed = trees, depth, seed

    def fit(self, rows, labels):
        rng = random.Random(self.seed)
        self.trees = []
        for _ in range(self.n):
            pick = [rng.randrange(len(rows)) for _ in rows]
            self.trees.append(Tree(self.depth).fit([rows[i] for i in pick],
                                                   [labels[i] for i in pick]))
        return self

    def predict(self, rows):
        out = []
        for row in rows:
            votes = [t.predict_one(row) for t in self.trees]
            out.append(max(set(votes), key=votes.count))
        return out


# ---------- judging a model ----------

def confusion(truth, guess):
    tp = sum(1 for t, g in zip(truth, guess) if t == 1 and g == 1)
    tn = sum(1 for t, g in zip(truth, guess) if t == 0 and g == 0)
    fp = sum(1 for t, g in zip(truth, guess) if t == 0 and g == 1)
    fn = sum(1 for t, g in zip(truth, guess) if t == 1 and g == 0)
    return tp, fp, fn, tn


def scores(truth, guess):
    tp, fp, fn, tn = confusion(truth, guess)
    safe = lambda a, b: a / b if b else 0.0
    precision, recall = safe(tp, tp + fp), safe(tp, tp + fn)
    return {
        "accuracy": safe(tp + tn, len(truth)),
        "precision": precision,
        "recall": recall,
        "f1": safe(2 * precision * recall, precision + recall),
    }


def cross_validate(make, rows, labels, folds=5):
    """Trains the model `folds` times, each time holding a different slice back."""
    size = len(rows) // folds
    out = []
    for f in range(folds):
        lo, hi = f * size, (f + 1) * size
        test_rows, test_labels = rows[lo:hi], labels[lo:hi]
        train_rows = rows[:lo] + rows[hi:]
        train_labels = labels[:lo] + labels[hi:]
        train_rows, test_rows = standardise(train_rows, test_rows)
        model = make().fit(train_rows, train_labels)
        out.append(scores(test_labels, model.predict(test_rows))["accuracy"])
    return sum(out) / len(out), out
