# Machine learning from scratch

[![tests](https://github.com/MOS92400/ml-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/MOS92400/ml-from-scratch/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Four classifiers written in plain Python, with no libraries at all, so you can read every
line and see what the algorithm actually does. This is the project a machine learning
course asks for: run several models on several datasets and say which one fits what.

```
python3 compare.py
```

## The models

- **Nearest neighbours** keeps the whole training set and copies the answer of the closest
  rows. No training, slow answers.
- **Logistic regression** moves one straight line a little at a time until it separates the
  classes as well as a line can.
- **Decision tree** asks yes-or-no questions about one column, choosing each question by
  the Gini score.
- **Random forest** grows many trees on different samples and lets them vote.

## The datasets

Both are generated from a rule, so we know what a good model should find. The first is loan
repayment, where the truth really is a weighted sum, and a straight line fits. The second is
a small circle inside a big one, where no straight line can work.

That contrast is the whole result: logistic regression wins the first and fails the second.
The table shows it rather than claiming it.

## How the models are judged

Accuracy alone lies. A model that always answers "no" scores 95% on data where only 5% is
"yes", and finds nothing. So the table prints precision, recall and F1 next to accuracy,
plus five-fold cross validation, and a lazy model that always gives the same answer as a
floor to beat.

The columns are scaled using the training set only. Scaling with the test set included
leaks information the model is not supposed to have, and makes the scores look better than
they are.

## Tests

```
python3 -m unittest -v
```

The tests check behaviour, not only code: every model learns data it has already seen, the
sigmoid survives huge numbers without overflowing, scaling a constant column does not divide
by zero, accuracy hides a useless model while recall exposes it, and a straight line really
does fail on the rings while a tree does not.

## Limits

Two classes only, small data, and loops instead of matrices, so it is slow on anything real.
For real work use scikit-learn. This is here to show what scikit-learn is doing inside.

## About this project

Part of a set of open projects covering one university subject each, listed at
[subjects explained](https://github.com/MOS92400/subjects-explained). Field: Machine learning.
Written in plain Python with no dependencies, so it runs anywhere Python runs.

**Keywords:** machine learning from scratch, k nearest neighbours, logistic regression, decision tree, random forest, cross validation, precision recall, no numpy, pure python.

## License

MIT. See [LICENSE](LICENSE).
