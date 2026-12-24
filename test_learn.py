import unittest
from learn import *
import data


class Preparation(unittest.TestCase):
    def test_split_keeps_every_row_once(self):
        rows = [[i] for i in range(100)]
        (tr, trl), (te, tel) = split(rows, list(range(100)), 0.25)
        self.assertEqual(len(tr), 75)
        self.assertEqual(len(te), 25)
        self.assertEqual(sorted(trl + tel), list(range(100)))

    def test_split_is_the_same_every_run(self):
        rows, labels = data.loans(50)
        self.assertEqual(split(rows, labels)[1], split(rows, labels)[1])

    def test_standardising_centres_the_training_set(self):
        train = [[10, 100], [20, 200], [30, 300]]
        out, = standardise(train)
        for col in zip(*out):
            self.assertAlmostEqual(sum(col) / len(col), 0, 9)

    def test_the_test_set_uses_the_training_numbers(self):
        train = [[10], [20], [30]]
        _, test = standardise(train, [[20]])
        self.assertAlmostEqual(test[0][0], 0, 9)

    def test_a_column_that_never_changes_does_not_divide_by_zero(self):
        out, = standardise([[5, 1], [5, 2], [5, 3]])
        self.assertEqual([r[0] for r in out], [0.0, 0.0, 0.0])


class Models(unittest.TestCase):
    easy = ([[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]], [0, 0, 0, 1, 1, 1])

    def test_each_model_learns_a_case_it_has_already_seen(self):
        for make in (lambda: Knn(1), lambda: Logistic(0.5, 800), lambda: Tree(3, 2),
                     lambda: Forest(9, 3)):
            with self.subTest(make().__class__.__name__):
                model = make().fit(*self.easy)
                self.assertEqual(model.predict(self.easy[0]), self.easy[1])

    def test_logistic_gives_a_chance_between_zero_and_one(self):
        model = Logistic().fit(*self.easy)
        for row in self.easy[0]:
            self.assertTrue(0 <= model.chance(row) <= 1)

    def test_the_squash_survives_huge_numbers(self):
        self.assertAlmostEqual(Logistic.squash(-1000), 0, 9)
        self.assertAlmostEqual(Logistic.squash(1000), 1, 9)

    def test_gini_is_zero_when_everything_agrees(self):
        self.assertEqual(Tree.gini([1, 1, 1]), 0)
        self.assertAlmostEqual(Tree.gini([0, 1]), 0.5)
        self.assertEqual(Tree.gini([]), 0)

    def test_a_tree_with_no_depth_just_votes(self):
        self.assertEqual(Tree(0).fit(*self.easy).predict([[0, 0]]), [0])

    def test_every_model_beats_guessing_on_the_loans(self):
        rows, labels = data.loans()
        common = max(set(labels), key=labels.count)
        floor = labels.count(common) / len(labels)
        for name, make in (("knn", lambda: Knn(5)), ("logistic", lambda: Logistic(0.5, 400)),
                           ("tree", lambda: Tree(4)), ("forest", lambda: Forest(11, 4))):
            with self.subTest(name):
                mean, _ = cross_validate(make, rows, labels)
                self.assertGreater(mean, floor + 0.05)

    def test_a_straight_line_cannot_cut_the_rings(self):
        rows, labels = data.rings()
        line, _ = cross_validate(lambda: Logistic(0.5, 400), rows, labels)
        tree, _ = cross_validate(lambda: Tree(5), rows, labels)
        self.assertLess(line, 0.7)
        self.assertGreater(tree, 0.9)


class Scoring(unittest.TestCase):
    def test_a_perfect_guess_scores_one(self):
        s = scores([1, 0, 1, 0], [1, 0, 1, 0])
        self.assertEqual([s["accuracy"], s["precision"], s["recall"], s["f1"]], [1, 1, 1, 1])

    def test_accuracy_hides_a_useless_model(self):
        truth = [1] * 5 + [0] * 95
        s = scores(truth, [0] * 100)
        self.assertAlmostEqual(s["accuracy"], 0.95)
        self.assertEqual(s["recall"], 0)      # It finds none of the five.

    def test_confusion_counts_add_up(self):
        truth, guess = [1, 1, 0, 0, 1], [1, 0, 0, 1, 1]
        self.assertEqual(confusion(truth, guess), (2, 1, 1, 1))
        self.assertEqual(sum(confusion(truth, guess)), len(truth))

    def test_cross_validation_returns_one_score_per_fold(self):
        rows, labels = data.loans(100)
        mean, folds = cross_validate(lambda: Tree(3), rows, labels, 5)
        self.assertEqual(len(folds), 5)
        self.assertAlmostEqual(mean, sum(folds) / 5)


if __name__ == "__main__":
    unittest.main()
