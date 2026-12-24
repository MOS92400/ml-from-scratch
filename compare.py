"""Runs the four models on both datasets and prints the comparison."""
from learn import *
import data

MODELS = {
    "nearest neighbours": lambda: Knn(5),
    "logistic":           lambda: Logistic(0.5, 500),
    "decision tree":      lambda: Tree(4),
    "random forest":      lambda: Forest(15, 4),
}


def run(name, rows, labels, note):
    print(f"\n{name}  ({len(rows)} rows, {sum(labels)} of class 1)")
    print(note)
    (tr, trl), (te, tel) = split(rows, labels, 0.3)
    tr, te = standardise(tr, te)
    print(f"\n{'model':<20}{'accuracy':>10}{'precision':>11}{'recall':>9}{'f1':>7}{'5-fold':>9}")
    for label, make in MODELS.items():
        model = make().fit(tr, trl)
        s = scores(tel, model.predict(te))
        mean, _ = cross_validate(make, rows, labels)
        print(f"{label:<20}{s['accuracy']:>10.3f}{s['precision']:>11.3f}"
              f"{s['recall']:>9.3f}{s['f1']:>7.3f}{mean:>9.3f}")

    # A model that always says the most common answer. Any real model must beat it.
    common = max(set(trl), key=trl.count)
    lazy = scores(tel, [common] * len(tel))
    print(f"{'always the same':<20}{lazy['accuracy']:>10.3f}{lazy['precision']:>11.3f}"
          f"{lazy['recall']:>9.3f}{lazy['f1']:>7.3f}")


def main():
    run("Loan repayment", *data.loans(),
        note="A straight line fits this: the rule behind it adds up four numbers.")
    run("Two rings", *data.rings(),
        note="No straight line can cut a ring out of a ring.")
    print("\nThe table says what each model is for. Logistic regression wins on the loans")
    print("and fails on the rings, because it can only draw one straight line. The tree")
    print("and the forest cut the space into boxes, so they handle both. Nearest")
    print("neighbours needs no training at all but has to compare every row at the end.")


if __name__ == "__main__":
    main()
