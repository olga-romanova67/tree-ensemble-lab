import sys
from pathlib import Path
import pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from common import split, make_preprocessor, CAT_COLS


def sample():
    X = pd.DataFrame({c: ["a", "b"] * 50 for c in CAT_COLS})
    X["amount_usd"] = range(100)
    y = pd.Series([1] * 10 + [0] * 90)
    return X, y


def test_split_size():
    X_train, X_test, _, _ = split(*sample())
    assert (len(X_train), len(X_test)) == (80, 20)


def test_split_stratified():
    *_, y_train, y_test = split(*sample())
    assert (y_train.sum(), y_test.sum()) == (8, 2)


def test_preprocessor_columns():
    X, _ = sample()
    assert make_preprocessor().fit_transform(X).shape[1] == 11
