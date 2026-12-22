from imblearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from common import SEED, make_preprocessor


class BalancedGB(GradientBoostingClassifier):
    """Градиентный бустинг с весами классов (class_weight='balanced')."""
    def fit(self, X, y, sample_weight=None):
        weights = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=weights)


def make_pipe(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def make_tree(**params):
    return make_pipe(DecisionTreeClassifier(class_weight="balanced",
                                            random_state=SEED, **params))


def make_rf(**params):
    return RandomForestClassifier(class_weight="balanced_subsample", oob_score=True,
                                  random_state=SEED, n_jobs=-1, **params)


def make_gb(**params):
    return BalancedGB(random_state=SEED, **params)


def make_stacking(rf, gb):
    return StackingClassifier(
        estimators=[("rf", rf), ("gb", gb)],
        final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000),
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
