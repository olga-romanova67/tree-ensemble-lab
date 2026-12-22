import numpy as np
from sklearn.metrics import roc_auc_score


def oob_auc(forest, y_train):
    """ROC-AUC по объектам, не попавшим в бутстреп-выборку дерева."""
    return roc_auc_score(y_train, forest.oob_decision_function_[:, 1])


def root_information_gain(tree):
    """Информационный выигрыш первого разбиения дерева."""
    t = tree.tree_
    left, right = t.children_left[0], t.children_right[0]
    w = t.weighted_n_node_samples
    children = (w[left] * t.impurity[left] + w[right] * t.impurity[right]) / w[0]
    return float(np.round(t.impurity[0] - children, 4))
