import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, ConfusionMatrixDisplay)
from sklearn.tree import plot_tree

SEED = 42
TARGET = "is_fraud"
CLASSES = ["Легитимная", "Мошенническая"]
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]


def load_data(path="../data/credit_card_fraud_2026.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["transaction_id", TARGET])
    bool_cols = X.select_dtypes("bool").columns
    X[bool_cols] = X[bool_cols].astype(int)
    return X, df[TARGET]


def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def make_preprocessor():
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)],
        remainder="passthrough", verbose_feature_names_out=False)


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    rec1 = recall_score(y_test, pred)
    rec0 = recall_score(y_test, pred, pos_label=0)
    return {"Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": rec1, "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
            "G-mean": (rec1 * rec0) ** 0.5}


def draw_tree(pipe):
    plt.figure(figsize=(18, 8))
    plot_tree(pipe["model"], feature_names=pipe["prep"].get_feature_names_out(),
              class_names=CLASSES, filled=True, fontsize=8)
    plt.title("Дерево решений (max_depth=3)")
    plt.show()


def plot_confusion(model, X_test, y_test, title):
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test,
                                          display_labels=CLASSES, cmap="Blues")
    plt.title(title)
    plt.show()
