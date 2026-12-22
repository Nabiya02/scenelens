"""Evaluation helpers for event predictions against labeled ground truth."""

from sklearn.metrics import precision_score, recall_score, f1_score


def binary_metrics(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")

    # zero_division prevents an empty or all-negative class from breaking evaluation.
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
