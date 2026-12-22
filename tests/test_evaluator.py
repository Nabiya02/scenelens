from app.evaluator import binary_metrics


def test_binary_metrics():
    # One true positive and one false negative exercise both recall and F1.
    metrics = binary_metrics([1, 1, 0, 0], [1, 0, 0, 0])
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert round(metrics["f1"], 2) == 0.67
