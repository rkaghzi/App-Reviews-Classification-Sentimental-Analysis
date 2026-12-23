import pandas as pd
from src.evaluate import compute_joint_accuracy, compute_task_metrics, evaluate_predictions


def test_hand_computed_metrics():
    # Verify Macro-F1, Weighted-F1, and Joint Accuracy on a small hand-computed example
    y_true = ["UI", "Functional", "Non-Functional", "MASKED"]
    y_pred = ["UI", "UI", "Non-Functional", "Functional"]
    res = compute_task_metrics(y_true, y_pred, ["UI", "Functional", "Non-Functional"])

    # UI: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3
    # Functional: TP=0, FP=0, FN=1 -> F1=0.0
    # Non-Functional: TP=1, FP=0, FN=0 -> F1=1.0
    expected_macro = (2.0 / 3.0 + 0.0 + 1.0) / 3.0
    assert abs(res["macro_f1"] - expected_macro) < 1e-6
    assert abs(res["weighted_f1"] - expected_macro) < 1e-6

    joint = compute_joint_accuracy(
        ["UI", "Functional", "MASKED"],
        ["UI", "UI", "Functional"],
        ["Positive", "Negative", "Neutral"],
        ["Positive", "Negative", "Neutral"],
    )
    # Only first two rows are unmasked for both; row 0 matches both, row 1 misses type -> 0.5
    assert abs(joint - 0.5) < 1e-6


def test_evaluate_dataframe():
    # Verify evaluate_predictions on standardized DataFrame
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "true_type": ["UI", "Functional", "Non-Functional"],
            "pred_type": ["UI", "Functional", "Non-Functional"],
            "true_sent": ["Positive", "Neutral", "Negative"],
            "pred_sent": ["Positive", "Neutral", "Negative"],
            "model": ["test", "test", "test"],
            "seed": [42, 42, 42],
            "split": ["val", "val", "val"],
        }
    )
    out = evaluate_predictions(df)
    assert out["type"]["macro_f1"] == 1.0
    assert out["sentiment"]["macro_f1"] == 1.0
    assert out["joint_accuracy"] == 1.0
