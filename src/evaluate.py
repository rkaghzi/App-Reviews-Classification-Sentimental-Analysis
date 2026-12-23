from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

TYPE_LABELS = ["UI", "Functional", "Non-Functional"]
SENT_LABELS = ["Positive", "Negative", "Neutral"]


def compute_task_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    # Compute Macro-F1, Weighted-F1, per-class P/R/F1, and confusion matrix
    valid_idx = [i for i, y in enumerate(y_true) if y != "MASKED"]
    if not valid_idx:
        return {"macro_f1": 0.0, "weighted_f1": 0.0, "per_class": {}, "confusion_matrix": []}

    yt = [y_true[i] for i in valid_idx]
    yp = [y_pred[i] for i in valid_idx]

    macro_f1 = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        yt, yp, labels=labels, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(labels)
    }
    cm = confusion_matrix(yt, yp, labels=labels).tolist()
    return {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def compute_joint_accuracy(
    true_type: list[str],
    pred_type: list[str],
    true_sent: list[str],
    pred_sent: list[str],
) -> float:
    # Compute joint accuracy only on rows where both ground-truth labels are unmasked
    valid_idx = [
        i
        for i, (tt, ts) in enumerate(zip(true_type, true_sent))
        if tt != "MASKED" and ts != "MASKED"
    ]
    if not valid_idx:
        return 0.0
    correct = sum(
        1
        for i in valid_idx
        if true_type[i] == pred_type[i] and true_sent[i] == pred_sent[i]
    )
    return float(correct / len(valid_idx))


def evaluate_predictions(df: pd.DataFrame) -> dict:
    # Evaluate a standardized prediction DataFrame
    type_metrics = compute_task_metrics(
        df["true_type"].tolist(), df["pred_type"].tolist(), TYPE_LABELS
    )
    sent_metrics = compute_task_metrics(
        df["true_sent"].tolist(), df["pred_sent"].tolist(), SENT_LABELS
    )
    joint_acc = compute_joint_accuracy(
        df["true_type"].tolist(),
        df["pred_type"].tolist(),
        df["true_sent"].tolist(),
        df["pred_sent"].tolist(),
    )
    return {"type": type_metrics, "sentiment": sent_metrics, "joint_accuracy": joint_acc}


def save_predictions(
    ids: list,
    true_type: list[str],
    pred_type: list[str],
    true_sent: list[str],
    pred_sent: list[str],
    model: str,
    seed: int,
    split: str,
    out_path: str | Path,
) -> Path:
    # Save predictions in the standardized schema
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "id": ids,
            "true_type": true_type,
            "pred_type": pred_type,
            "true_sent": true_sent,
            "pred_sent": pred_sent,
            "model": model,
            "seed": seed,
            "split": split,
        }
    )
    df.to_csv(out_path, index=False)
    return out_path
